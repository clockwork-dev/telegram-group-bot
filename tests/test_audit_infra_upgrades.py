"""Unit tests for audit infrastructure upgrades (Stream 2 / gb-infra).

Covers:
1. Non-destructive `MemoryStore.save_message` upsert preserving stored STT transcripts,
   media metadata, reply pointers, author names, and compacted state against empty/null
   backfills while still applying genuine non-empty edits.
2. `faster-whisper` local cache detection (`_has_cached_whisper_model`, `local_files_only=True`
   with `TypeError` and `(OSError, RuntimeError, ValueError)` fallbacks) and 180s default
   idle unload timeout.
3. `TelegramBotAPIClient` progressive transient network retry backoff `(1.0, 3.0)`.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bot.media.stt import (
    DEFAULT_IDLE_UNLOAD_SEC,
    STTTranscriber,
    _has_cached_whisper_model,
)
from bot.memory.db import ChatMessage, MemoryStore
from bot.telegram.bot_api_client import TelegramBotAPIClient


def _write_pcm16_wav(path: Path, duration_sec: float = 0.5, sample_rate: int = 16000) -> Path:
    nframes = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * nframes)
    return path


class _DummyHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _DummyHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


# ---------------------------------------------------------------------------
# 1. Non-destructive MemoryStore.save_message upsert
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_save_message_upsert_preserves_non_empty_fields_against_empty_backfill() -> None:
    store = MemoryStore(db_path=":memory:")
    await store.init_db()
    try:
        chat_id = -1003845062562
        original = ChatMessage(
            telegram_msg_id=501,
            chat_id=chat_id,
            user_id=380227601,
            timestamp=1700001000,
            author_name="Женя",
            text="[Голосовое сообщение]: Надо настроить бэкапы базы данных сегодня вечером",
            reply_to_msg_id=499,
            media_type="voice",
            media_summary="Голосовое сообщение (ru, 4.2s)",
            compacted=1,
        )
        await store.save_message(original)

        # Duplicate / backfill with None and whitespace-only strings must NOT clobber stored values
        empty_duplicate_nulls = ChatMessage(
            telegram_msg_id=501,
            chat_id=chat_id,
            user_id=380227601,
            timestamp=1700001000,
            author_name="   ",
            text=None,
            reply_to_msg_id=None,
            media_type=None,
            media_summary=None,
            compacted=0,
        )
        await store.save_message(empty_duplicate_nulls)

        empty_duplicate_blanks = ChatMessage(
            telegram_msg_id=501,
            chat_id=chat_id,
            user_id=380227601,
            timestamp=1700001000,
            author_name="",
            text="   \n\t  ",
            reply_to_msg_id=None,
            media_type="  ",
            media_summary="",
            compacted=0,
        )
        await store.save_message(empty_duplicate_blanks)

        history = await store.get_recent_history(chat_id, limit=5)
        assert len(history) == 1
        saved = history[0]
        assert saved.author_name == "Женя"
        assert saved.text == original.text
        assert saved.reply_to_msg_id == 499
        assert saved.media_type == "voice"
        assert saved.media_summary == "Голосовое сообщение (ru, 4.2s)"
        assert saved.compacted == 1

        # FTS5 archive search must still index and return the preserved voice transcript
        fts_hits = await store.search_messages("настроить бэкапы базы")
        assert len(fts_hits) == 1
        assert fts_hits[0].telegram_msg_id == 501
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_save_message_upsert_applies_genuine_non_empty_edits_and_enriches_skeleton() -> None:
    store = MemoryStore(db_path=":memory:")
    await store.init_db()
    try:
        chat_id = -1003845062562

        # Skeleton message inserted first (e.g. raw voice stub before STT finishes)
        stub = ChatMessage(
            telegram_msg_id=777,
            chat_id=chat_id,
            user_id=891777515,
            timestamp=1700002000,
            author_name="Аліна",
            text=None,
            reply_to_msg_id=None,
            media_type=None,
            media_summary=None,
            compacted=0,
        )
        await store.save_message(stub)

        # Enriched update populates transcript and media metadata
        enriched = ChatMessage(
            telegram_msg_id=777,
            chat_id=chat_id,
            user_id=891777515,
            timestamp=1700002000,
            author_name="Аліна",
            text="Первоначальный текст про велосипедный маршрут",
            reply_to_msg_id=770,
            media_type="voice",
            media_summary="Voice note 3.1s",
            compacted=0,
        )
        await store.save_message(enriched)

        # Genuine user edit updates text while keeping reply_to_msg_id & media metadata when omitted
        edited = ChatMessage(
            telegram_msg_id=777,
            chat_id=chat_id,
            user_id=891777515,
            timestamp=1700002050,
            author_name="Аліна К.",
            text="Обновлённый текст про карпатский поход с палатками",
            reply_to_msg_id=None,
            media_type=None,
            media_summary=None,
            compacted=0,
        )
        await store.save_message(edited)

        history = await store.get_recent_history(chat_id, limit=5)
        assert len(history) == 1
        row = history[0]
        assert row.author_name == "Аліна К."
        assert row.text == "Обновлённый текст про карпатский поход с палатками"
        assert row.reply_to_msg_id == 770
        assert row.media_type == "voice"
        assert row.media_summary == "Voice note 3.1s"

        assert await store.search_messages("велосипедный маршрут") == []
        new_hits = await store.search_messages("карпатский поход палатками")
        assert len(new_hits) == 1
        assert new_hits[0].telegram_msg_id == 777
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 2. faster-whisper offline cache detection & 180s default idle unload
# ---------------------------------------------------------------------------


def test_stt_default_idle_unload_is_180_seconds() -> None:
    assert DEFAULT_IDLE_UNLOAD_SEC == 180.0
    transcriber = STTTranscriber(model_factory=lambda *a, **kw: None)
    try:
        assert transcriber.idle_unload_seconds == 180.0
    finally:
        transcriber.close()


def test_has_cached_whisper_model_layouts_and_size_isolation(tmp_path: Path) -> None:
    cache_root = tmp_path / "whisper"
    assert _has_cached_whisper_model(cache_root, "base") is False

    # Populate HuggingFace snapshot for "small" only -> "base" must still be False
    small_snap = (
        cache_root
        / "models--Systran--faster-whisper-small"
        / "snapshots"
        / "abc123def456"
    )
    small_snap.mkdir(parents=True)
    (small_snap / "model.bin").write_bytes(b"ct2-small-weights")

    assert _has_cached_whisper_model(cache_root, "small") is True
    assert _has_cached_whisper_model(cache_root, "base") is False

    # Populate HuggingFace snapshot for "base"
    base_snap = (
        cache_root
        / "models--Systran--faster-whisper-base"
        / "snapshots"
        / "ebe41f70d5b6"
    )
    base_snap.mkdir(parents=True)
    (base_snap / "model.bin").write_bytes(b"ct2-base-weights")
    assert _has_cached_whisper_model(cache_root, "base") is True

    # Direct model.bin layout
    direct_dir = tmp_path / "direct_whisper"
    direct_dir.mkdir()
    (direct_dir / "model.bin").write_bytes(b"ct2-direct")
    assert _has_cached_whisper_model(direct_dir, "base") is True


@pytest.mark.asyncio
async def test_stt_uses_local_files_only_when_cached_and_falls_back_cleanly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    wav_path = _write_pcm16_wav(tmp_path / "voice.wav")
    cache_dir = tmp_path / "whisper_cache"
    snap_dir = cache_dir / "models--Systran--faster-whisper-base" / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.bin").write_bytes(b"cached-weights")

    class _FakeModel:
        def transcribe(self, audio: Any, **kwargs: Any) -> Any:
            return (
                iter([SimpleNamespace(text="локальная модель работает")]),
                SimpleNamespace(language="ru", language_probability=0.99),
            )

    # Case A: Cached weights exist -> local_files_only=True is passed on first call
    calls_a: list[dict[str, Any]] = []

    def factory_accepting_local(*args: Any, **kwargs: Any) -> _FakeModel:
        calls_a.append(kwargs)
        return _FakeModel()

    stt_a = STTTranscriber(model_dir=str(cache_dir), model_factory=factory_accepting_local)
    try:
        res_a = await stt_a.transcribe(wav_path)
        assert res_a.text == "локальная модель работает"
        assert len(calls_a) == 1
        assert calls_a[0]["local_files_only"] is True
    finally:
        stt_a.close()

    # Case B: Simplified factory without local_files_only kwarg (raises TypeError) -> clean retry
    calls_b: list[tuple[str, str | None]] = []

    def strict_signature_factory(
        model_size: str,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 2,
        download_root: str | None = None,
    ) -> _FakeModel:
        calls_b.append((model_size, download_root))
        return _FakeModel()

    stt_b = STTTranscriber(model_dir=str(cache_dir), model_factory=strict_signature_factory)
    try:
        res_b = await stt_b.transcribe(wav_path)
        assert res_b.text == "локальная модель работает"
        assert len(calls_b) == 1
        assert calls_b[0][0] == "base"
    finally:
        stt_b.close()

    # Case C: Incomplete local cache raises OSError on local_files_only=True -> falls back to False
    calls_c: list[bool | None] = []

    def partial_cache_factory(*args: Any, **kwargs: Any) -> _FakeModel:
        flag = kwargs.get("local_files_only")
        calls_c.append(flag)
        if flag is True:
            raise OSError("missing tokenizer.json in local snapshot")
        return _FakeModel()

    caplog.set_level(logging.WARNING, logger="bot.media.stt")
    stt_c = STTTranscriber(model_dir=str(cache_dir), model_factory=partial_cache_factory)
    try:
        res_c = await stt_c.transcribe(wav_path)
        assert res_c.text == "локальная модель работает"
        assert calls_c == [True, False]
        assert "retrying with online fallback" in caplog.text
    finally:
        stt_c.close()


# ---------------------------------------------------------------------------
# 3. Bot API transient network retry backoff (1.0s, 3.0s)
# ---------------------------------------------------------------------------


def test_bot_api_progressive_retry_backoff_schedule_and_logging(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert TelegramBotAPIClient._RETRY_BACKOFF_SECONDS == (1.0, 3.0)

    sleep_calls: list[float] = []
    attempts = {"count": 0}

    def fake_urlopen(req: Any, timeout: float = 35.0) -> _DummyHTTPResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.URLError(OSError(99, "Cannot assign requested address"))
        if attempts["count"] == 2:
            raise ConnectionResetError(104, "Connection reset by peer")
        return _DummyHTTPResponse({"ok": True, "result": {"id": 42, "username": "bot"}})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda secs: sleep_calls.append(secs))
    caplog.set_level(logging.WARNING, logger="bot.telegram.bot_api_client")

    client = TelegramBotAPIClient(bot_token="123456:TEST_TOKEN")
    parsed = client._sync_call_api("getMe")
    assert parsed["ok"] is True
    assert attempts["count"] == 3
    assert sleep_calls == [1.0, 3.0]
    assert "Retrying in 1.0s..." in caplog.text
    assert "Retrying in 3.0s..." in caplog.text


def test_bot_api_custom_retry_backoff_exhausts_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []

    def always_timeout(req: Any, timeout: float = 35.0) -> _DummyHTTPResponse:
        raise TimeoutError("read operation timed out")

    monkeypatch.setattr(urllib.request, "urlopen", always_timeout)
    monkeypatch.setattr(time, "sleep", lambda secs: sleep_calls.append(secs))

    client = TelegramBotAPIClient(
        bot_token="123456:TEST_TOKEN",
        retry_backoff_seconds=(0.5, 1.5),
    )
    with pytest.raises(RuntimeError, match="network error on sendMessage"):
        client._sync_call_api("sendMessage", {"chat_id": 1, "text": "ping"})

    assert sleep_calls == [0.5, 1.5]
