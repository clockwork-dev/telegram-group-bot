"""Unit tests for Proposal #4 proactive digest deduplication, concise/positive format, and morning wakeup spam guard."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
import yaml

from bot.config.models import (
    BotConfig,
    CronDigestJobConfig,
    FriendsConfig,
    ProactiveConfig,
    QuietHoursConfig,
    TelegramConfig,
)
from bot.core.models import ProviderResponse
from bot.memory.db import ChatMessage, MemoryStore
from bot.proactive.digest import (
    MAX_DIGEST_HEADLINE_CHARS,
    MAX_TELEGRAM_DIGEST_CHARS,
    NewsDigestGenerator,
    extract_previous_digest_headlines,
)
from bot.proactive.engine import ProactiveEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
KYIV_TZ = ZoneInfo("Europe/Kyiv")


class _DummyConfigManager:
    def __init__(self, bot: BotConfig, friends: FriendsConfig | None = None) -> None:
        self.bot = bot
        self.friends = friends or FriendsConfig()
        self.system_prompt = "Ты — піструнькиня."

    def get_friend_profile(self, user_id: int):
        return self.friends.friends.get(int(user_id))


def _make_engine(
    *,
    quiet_start: str = "22:00",
    quiet_end: str = "10:00",
    quiet_tz: str = "Europe/Kyiv",
    cron_digests: list[CronDigestJobConfig] | None = None,
) -> tuple[ProactiveEngine, _DummyConfigManager, MemoryStore]:
    bot = BotConfig(
        telegram=TelegramConfig(api_id=1, api_hash="abc", allowed_chat_ids=[-100]),
        proactive=ProactiveConfig(
            enabled=True,
            quiet_hours=QuietHoursConfig(
                enabled=True,
                start=quiet_start,
                end=quiet_end,
                timezone=quiet_tz,
            ),
            silence_trigger_hours=6.0,
            scheduled_interval_minutes=180,
            jitter_minutes=0,
            cooldown_minutes=90,
            forbidden_topics=["тяжелые болезни"],
            cron_digests=cron_digests or [],
        ),
    )
    store = MemoryStore(db_path=":memory:")
    cfg_mgr = _DummyConfigManager(bot=bot)
    engine = ProactiveEngine(config_mgr=cfg_mgr, memory_store=store)  # type: ignore[arg-type]
    return engine, cfg_mgr, store


# ============================================================================
# 1. Cross-Run Story Deduplication (extract_previous_digest_headlines & prompt)
# ============================================================================


def test_extract_previous_digest_headlines_handles_long_intro_and_bullet_variants():
    """Verify prior digest bullets hidden past the 220-char intro truncation are extracted cleanly."""
    long_intro = (
        "**Четверг, 26 ноября, вечер.**\n\n"
        + "Я налила себе крепкий кофе, глянула в инфополе и принесла вам самое сочное за сутки, "
        * 3
    )
    assert len(long_intro) > 250  # Exceeds _format_recent_context 220-char cutoff

    digest_1 = (
        f"{long_intro}\n\n"
        "• **Орбитальная гигантомания.** Американский регулятор FCC разрешил SpaceX развернуть "
        "созвездие до миллиона спутников под дата-центры на солнечной энергии, и астрономы в шоке.\n"
        "• **Космический таран.** Зонд ESA Hera долетел до астероида Диморфос и прислал детальные "
        "снимки кратера после удара миссии DART.\n"
        "*Бонус:* просто строка курсивом без пробела после звёздочки — не буллит."
    )
    digest_2 = (
        "Утренняя сводка:\n"
        "1. Учёные в Оксфорде синтезировали искусственные ферменты в 10 000 раз быстрее природных.\n"
        "2) Учёные в Оксфорде синтезировали искусственные ферменты в 10 000 раз быстрее природных.\n"
        "* Команда биологов нашла новый вид глубоководных светящихся кораллов в Тихом океане."
    )
    human_list = (
        "Ребята, купить на вечер:\n"
        "- чипсы с паприкой и соус\n"
        "- безалкогольное пиво два ящика"
    )

    messages = [
        ChatMessage(
            telegram_msg_id=1,
            chat_id=-100,
            user_id=8710978944,
            timestamp=1000,
            author_name="піструнькиня",
            text=digest_1,
        ),
        ChatMessage(
            telegram_msg_id=2,
            chat_id=-100,
            user_id=42,
            timestamp=1100,
            author_name="Аня",
            text=human_list,
        ),
        ChatMessage(
            telegram_msg_id=3,
            chat_id=-100,
            user_id=8710978944,
            timestamp=1200,
            author_name="піструнькиня",
            text=digest_2,
        ),
    ]

    headlines = extract_previous_digest_headlines(
        messages,
        bot_id=8710978944,
        bot_names=["піструнькиня"],
        max_digests=3,
        max_items=15,
    )

    # Human grocery list must be excluded when bot filter is active; **Header** & *Бонус:* excluded
    assert len(headlines) == 4
    assert all(len(h) <= MAX_DIGEST_HEADLINE_CHARS for h in headlines)
    joined = "\n".join(headlines)
    assert "SpaceX" in joined
    assert "FCC" in joined
    assert "Hera" in joined
    assert "Диморфос" in joined
    assert "Оксфорде" in joined
    assert "кораллов" in joined
    assert "чипсы" not in joined
    assert "Бонус" not in joined


def test_extract_previous_digest_headlines_respects_max_digests_and_max_items():
    """Verify newest digests win when history exceeds max_digests / max_items."""
    msgs = []
    for idx in range(5):
        msgs.append(
            ChatMessage(
                telegram_msg_id=idx + 1,
                chat_id=-100,
                user_id=1,
                timestamp=1000 + idx,
                author_name="піструнькиня",
                text=(
                    f"Сводка #{idx}:\n"
                    f"• Сюжет А выпуска {idx} про уникальное открытие телескопа Джеймс Уэбб\n"
                    f"• Сюжет Б выпуска {idx} про новую батарею для электромобилей"
                ),
            )
        )

    capped = extract_previous_digest_headlines(msgs, max_digests=2, max_items=3)
    assert len(capped) == 3
    # Newest digest (#4) comes first, oldest (#0, #1, #2) are dropped
    assert any("выпуска 4" in item for item in capped)
    assert any("выпуска 3" in item for item in capped)
    assert not any("выпуска 0" in item or "выпуска 1" in item for item in capped)


def test_build_digest_prompt_injects_dedup_section_and_concise_positive_rules():
    """Verify build_digest_prompt auto-extracts prior stories and enforces 3-4 bullets + positive balance."""
    gen = NewsDigestGenerator()
    prior_digest = ChatMessage(
        telegram_msg_id=10,
        chat_id=-100,
        user_id=8710978944,
        timestamp=1700000000,
        author_name="піструнькиня",
        text=(
            "Длинное вступление к прошлой сводке. " * 10
            + "\n• **SpaceX и миллион спутников:** FCC разрешила запуск орбитальных дата-центров.\n"
            + "• **Зонд Hera у Диморфоса:** прислал снимки кратера после тарана DART."
        ),
    )

    prompt = gen.build_digest_prompt(
        slot_name="morning_digest",
        slot_label="morning",
        timezone="Europe/Kyiv",
        now_dt=datetime(2026, 11, 27, 10, 0, tzinfo=KYIV_TZ),
        recent_messages=[prior_digest],
    )

    # 1. Deduplication block
    assert (
        "УЖЕ ОПУБЛИКОВАННЫЕ СЮЖЕТЫ В ПРОШЛЫХ СВОДКАХ "
        "(КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО ПОВТОРЯТЬ ЭТИ НОВОСТИ, КОМПАНИИ И СОБЫТИЯ — ИЩИ НОВЫЕ ИНФОПОВОДЫ):"
    ) in prompt
    assert "SpaceX" in prompt
    assert "Hera" in prompt

    # 2. Concise 3-4 bullet & 700-1800 char guidance + <= MAX_TELEGRAM_DIGEST_CHARS
    assert "3–4 ёмких, лаконичных буллита" in prompt
    assert "700–1800" in prompt
    assert str(MAX_TELEGRAM_DIGEST_CHARS) in prompt

    # 3. Mandatory positive news story without gloomy postscript + anti-cliché rule
    assert "реально позитивную" in prompt
    assert "БЕЗ депрессивной" in prompt
    assert "поминки по здравому смыслу" in prompt
    assert "перекличка выживших в дурдоме цивилизации" in prompt

    # When no prior digests exist, the deduplication block is omitted cleanly
    clean_prompt = gen.build_digest_prompt(
        slot_label="evening",
        recent_messages=[
            ChatMessage(
                telegram_msg_id=11,
                chat_id=-100,
                user_id=20,
                timestamp=1700000100,
                author_name="Макс",
                text="Всем привет, кто идёт пить кофе?",
            )
        ],
    )
    assert "УЖЕ ОПУБЛИКОВАННЫЕ СЮЖЕТЫ В ПРОШЛЫХ СВОДКАХ" not in clean_prompt


@pytest.mark.asyncio
async def test_evaluate_cron_digests_fetches_40_messages_and_deduplicates_across_chat_chatter():
    """Verify evaluate_cron_digests scans 40 messages (even when last 10 are human chatter) and supports legacy mocks."""
    job = CronDigestJobConfig(
        id="morning_digest",
        cron="0 10 * * *",
        timezone="Europe/Kyiv",
        slot_label="morning",
    )
    engine, _, store = _make_engine(cron_digests=[job])
    await store.init_db()

    try:
        # Save an older digest 25 messages ago (outside the last-10 recent_messages slice!)
        await store.save_message(
            ChatMessage(
                telegram_msg_id=1,
                chat_id=-100,
                user_id=8710978944,
                timestamp=1000,
                author_name="піструнькиня",
                text=(
                    "Вчерашняя сводка с длинным заходом. " * 12
                    + "\n• FCC одобрила миллион орбитальных спутников SpaceX под дата-центры.\n"
                    + "• Зонд ESA Hera сфотографировал кратер на астероиде Диморфос."
                ),
            )
        )
        # Add 20 human messages afterwards so the prior digest is NOT in history[-10:]
        for idx in range(20):
            await store.save_message(
                ChatMessage(
                    telegram_msg_id=100 + idx,
                    chat_id=-100,
                    user_id=500 + idx,
                    timestamp=2000 + idx,
                    author_name="Друг",
                    text=f"Обычное сообщение в чате номер {idx}",
                )
            )

        captured_prompts: list[str] = []
        mock_provider = MagicMock()

        async def _fake_generate_response(*, prompt: str, **kwargs):
            captured_prompts.append(prompt)
            return ProviderResponse(
                text="☕ Бодрое утро!\n• Крутая новость 1\n• Ироничная новость 2\n• Научный прорыв 3",
                model="gemini-3.8-flash",
            )

        mock_provider.generate_response = _fake_generate_response
        mock_provider.is_rate_limited = MagicMock(return_value=False)
        engine.provider = mock_provider
        engine.digest_gen.provider = mock_provider

        t_before = datetime(2026, 11, 27, 9, 55, tzinfo=KYIV_TZ)
        t_due = datetime(2026, 11, 27, 10, 0, 15, tzinfo=KYIV_TZ)
        engine.init_cron_cursor(now_dt=t_before)

        deliveries = await engine.evaluate_cron_digests(chat_ids=[-100], now_dt=t_due)
        assert len(deliveries) == 1
        assert len(captured_prompts) == 1
        assert "УЖЕ ОПУБЛИКОВАННЫЕ СЮЖЕТЫ В ПРОШЛЫХ СВОДКАХ" in captured_prompts[0]
        assert "SpaceX" in captured_prompts[0]
        assert "Диморфос" in captured_prompts[0]

        # Backward compatibility: legacy mock generate_digest without previous_digest_items kwarg
        legacy_calls: list[dict] = []

        async def _legacy_generate_digest(
            slot_name="morning",
            slot_label=None,
            timezone="Europe/Kyiv",
            now_dt=None,
            topics=None,
            prompt_hint="",
            recent_messages=None,
            forbidden_topics=None,
            sensitive_topics=None,
            humor_style="edgy_sarcasm",
            fallback_when_no_provider=False,
        ):
            legacy_calls.append({"slot_name": slot_name, "recent_count": len(recent_messages or [])})
            return "Legacy digest text"

        engine.digest_gen.generate_digest = _legacy_generate_digest  # type: ignore[method-assign]
        t_next_day_before = datetime(2026, 11, 28, 9, 55, tzinfo=KYIV_TZ)
        t_next_day_due = datetime(2026, 11, 28, 10, 0, 10, tzinfo=KYIV_TZ)
        engine._cron_cursor = engine._resolve_utc_dt(now_dt=t_next_day_before)

        deliveries_legacy = await engine.evaluate_cron_digests(
            chat_ids=[-100],
            now_dt=t_next_day_due,
        )
        assert len(deliveries_legacy) == 1
        assert deliveries_legacy[0].text == "Legacy digest text"
        assert legacy_calls == [{"slot_name": "morning_digest", "recent_count": 10}]
    finally:
        await store.close()


# ============================================================================
# 2. Morning Wakeup Spam Fix & Pre-Digest Trigger Suppression
# ============================================================================


def test_check_triggers_suppresses_banter_and_silence_before_upcoming_cron_digest():
    """Verify silence_breaker and scheduled_banter hold off within 90m before an enabled cron digest."""
    morning_job = CronDigestJobConfig(
        id="morning_digest",
        cron="0 11 * * *",
        timezone="Europe/Kyiv",
        slot_label="morning",
        respect_quiet_hours=True,
    )
    evening_job = CronDigestJobConfig(
        id="evening_digest",
        cron="0 20 * * *",
        timezone="Europe/Kyiv",
        slot_label="evening",
        respect_quiet_hours=True,
    )
    engine, _, _ = _make_engine(
        quiet_start="22:00",
        quiet_end="10:00",
        quiet_tz="Europe/Kyiv",
        cron_digests=[morning_job, evening_job],
    )

    # 1. 09:15 Kyiv (08:15 CET) -> inside extended quiet hours (22:00-10:00) -> suppressed
    dt_0915 = datetime(2026, 11, 27, 9, 15, tzinfo=KYIV_TZ)
    assert engine.is_in_quiet_hours(dt_0915) is True
    assert (
        engine.check_triggers(
            -100,
            dt_0915.timestamp() - 8 * 3600,
            dt_0915.timestamp() - 8 * 3600,
            current_time=dt_0915.timestamp(),
        )
        is None
    )

    # 2. 10:15 Kyiv -> outside quiet hours, chat silent 8h, BUT morning_digest is at 11:00 (45m away <= 90m)
    dt_1015 = datetime(2026, 11, 27, 10, 15, tzinfo=KYIV_TZ)
    assert engine.is_in_quiet_hours(dt_1015) is False
    assert engine._has_upcoming_cron_digest(-100, dt_1015, horizon_minutes=90.0) is True
    assert (
        engine.check_triggers(
            -100,
            dt_1015.timestamp() - 8 * 3600,
            dt_1015.timestamp() - 8 * 3600,
            current_time=dt_1015.timestamp(),
        )
        is None
    )

    # 3. 10:45 Kyiv -> 15m before 11:00 digest (verifies <30m window is NOT clipped by 60m lookback!)
    dt_1045 = datetime(2026, 11, 27, 10, 45, tzinfo=KYIV_TZ)
    assert engine._has_upcoming_cron_digest(-100, dt_1045, horizon_minutes=90.0) is True
    assert (
        engine.check_triggers(
            -100,
            dt_1045.timestamp() - 3600,
            dt_1045.timestamp() - 4 * 3600,
            current_time=dt_1045.timestamp(),
        )
        is None
    )

    # 4. 14:00 Kyiv -> next digest is at 20:00 (6h away > 90m) -> silence_breaker & scheduled_banter fire normally
    dt_1400 = datetime(2026, 11, 27, 14, 0, tzinfo=KYIV_TZ)
    assert engine._has_upcoming_cron_digest(-100, dt_1400, horizon_minutes=90.0) is False
    assert (
        engine.check_triggers(
            -100,
            dt_1400.timestamp() - 7 * 3600,
            dt_1400.timestamp() - 4 * 3600,
            current_time=dt_1400.timestamp(),
        )
        == "silence_breaker"
    )
    assert (
        engine.check_triggers(
            -100,
            dt_1400.timestamp() - 1800,
            dt_1400.timestamp() - 4 * 3600,
            current_time=dt_1400.timestamp(),
        )
        == "scheduled_banter"
    )


def test_has_upcoming_cron_digest_respects_enabled_chat_ids_and_quiet_hours():
    """Verify disabled jobs, other-chat jobs, and quiet-hour-suppressed slots do not falsely block triggers."""
    jobs = [
        CronDigestJobConfig(
            id="disabled_job",
            enabled=False,
            cron="30 14 * * *",
            timezone="Europe/Kyiv",
        ),
        CronDigestJobConfig(
            id="other_chat_job",
            enabled=True,
            cron="30 14 * * *",
            timezone="Europe/Kyiv",
            chat_ids=[-999],
        ),
        CronDigestJobConfig(
            id="quiet_blocked_job",
            enabled=True,
            cron="30 22 * * *",
            timezone="Europe/Kyiv",
            respect_quiet_hours=True,
        ),
    ]
    engine, _, _ = _make_engine(
        quiet_start="22:00",
        quiet_end="10:00",
        quiet_tz="Europe/Kyiv",
        cron_digests=jobs,
    )

    # At 14:00, both 14:30 jobs are either disabled or for chat -999 -> False for -100
    dt_1400 = datetime(2026, 11, 27, 14, 0, tzinfo=KYIV_TZ)
    assert engine._has_upcoming_cron_digest(-100, dt_1400) is False
    assert engine._has_upcoming_cron_digest(-999, dt_1400) is True

    # At 21:30, 22:30 job falls inside quiet hours (22:00-10:00) with respect_quiet_hours=True -> False
    dt_2130 = datetime(2026, 11, 27, 21, 30, tzinfo=KYIV_TZ)
    assert engine._has_upcoming_cron_digest(-100, dt_2130) is False


def test_live_and_example_yaml_proactive_and_stt_tuning():
    """Verify bot.yaml and bot.example.yaml reflect STT 180s unload, concise/positive digest hints, and 10:00 Kyiv wakeup."""
    example_raw = yaml.safe_load((REPO_ROOT / "config" / "bot.example.yaml").read_text(encoding="utf-8"))
    example_cfg = BotConfig.model_validate(example_raw)
    assert example_cfg.voice.stt.idle_unload_seconds == 180.0
    example_digests = {d.id: d for d in example_cfg.proactive.cron_digests}
    assert "3–4" in example_digests["morning_digest"].prompt_hint
    assert "3–4" in example_digests["evening_digest"].prompt_hint

    bot_yaml = REPO_ROOT / "config" / "bot.yaml"
    if bot_yaml.is_file():
        live_raw = yaml.safe_load(bot_yaml.read_text(encoding="utf-8"))
        live_cfg = BotConfig.model_validate(live_raw)
        assert live_raw["quiet_hours"]["end"] == "10:00"
        assert live_cfg.proactive.quiet_hours.end == "10:00"
        assert live_cfg.proactive.quiet_hours.timezone == "Europe/Kyiv"
        assert live_cfg.voice.stt.idle_unload_seconds == 180.0

        live_digests = {d.id: d for d in live_cfg.proactive.cron_digests}
        assert live_digests["morning_digest"].cron == "0 10 * * *"
        assert "3–4" in live_digests["morning_digest"].prompt_hint
        assert "3–4" in live_digests["evening_digest"].prompt_hint

        # Ensure live morning_digest at 10:00 Europe/Kyiv is NOT blocked by 22:00-10:00 quiet hours
        live_engine = ProactiveEngine(
            config_mgr=_DummyConfigManager(bot=live_cfg),  # type: ignore[arg-type]
            memory_store=MemoryStore(db_path=":memory:"),
        )
        assert live_engine.is_in_quiet_hours(datetime(2026, 11, 27, 9, 59, tzinfo=KYIV_TZ)) is True
        assert live_engine.is_in_quiet_hours(datetime(2026, 11, 27, 10, 0, tzinfo=KYIV_TZ)) is False
