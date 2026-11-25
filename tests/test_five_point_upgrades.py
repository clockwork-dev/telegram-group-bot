"""Tests for the 5-point upgrade (`bot_api` mode):
1. Natural-language image generation & img2img triggers (`has_image_generation_intent`).
2. Bounded 2-hop cross-bot banter (`cross_bot_banter_enabled`, DAG loop stop, cooldown, `chat` profile).
3. Smart `admin_dm_ops_on_demand` gating in admin private DMs.
4. Forwarded message awareness (`forward_origin` / `_is_self_forward` + context tag).
5. Compaction deferral on `None` (preventing raw `(ID:...)` quote pollution).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bot.config.models import BotConfig, FriendProfile, FriendsConfig
from bot.core.models import ProviderResponse
from bot.main import GroupBotOrchestrator
from bot.media.image_gen import has_image_generation_intent
from bot.memory.compaction import CompactionEngine
from bot.memory.db import ChatMessage, MemoryStore
from bot.telegram.bot_api_client import TelegramBotAPIClient
from bot.telegram.handlers import IncomingMessage

GROUP_ID = -1003845062562
ADMIN_ID = 382962362
SIBLING_USERBOT_ID = 9218923960
SELF_BOT_ID = 8710978944


class _FakeConfigManager:
    def __init__(self, bot_cfg: BotConfig, friends: dict[int, FriendProfile] | None = None):
        self.bot = bot_cfg
        self.friends = FriendsConfig(friends=friends or {})
        self.system_prompt = "Ты — піструнькиня."
        self._callbacks = []

    def register_reload_callback(self, cb):
        self._callbacks.append(cb)

    async def start_watcher(self):
        pass

    def stop_watcher(self):
        pass

    def get_friend_profile(self, uid: int):
        return self.friends.friends.get(int(uid))


class _SpyProvider:
    def __init__(self, reply_text: str = "Ой, иди траву потрогай, базальт.") -> None:
        self.calls: list[dict] = []
        self.reply_text = reply_text

    async def generate_response(
        self,
        prompt,
        system_instructions=None,
        media_attachments=None,
        conversation_id=None,
        model=None,
        effort=None,
        tool_profile="chat",
        mode=None,
        cwd=None,
    ):
        self.calls.append(
            {
                "prompt": prompt,
                "model": model,
                "effort": effort,
                "tool_profile": tool_profile,
                "mode": mode,
                "cwd": cwd,
            }
        )
        return ProviderResponse(text=self.reply_text, model=model or "gemini-3.8-flash")

    def close(self) -> None:
        pass


class _DummyUserbot:
    def __init__(self) -> None:
        self.bot_id = SELF_BOT_ID
        self.bot_username = "hermes_kuk7yi6kfm3lcdfa_bot"
        self.client = MagicMock()
        self.replies: list[dict] = []

    def register_message_handler(self, handler) -> None:
        pass

    def sync_access_lists(self, **kwargs) -> None:
        pass

    async def send_reply(self, chat_id, text, reply_to_msg_id=None, simulate_typing=True):
        self.replies.append(
            {
                "chat_id": chat_id,
                "text": text,
                "reply_to_msg_id": reply_to_msg_id,
            }
        )
        return {"result": {"message_id": len(self.replies) + 500}}

    async def send_typing_action(self, chat_id, action="typing"):
        pass

    async def send_reaction(self, chat_id, msg_id, emoji):
        return True

    async def stop(self) -> None:
        pass


def _build_cfg(
    tmp_path: Path,
    *,
    cross_bot_banter_enabled: bool = True,
    cross_bot_cooldown_seconds: float = 300.0,
    admin_dm_ops_on_demand: bool = True,
) -> BotConfig:
    return BotConfig.model_validate(
        {
            "telegram": {
                "mode": "bot_api",
                "api_id": 123456,
                "api_hash": "0123456789abcdef0123456789abcdef",
                "session_path": str(tmp_path / "session" / "userbot.session"),
                "allowed_chat_ids": [GROUP_ID],
                "allowed_dm_user_ids": [ADMIN_ID],
                "admin_user_ids": [ADMIN_ID],
                "ignored_sender_usernames": ["hermes_kuk7yi6kfm3lcdfa_bot"],
                "ignored_sender_ids": [SIBLING_USERBOT_ID],
            },
            "behavior": {
                "bot_names": ["піструнькиня", "Джефф"],
                "cross_bot_banter_enabled": cross_bot_banter_enabled,
                "cross_bot_cooldown_seconds": cross_bot_cooldown_seconds,
                "spontaneous_replies": {"enabled": False},
            },
            "antigravity": {
                "data_dir": str(tmp_path / "agy"),
                "ops_workspace_dir": str(tmp_path / "ops_ws"),
                "ops_tools_default_mode": "on",
                "admin_dm_ops_on_demand": admin_dm_ops_on_demand,
            },
            "models": {
                "group": {"model": "gemini-3.8-flash", "effort": "low"},
                "dm_admin": {"model": "gemini-4-hydrogen", "effort": "medium"},
            },
            "memory": {
                "db_path": str(tmp_path / "memory.sqlite"),
                "embeddings": {"enabled": False},
                "reflection": {"enabled": False},
            },
            "proactive": {"enabled": False, "quiet_hours": {"enabled": False}},
            "quiet_hours": {"enabled": False},
            "voice": {"tts": {"enabled": False}, "stt": {"enabled": False}},
        }
    )


def test_natural_image_and_img2img_intent_detection(tmp_path: Path) -> None:
    assert has_image_generation_intent("Сгенерируй влада конспиролога") is True
    assert (
        has_image_generation_intent(
            "піструнькиня, сделай из этого парня конспиролога",
            has_reference_image=True,
        )
        is True
    )
    assert has_image_generation_intent("сделай паузу", has_reference_image=False) is False

    cfg = _build_cfg(tmp_path)
    orch = GroupBotOrchestrator(
        config_mgr=_FakeConfigManager(cfg),
        memory_store=MemoryStore(db_path=cfg.memory.db_path),
        provider=_SpyProvider(),
        userbot=_DummyUserbot(),
    )
    msg = IncomingMessage(
        msg_id=10,
        chat_id=GROUP_ID,
        sender_id=ADMIN_ID,
        sender_name="Rodion",
        text="піструнькиня, сделай из этого парня конспиролога",
        is_mention=True,
        forward_from_name="Vlados",
    )
    prompt = orch.build_context_prompt(
        incoming=msg,
        recent_history=[],
        facts=[],
        friend_profile=None,
        media_summary="Фотография / изображение",
        has_reference_image=True,
    )
    assert "ОБЯЗАТЕЛЬНО добавь в конец ответа ровно один тег [IMG:" in prompt
    assert "image-to-image" in prompt
    assert "[Пересланное сообщение (источник: Vlados)" in prompt


@pytest.mark.asyncio
async def test_cross_bot_banter_two_hop_cap_and_bot_api_filter(tmp_path: Path) -> None:
    bot_api = TelegramBotAPIClient(
        bot_token="123456:TESTTOKEN",
        allowed_chat_ids=[GROUP_ID],
        ignored_sender_ids=[SIBLING_USERBOT_ID],
        bot_names=["піструнькиня", "Джефф"],
        cross_bot_banter_enabled=True,
    )
    bot_api.bot_id = SELF_BOT_ID
    bot_api.bot_username = "hermes_kuk7yi6kfm3lcdfa_bot"

    # Backlog conversion (allow_sibling_bot=False default) drops sibling userbot
    raw_banter = {
        "message_id": 50,
        "chat": {"id": GROUP_ID, "type": "supergroup"},
        "from": {"id": SIBLING_USERBOT_ID, "is_bot": False, "first_name": "Потужнич"},
        "text": "піструнькиня, що скажеш?",
    }
    assert bot_api._convert_msg_dict(raw_banter) is None

    # Live poll conversion (allow_sibling_bot=True) accepts 1st mention
    inc_live = bot_api._convert_msg_dict(raw_banter, allow_sibling_bot=True)
    assert inc_live is not None
    assert inc_live.is_mention is True

    # Live poll conversion drops Hop 3 when sibling replies to self
    raw_hop3 = {
        **raw_banter,
        "message_id": 51,
        "reply_to_message": {
            "message_id": 500,
            "from": {"id": SELF_BOT_ID, "is_bot": True, "first_name": "піструнькиня"},
            "text": "Ой всё",
        },
    }
    assert bot_api._convert_msg_dict(raw_hop3, allow_sibling_bot=True) is None

    # Orchestrator enforces strict `chat` profile + cooldown
    cfg = _build_cfg(tmp_path, cross_bot_banter_enabled=True, cross_bot_cooldown_seconds=300.0)
    store = MemoryStore(db_path=cfg.memory.db_path)
    await store.init_db()
    spy = _SpyProvider()
    orch = GroupBotOrchestrator(
        config_mgr=_FakeConfigManager(cfg),
        memory_store=store,
        provider=spy,
        userbot=_DummyUserbot(),
    )
    res = await orch.handle_incoming_message(inc_live)
    assert res == "Ой, иди траву потрогай, базальт."
    assert len(spy.calls) == 1
    assert spy.calls[0]["tool_profile"] == "chat"
    assert "ПЕРЕПАЛКА С СОСЕДНИМ БОТОМ" in spy.calls[0]["prompt"]

    # Immediate second sibling mention within cooldown is ignored
    inc_live_2 = bot_api._convert_msg_dict(
        {**raw_banter, "message_id": 52},
        allow_sibling_bot=True,
    )
    assert inc_live_2 is not None
    assert await orch.handle_incoming_message(inc_live_2) is None
    assert len(spy.calls) == 1


@pytest.mark.asyncio
async def test_admin_dm_ops_on_demand_and_compaction_deferral(tmp_path: Path) -> None:
    cfg = _build_cfg(tmp_path, admin_dm_ops_on_demand=True)
    store = MemoryStore(db_path=cfg.memory.db_path)
    await store.init_db()
    spy = _SpyProvider(reply_text="Туточки.")
    orch = GroupBotOrchestrator(
        config_mgr=_FakeConfigManager(cfg),
        memory_store=store,
        provider=spy,
        userbot=_DummyUserbot(),
    )

    await orch.handle_incoming_message(
        IncomingMessage(
            msg_id=1,
            chat_id=ADMIN_ID,
            sender_id=ADMIN_ID,
            sender_name="Rodion",
            text="привет, как дела?",
            is_private=True,
        )
    )
    assert spy.calls[0]["tool_profile"] == "chat"
    assert spy.calls[0]["model"] == "gemini-3.8-flash"

    await orch.handle_incoming_message(
        IncomingMessage(
            msg_id=2,
            chat_id=ADMIN_ID,
            sender_id=ADMIN_ID,
            sender_name="Rodion",
            text="проверь статус сервиса systemctl",
            is_private=True,
        )
    )
    assert spy.calls[1]["tool_profile"] == "ops"
    assert spy.calls[1]["model"] == "gemini-4-hydrogen"

    # CompactionEngine defers on None instead of running raw-quote fallback
    comp_store = MemoryStore(db_path=str(tmp_path / "comp.sqlite"))
    await comp_store.init_db()
    for i in range(15):
        await comp_store.save_message(
            ChatMessage(
                telegram_msg_id=2000 + i,
                chat_id=GROUP_ID,
                user_id=ADMIN_ID,
                timestamp=1700000000 + i,
                author_name="Rodion",
                text=f"Содержательное сообщение {i} про настройку сервера",
            )
        )
    comp = CompactionEngine(
        memory_store=comp_store,
        summarize_fn=lambda *_a, **_kw: None,
        threshold=10,
        batch_size=10,
        min_substantive_messages=3,
    )
    assert await comp.run_compaction_for_chat(GROUP_ID) == 0
    assert await comp_store.get_active_facts(limit=10) == []
    _ = SimpleNamespace()
