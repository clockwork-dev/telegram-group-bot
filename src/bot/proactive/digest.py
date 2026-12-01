"""Scheduled Sarcastic Real-News Digest Generator."""

from __future__ import annotations

import inspect
import logging
import re
from datetime import datetime
from typing import Any, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from bot.antigravity.errors import ErrorCategory, classify_error, extract_retry_after
from bot.memory.db import ChatMessage

logger = logging.getLogger(__name__)

MAX_TELEGRAM_DIGEST_CHARS = 3800
MAX_DIGEST_HEADLINE_CHARS = 160

_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[•▪▫▸►‣⁃]\s*|[-—–]\s+|\*\s+(?!\*)|\d{1,2}[.)]\s+|[\U0001F300-\U0001FAFF\u2600-\u27BF]\ufe0f?\s+)(.+)$"
)
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|`)+")
_WHITESPACE_RE = re.compile(r"\s+")

_RUSSIAN_WEEKDAYS = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

_RUSSIAN_MONTHS = (
    "",
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

DEFAULT_DIGEST_TOPICS: Tuple[str, ...] = (
    "мировые новости",
    "IT и технологии",
    "абсурд и курьёзы",
    "культура и интернет",
)

DEFAULT_DIGEST_SYSTEM_INSTRUCTIONS = (
    "Ты — піструнькиня (Джефф), независимая и острая на язык участница дружеского Telegram-чата "
    "со своим характером, вкусами и настроением. Всегда пиши о себе в женском роде на живом русском "
    "(или с лёгким суржиком/украинским, когда к месту), без шаблонов AI-ассистента. "
    "Для новостной сводки используй `search_web` экономно (максимум 1–2 точных сводных запроса "
    "по свежим событиям за сегодня и последние 24 часа, опираясь на поисковые сниппеты; "
    "НЕ вызывай `read_url_content` без крайней необходимости). "
    "Никогда не выдумывай новости, не скатывайся во внутренние мемы чата и строго соблюдай запрещённые темы."
)


def _resolve_local_datetime(
    timezone: str,
    now_dt: Optional[datetime],
) -> Tuple[datetime, str]:
    """Convert or initialize current datetime in the target timezone."""
    tz_name = (timezone or "Europe/Kyiv").strip() or "Europe/Kyiv"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        logger.warning("Invalid digest timezone '%s'; falling back to UTC", tz_name)
        tz_name = "UTC"
        tz = ZoneInfo("UTC")

    if now_dt is None:
        local_dt = datetime.now(tz)
    elif now_dt.tzinfo is None:
        local_dt = now_dt.replace(tzinfo=tz)
    else:
        local_dt = now_dt.astimezone(tz)
    return local_dt, tz_name


def _merge_forbidden_topics(
    forbidden_topics: Optional[Sequence[str]],
    sensitive_topics: Optional[Sequence[str]],
) -> List[str]:
    """Combine global forbidden_topics and friend sensitive_topics without duplicates."""
    seen_lower: set[str] = set()
    merged: List[str] = []
    for raw in list(forbidden_topics or []) + list(sensitive_topics or []):
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            merged.append(cleaned)
    return sorted(merged, key=str.lower)


def _filter_safe_topics(
    topics: Optional[Sequence[str]],
    exclusions: Sequence[str],
) -> List[str]:
    """Drop requested topics that match or contain any forbidden/sensitive keyword."""
    if not topics:
        return []
    excl_lower = [e.strip().lower() for e in exclusions if e.strip()]
    safe: List[str] = []
    for topic in topics:
        cleaned = topic.strip()
        if not cleaned:
            continue
        t_low = cleaned.lower()
        if any(excl in t_low or t_low in excl for excl in excl_lower):
            continue
        safe.append(cleaned)
    return safe


def _classify_slot_kind(slot_label: str) -> str:
    """Normalize slot label into 'morning', 'evening', or 'custom'."""
    low = (slot_label or "").strip().lower()
    if "morning" in low or "утр" in low:
        return "morning"
    if "evening" in low or "вечер" in low or "ноч" in low:
        return "evening"
    return "custom"


def _describe_time_of_day(hour: int) -> str:
    """Return Russian time-of-day label for local hour."""
    if 5 <= hour < 12:
        return "утро"
    if 12 <= hour < 17:
        return "день"
    if 17 <= hour < 23:
        return "вечер"
    return "ночь"


def _format_recent_context(
    recent_messages: Optional[Sequence[ChatMessage]],
    limit: int = 8,
) -> str:
    """Format recent chat messages as brief vibe context."""
    if not recent_messages:
        return "В чате пока тихо."
    lines: List[str] = []
    for msg in list(recent_messages)[-limit:]:
        text = (msg.text or "").strip()
        if len(text) > 220:
            text = text[:217].rstrip() + "..."
        if msg.media_summary:
            text = f"{text} [{msg.media_summary}]".strip()
        if text:
            lines.append(f"- {msg.author_name}: {text}")
    return "\n".join(lines) if lines else "В чате пока тихо."


def _truncate_telegram_text(text: str, max_chars: int = MAX_TELEGRAM_DIGEST_CHARS) -> str:
    """Ensure digest stays within Telegram message length bounds cleanly."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = max_chars - 3
    split_at = cleaned.rfind("\n", 0, cutoff)
    if split_at < cutoff // 2:
        split_at = cleaned.rfind(" ", 0, cutoff)
    if split_at <= 0:
        split_at = cutoff
    return cleaned[:split_at].rstrip() + "..."


def _summarize_bullet_headline(raw_bullet: str, max_chars: int = MAX_DIGEST_HEADLINE_CHARS) -> str:
    """Normalize a single digest bullet line into a compact 1-line headline summary."""
    cleaned = _MD_EMPHASIS_RE.sub("", raw_bullet or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" \t\r\n-—–•*")
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = max_chars - 3
    split_at = cleaned.rfind(" ", 0, cutoff)
    if split_at < cutoff // 2:
        split_at = cutoff
    return cleaned[:split_at].rstrip(" ,;:-—–") + "..."


def extract_previous_digest_headlines(
    messages: Optional[Sequence[ChatMessage]],
    bot_id: Optional[int] = None,
    bot_names: Optional[Sequence[str]] = None,
    max_digests: int = 3,
    max_items: int = 15,
) -> List[str]:
    """Extract concise 1-line story headlines from prior digest messages in chat history."""
    if not messages or max_digests <= 0 or max_items <= 0:
        return []

    bot_names_lower = {
        n.strip().lower() for n in (bot_names or []) if isinstance(n, str) and n.strip()
    }
    filter_by_author = (bot_id is not None and int(bot_id) > 0) or bool(bot_names_lower)

    digest_bullet_groups: List[List[str]] = []
    for msg in reversed(list(messages)):
        if filter_by_author:
            msg_uid = getattr(msg, "user_id", None)
            msg_author = (getattr(msg, "author_name", "") or "").strip().lower()
            matches_id = bot_id is not None and int(bot_id) > 0 and msg_uid == int(bot_id)
            matches_name = bool(bot_names_lower) and msg_author in bot_names_lower
            if not (matches_id or matches_name):
                continue

        raw_text = (getattr(msg, "text", None) or "").strip()
        if not raw_text:
            continue

        extracted_bullets: List[str] = []
        for line in raw_text.splitlines():
            match = _BULLET_LINE_RE.match(line)
            if not match:
                continue
            summary = _summarize_bullet_headline(match.group(1))
            if len(summary) >= 8:
                extracted_bullets.append(summary)

        is_digest = len(extracted_bullets) >= 2 or (
            len(raw_text) >= 350 and len(extracted_bullets) >= 1
        )
        if not is_digest:
            continue

        digest_bullet_groups.append(extracted_bullets)
        if len(digest_bullet_groups) >= max_digests:
            break

    seen_lower: set[str] = set()
    headlines: List[str] = []
    for group in digest_bullet_groups:
        for item in group:
            norm = item.lower()
            if norm in seen_lower:
                continue
            seen_lower.add(norm)
            headlines.append(item)
            if len(headlines) >= max_items:
                return headlines
    return headlines


class NewsDigestGenerator:
    """Generates sarcastic Russian news digests grounded in live search_web results."""

    def __init__(
        self,
        provider: Optional[Any] = None,
        default_system_instructions: Optional[str] = None,
        quota_manager: Optional[Any] = None,
    ) -> None:
        self.provider = provider
        self.quota_manager = quota_manager
        self.default_system_instructions = (
            default_system_instructions
            if default_system_instructions is not None
            else DEFAULT_DIGEST_SYSTEM_INSTRUCTIONS
        )

    def build_digest_prompt(
        self,
        slot_name: str = "morning",
        slot_label: Optional[str] = None,
        timezone: str = "Europe/Kyiv",
        now_dt: Optional[datetime] = None,
        topics: Optional[Sequence[str]] = None,
        prompt_hint: str = "",
        recent_messages: Optional[Sequence[ChatMessage]] = None,
        forbidden_topics: Optional[Sequence[str]] = None,
        sensitive_topics: Optional[Sequence[str]] = None,
        humor_style: str = "edgy_sarcasm",
        previous_digest_items: Optional[Sequence[str]] = None,
    ) -> str:
        """Construct structured news digest prompt with exact date, search_web rules, and taboos."""
        effective_label = (slot_label or slot_name or "morning").strip()
        slot_kind = _classify_slot_kind(effective_label)
        local_dt, resolved_tz = _resolve_local_datetime(timezone=timezone, now_dt=now_dt)

        iso_date = local_dt.strftime("%Y-%m-%d")
        time_str = local_dt.strftime("%H:%M")
        weekday_ru = _RUSSIAN_WEEKDAYS[local_dt.weekday()]
        month_ru = _RUSSIAN_MONTHS[local_dt.month]
        human_date = f"{local_dt.day} {month_ru} {local_dt.year} ({iso_date}), {weekday_ru}"
        day_part = _describe_time_of_day(local_dt.hour)

        all_exclusions = _merge_forbidden_topics(forbidden_topics, sensitive_topics)
        safe_topics = _filter_safe_topics(topics, all_exclusions)
        if not safe_topics:
            safe_topics = _filter_safe_topics(DEFAULT_DIGEST_TOPICS, all_exclusions)
        topics_str = ", ".join(safe_topics) if safe_topics else "нейтральные курьёзы и технологии"

        if slot_kind == "morning":
            slot_brief = (
                f"Слот: {effective_label} (утренний дайджест). Задай тон бодрого, остроумного "
                "утреннего брифинга к кофе: живой срез свежих, курьёзных и обнадёживающих событий "
                "за ночь и утро с метким утренним напутствием."
            )
        elif slot_kind == "evening":
            slot_brief = (
                f"Слот: {effective_label} (вечерний дайджест). Задай тон остроумных и ироничных "
                "итогов дня: чем мир удивил, насмешил и реально порадовал за сегодня, "
                "и заверши живой вечерней репликой перед отдыхом."
            )
        else:
            slot_brief = (
                f"Слот: {effective_label} (тематическая сводка). Собери свежий, динамичный срез "
                "главных, курьёзных и крутых событий за последние 24 часа и заверши остроумной "
                "концовкой под текущее время суток."
            )

        slot_id_note = ""
        if slot_name and slot_name.strip() and slot_name.strip() != effective_label:
            slot_id_note = f" (id: {slot_name.strip()})"

        hint_block = ""
        if prompt_hint and prompt_hint.strip():
            hint_block = f"\nДОПОЛНИТЕЛЬНЫЙ ФОКУС / ПОЖЕЛАНИЕ:\n{prompt_hint.strip()}\n"

        if previous_digest_items is None:
            resolved_prev_items = extract_previous_digest_headlines(recent_messages)
        else:
            seen_prev: set[str] = set()
            resolved_prev_items = []
            for raw_item in previous_digest_items:
                cleaned_item = _summarize_bullet_headline(str(raw_item))
                if cleaned_item and cleaned_item.lower() not in seen_prev:
                    seen_prev.add(cleaned_item.lower())
                    resolved_prev_items.append(cleaned_item)

        prev_digests_block = ""
        if resolved_prev_items:
            prev_lines = "\n".join(f"- {item}" for item in resolved_prev_items)
            prev_digests_block = (
                "\nУЖЕ ОПУБЛИКОВАННЫЕ СЮЖЕТЫ В ПРОШЛЫХ СВОДКАХ "
                "(КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО ПОВТОРЯТЬ ЭТИ НОВОСТИ, КОМПАНИИ И СОБЫТИЯ — "
                "ИЩИ НОВЫЕ ИНФОПОВОДЫ):\n"
                f"{prev_lines}\n"
            )

        context_str = _format_recent_context(recent_messages)
        exclusions_str = (
            "\n".join(f"- {topic}" for topic in all_exclusions) if all_exclusions else "- Нет"
        )

        prompt = f"""Ты — піструнькиня (Джефф), независимая, острая на язык и живая подруга в дружеском Telegram-чате.
У тебя свой взгляд на мир, своё настроение и свой вкус — ты приносишь бодрую, лаконичную подборку реальных новостей с остроумными комментариями, а не душную простыню текста и не заезженные внутренние шутки чата.

ТЕКУЩАЯ ДАТА И ВРЕМЯ:
- Дата: {human_date}
- Время: {time_str} ({resolved_tz}), время суток: {day_part}
- Режим выпуска{slot_id_note}: {slot_brief}

ОБЯЗАТЕЛЬНЫЙ ПОИСК РЕАЛЬНЫХ НОВОСТЕЙ (`search_web`):
1. ПЕРЕД тем как писать текст, ОБЯЗАТЕЛЬНО используй инструмент `search_web` (сделай максимум 1–2 ёмких сводных запроса и опирайся на поисковые сниппеты; НЕ вызывай `read_url_content`, чтобы не тратить лишние шаги), чтобы найти РЕАЛЬНЫЕ свежие новости за {iso_date} и последние 24 часа.
2. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО выдумывать новости, придумывать события, даты, компании или цитаты из головы. Если первый запрос не дал новых инфоповодов — сделай максимум один уточняющий запрос `search_web` по разрешённым направлениям (включая науку, космос, медицину и технологии).
3. Приоритетные темы: {topics_str}.
{hint_block}{prev_digests_block}
ВАЙБ ЧАТА (ПОСЛЕДНИЕ СООБЩЕНИЯ — только пассивный фон; НЕ пересказывай их и НЕ впихивай мемы/тропы чата в новости):
{context_str}

СТРОГО ЗАПРЕЩЕННЫЕ ТЕМЫ (НИ В КОЕМ СЛУЧАЕ НЕ ИСКАТЬ, НЕ УПОМИНАТЬ И НЕ НАМЕКАТЬ):
{exclusions_str}
Ни при каких обстоятельствах не включай новости, имена, локации или шутки, связанные с этим списком.

ФОРМАТ И СТИЛЬ ВЫВОДА:
1. Пиши на живом, естественном русском языке от первого лица в женском роде («я глянула», «сама удивилась», «принесла вам»).
2. Стиль: {humor_style} — живая ирония, острый ум и лёгкость без унылого официоза, морализаторства и сплошного думскроллинга.
3. Структура и баланс настроения:
   - Короткий свежий заголовок-заход (1–2 предложения) под дату и время суток. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНЫ заезженные мрачные штампы вроде «поминки по здравому смыслу», «перекличка выживших в дурдоме цивилизации», «выжившие» или «человечество снова сошло с рельсов».
   - Ровно 3–4 ёмких, лаконичных буллита (с `•` в начале строки; НЕ раздувай сводку до 4–6 длинных абзацев и не лей многословную воду — максимум 2–3 плотных предложения на буллит).
   - ОБЯЗАТЕЛЬНЫЙ ПОЗИТИВНЫЙ БАЛАНС: минимум 1 буллит должен быть про реально позитивную, крутую или обнадёживающую новость (научное открытие, медицина, космос, природа, полезные технологии), поданную живо и остроумно БЕЗ депрессивной, обесценивающей или мрачной приписки в конце.
   - Короткая бодрая или ироничная финальная фраза на 1 предложение.
4. Длина: компактный ориентир ~700–1800 символов, строго не длиннее {MAX_TELEGRAM_DIGEST_CHARS} символов (формат одного быстро читаемого сообщения в Telegram).
5. Без AI-штампов («Привет! Вот дайджест...», «По результатам поиска...», «Надеюсь, было полезно!»), без тегов `[DOC:...]` и `[REACT:...]`. Выведи только готовый текст дайджеста."""
        return prompt.strip()

    def build_fallback_digest(
        self,
        slot_name: str = "morning",
        slot_label: Optional[str] = None,
        timezone: str = "Europe/Kyiv",
        now_dt: Optional[datetime] = None,
        topics: Optional[Sequence[str]] = None,
        forbidden_topics: Optional[Sequence[str]] = None,
        sensitive_topics: Optional[Sequence[str]] = None,
    ) -> str:
        """Build deterministic offline fallback digest when no LLM provider is configured."""
        effective_label = (slot_label or slot_name or "morning").strip()
        slot_kind = _classify_slot_kind(effective_label)
        local_dt, resolved_tz = _resolve_local_datetime(timezone=timezone, now_dt=now_dt)
        date_str = local_dt.strftime("%Y-%m-%d")
        time_str = local_dt.strftime("%H:%M")

        all_exclusions = _merge_forbidden_topics(forbidden_topics, sensitive_topics)
        safe_topics = _filter_safe_topics(topics, all_exclusions)
        topic_note = safe_topics[0] if safe_topics else "технологии и абсурд"

        if slot_kind == "morning":
            header = f"☕ Утренняя сводка на {date_str} ({time_str} {resolved_tz}):"
            closing = "Заваривайте кофе, мир сам себя не доломает."
        elif slot_kind == "evening":
            header = f"🌙 Вечерние итоги за {date_str} ({time_str} {resolved_tz}):"
            closing = "День пережит, можно выдыхать и расходиться по своим делам."
        else:
            header = f"🗞 Внезапная сводка на {date_str} ({time_str} {resolved_tz}):"
            closing = "Держу в курсе, чтобы вы не скучали в тишине."

        bullets = [
            f"• По теме «{topic_note}» внешняя лента пока молчит — я честно проверила, чудес не завезли.",
            "• Алгоритмы снова обещают всё упростить, а в итоге проще не стало никому.",
            "• В интернетах стабильность: половина людей спорит ни о чём, вторая просто смотрит.",
            "• Календарь уверенно идёт дальше, а здравый смысл опять взял отгул.",
        ]
        return _truncate_telegram_text("\n".join([header, "", *bullets, "", closing]))

    async def generate_digest(
        self,
        slot_name: str = "morning",
        slot_label: Optional[str] = None,
        timezone: str = "Europe/Kyiv",
        now_dt: Optional[datetime] = None,
        topics: Optional[Sequence[str]] = None,
        prompt_hint: str = "",
        recent_messages: Optional[Sequence[ChatMessage]] = None,
        forbidden_topics: Optional[Sequence[str]] = None,
        sensitive_topics: Optional[Sequence[str]] = None,
        humor_style: str = "edgy_sarcasm",
        system_instructions: Optional[str] = None,
        fallback_when_no_provider: bool = True,
        fallback_on_error: bool = False,
        previous_digest_items: Optional[Sequence[str]] = None,
    ) -> Optional[str]:
        """Generate a real-news sarcastic digest via provider or explicit fallback."""
        effective_label = (slot_label or slot_name or "morning").strip()
        prompt = self.build_digest_prompt(
            slot_name=slot_name,
            slot_label=slot_label,
            timezone=timezone,
            now_dt=now_dt,
            topics=topics,
            prompt_hint=prompt_hint,
            recent_messages=recent_messages,
            forbidden_topics=forbidden_topics,
            sensitive_topics=sensitive_topics,
            humor_style=humor_style,
            previous_digest_items=previous_digest_items,
        )

        if self.provider is None:
            if fallback_when_no_provider:
                return self.build_fallback_digest(
                    slot_name=slot_name,
                    slot_label=slot_label,
                    timezone=timezone,
                    now_dt=now_dt,
                    topics=topics,
                    forbidden_topics=forbidden_topics,
                    sensitive_topics=sensitive_topics,
                )
            return None

        chosen_model: Optional[str] = None
        chosen_effort: Optional[str] = None
        if self.quota_manager is not None and hasattr(self.quota_manager, "select_model"):
            try:
                chosen_model, chosen_effort = self.quota_manager.select_model("proactive")
            except Exception:
                chosen_model, chosen_effort = None, None

        rate_limiter = getattr(self.provider, "is_rate_limited", None)
        if callable(rate_limiter):
            try:
                limited = (
                    rate_limiter(model=chosen_model) is True
                    if chosen_model is not None
                    else rate_limiter() is True
                )
            except TypeError:
                limited = rate_limiter() is True
            if limited:
                logger.info("Skipping news digest '%s' while provider is rate-limited.", effective_label)
                if fallback_on_error:
                    return self.build_fallback_digest(
                        slot_name=slot_name,
                        slot_label=slot_label,
                        timezone=timezone,
                        now_dt=now_dt,
                        topics=topics,
                        forbidden_topics=forbidden_topics,
                        sensitive_topics=sensitive_topics,
                    )
                return None

        if not hasattr(self.provider, "generate_response"):
            logger.warning(
                "Configured provider %r lacks generate_response; skipping digest for slot '%s'",
                type(self.provider).__name__,
                effective_label,
            )
            if fallback_on_error:
                return self.build_fallback_digest(
                    slot_name=slot_name,
                    slot_label=slot_label,
                    timezone=timezone,
                    now_dt=now_dt,
                    topics=topics,
                    forbidden_topics=forbidden_topics,
                    sensitive_topics=sensitive_topics,
                )
            return None

        resolved_sys = (
            system_instructions
            if system_instructions is not None
            else self.default_system_instructions
        )

        resp: Any = None
        tried_models: set[str] = set()
        max_tries = 1
        if self.quota_manager is not None and hasattr(self.quota_manager, "model_router"):
            fb_list = getattr(self.quota_manager.model_router, "fallback_models", None) or []
            max_tries = max(2, 1 + len(fb_list))

        for _attempt in range(max_tries):
            if _attempt > 0 and self.quota_manager is not None and hasattr(self.quota_manager, "select_model"):
                try:
                    chosen_model, chosen_effort = self.quota_manager.select_model("proactive")
                except Exception:
                    break
            if chosen_model is not None:
                if chosen_model in tried_models and len(tried_models) >= 1:
                    break
                tried_models.add(chosen_model)

            try:
                try:
                    if chosen_model is not None:
                        resp = await self.provider.generate_response(
                            prompt=prompt,
                            system_instructions=resolved_sys,
                            conversation_id=None,
                            model=chosen_model,
                            effort=chosen_effort,
                            tool_profile="chat",
                        )
                    else:
                        resp = await self.provider.generate_response(
                            prompt=prompt,
                            system_instructions=resolved_sys,
                            conversation_id=None,
                            tool_profile="chat",
                        )
                except TypeError:
                    try:
                        resp = await self.provider.generate_response(
                            prompt=prompt,
                            system_instructions=resolved_sys,
                            conversation_id=None,
                            tool_profile="chat",
                        )
                    except TypeError:
                        resp = await self.provider.generate_response(
                            prompt=prompt,
                            system_instructions=resolved_sys,
                            conversation_id=None,
                        )
                break
            except Exception as exc:
                verdict = getattr(exc, "verdict", None) or classify_error(exc)
                if (
                    chosen_model is not None
                    and self.quota_manager is not None
                    and hasattr(self.quota_manager, "record_rate_limit")
                    and hasattr(self.quota_manager, "select_model")
                    and verdict.category in (ErrorCategory.RATE_LIMIT, ErrorCategory.MODEL_NOT_FOUND)
                ):
                    self.quota_manager.record_rate_limit(
                        chosen_model,
                        retry_after=extract_retry_after(exc),
                        bucket_wide=False,
                        reason=str(exc),
                    )
                    next_model, _ = self.quota_manager.select_model("proactive")
                    if next_model and next_model not in tried_models:
                        logger.warning(
                            "Digest model %s failed (%s); falling back to %s",
                            chosen_model,
                            verdict.category.value,
                            next_model,
                        )
                        continue
                logger.warning(
                    "Provider error generating news digest for slot '%s': %s",
                    effective_label,
                    exc,
                )
                if fallback_on_error:
                    return self.build_fallback_digest(
                        slot_name=slot_name,
                        slot_label=slot_label,
                        timezone=timezone,
                        now_dt=now_dt,
                        topics=topics,
                        forbidden_topics=forbidden_topics,
                        sensitive_topics=sensitive_topics,
                    )
                return None

        if resp is None:
            if fallback_on_error:
                return self.build_fallback_digest(
                    slot_name=slot_name,
                    slot_label=slot_label,
                    timezone=timezone,
                    now_dt=now_dt,
                    topics=topics,
                    forbidden_topics=forbidden_topics,
                    sensitive_topics=sensitive_topics,
                )
            return None

        usage = getattr(resp, "usage", None)
        if (
            usage is not None
            and self.quota_manager is not None
            and hasattr(self.quota_manager, "record_usage")
        ):
            try:
                model_name = getattr(resp, "model", None) or chosen_model or "unknown"
                rec = self.quota_manager.record_usage(
                    usage,
                    model=model_name,
                    source="proactive",
                )
                if inspect.isawaitable(rec):
                    await rec
            except Exception as rec_exc:
                logger.debug("Failed to record proactive digest usage: %s", rec_exc)

        if hasattr(resp, "text"):
            raw_text = resp.text or ""
        elif isinstance(resp, str):
            raw_text = resp
        else:
            raw_text = ""

        cleaned = raw_text.strip()
        if not cleaned:
            logger.warning(
                "Empty response received while generating news digest for slot '%s'",
                effective_label,
            )
            if fallback_on_error:
                return self.build_fallback_digest(
                    slot_name=slot_name,
                    slot_label=slot_label,
                    timezone=timezone,
                    now_dt=now_dt,
                    topics=topics,
                    forbidden_topics=forbidden_topics,
                    sensitive_topics=sensitive_topics,
                )
            return None

        return _truncate_telegram_text(cleaned)
