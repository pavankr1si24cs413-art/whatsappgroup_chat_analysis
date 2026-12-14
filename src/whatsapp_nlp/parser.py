"""Robust multi-format WhatsApp group chat parser (Android & iOS, .txt & .zip)."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence, Tuple


# Matches Android ("12/05/2026, 9:42 pm - ...") and iOS ("[12/05/2026, 9:42:15 PM] ...") lines
_ANDROID_LINE_RE = re.compile(
    r"^(\d{1,4}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4}),?\s+"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[apAP]\.?[mM]\.?)?)\s+[-–]\s+(.*)$"
)
_IOS_LINE_RE = re.compile(
    r"^\[(\d{1,4}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4}),?\s+"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[apAP]\.?[mM]\.?)?)\]\s+(.*)$"
)

_URL_RE = re.compile(r"https?://[^\s<>\"{}|\\^`\[\]]+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@([A-Za-z0-9_.-]+)")

# Broad Unicode emoji range + variation selectors/ZWJ sequences
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"  # chess, extended-A
    "\U00002600-\U000027BF"  # dingbats & misc symbols
    "\U0001F1E6-\U0001F1FF"  # flags
    "]"
)

_MEDIA_PATTERNS = (
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "document omitted",
    "gif omitted",
    "contact card omitted",
)

_DELETED_PATTERNS = (
    "this message was deleted",
    "you deleted this message",
    "this message was deleted.",
    "you deleted this message.",
)

_SYSTEM_PHRASES = (
    "messages and calls are end-to-end encrypted",
    "created group",
    "changed the subject",
    "changed this group's icon",
    "changed the group description",
    "deleted this group's icon",
    "joined using this group's invite link",
    "changed their phone number",
    "security code changed",
    "disappearing messages",
    "pinned a message",
    "started a call",
)

_SYSTEM_ACTION_RE = re.compile(
    r"^(?:You|.+?)\s+(?:added|removed|left|joined|changed|created|pinned)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedMessage:
    """Represents a single parsed WhatsApp message."""

    index: int
    timestamp: datetime
    sender: str
    text: str
    is_system: bool = False
    is_media: bool = False
    is_deleted: bool = False
    is_edited: bool = False
    is_question: bool = False
    urls: List[str] = field(default_factory=list)
    mentions: List[str] = field(default_factory=list)
    emojis: List[str] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0


@dataclass
class ParsedChat:
    """Container for an entire parsed WhatsApp export."""

    messages: List[ParsedMessage]
    system_messages: List[ParsedMessage]
    participants: List[str]
    format_detected: str
    date_order: str
    raw_line_count: int


def _clean_line(line: str) -> str:
    """Remove invisible Unicode directional marks and normalize non-breaking spaces."""
    return (
        line.replace("\ufeff", "")
        .replace("\u200e", "")
        .replace("\u200f", "")
        .replace("\u202a", "")
        .replace("\u202c", "")
        .replace("\u202f", " ")
        .replace("\xa0", " ")
    )


def _match_header(line: str) -> Optional[Tuple[str, str, str, str]]:
    """Return (date_str, time_str, body, style) if line starts a WhatsApp message."""
    m = _ANDROID_LINE_RE.match(line)
    if m:
        return m.group(1), m.group(2), m.group(3), "android"
    m = _IOS_LINE_RE.match(line)
    if m:
        return m.group(1), m.group(2), m.group(3), "ios"
    return None


def _infer_date_order(date_strings: Sequence[str]) -> str:
    """Infer whether numeric dates are DMY, MDY, or YMD across the whole chat."""
    for ds in date_strings:
        parts = re.split(r"[\/\.\-]", ds)
        if len(parts) != 3:
            continue
        if len(parts[0]) == 4:
            return "YMD"
        p0, p1 = int(parts[0]), int(parts[1])
        if p0 > 12:
            return "DMY"
        if p1 > 12:
            return "MDY"
    return "DMY"


def _parse_datetime(date_str: str, time_str: str, date_order: str) -> Optional[datetime]:
    """Parse date and time strings into a naive local datetime."""
    parts = re.split(r"[\/\.\-]", date_str)
    if len(parts) != 3:
        return None
    try:
        if date_order == "YMD" or len(parts[0]) == 4:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        elif date_order == "MDY":
            month, day, year = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        if year < 100:
            year += 2000
    except ValueError:
        return None

    clean_time = re.sub(r"\s+", " ", time_str.strip()).replace(".", "").upper()
    time_formats = ("%I:%M:%S %p", "%I:%M %p", "%H:%M:%S", "%H:%M")
    for fmt in time_formats:
        try:
            t = datetime.strptime(clean_time, fmt)
            return datetime(year, month, day, t.hour, t.minute, t.second)
        except ValueError:
            continue
    return None


def _has_system_phrase(text: str) -> bool:
    """Return True if text contains a known WhatsApp system notification phrase."""
    lowered = text.strip().lower()
    return any(phrase in lowered for phrase in _SYSTEM_PHRASES)


def _extract_emojis(text: str) -> List[str]:
    return _EMOJI_RE.findall(text)


def _count_words(text: str, is_media: bool, is_deleted: bool) -> int:
    if is_media or is_deleted:
        return 0
    cleaned = _URL_RE.sub("", text)
    tokens = re.findall(r"[A-Za-z0-9'\u0900-\u097F]+", cleaned)
    return len(tokens)


def parse_whatsapp_bytes(raw_bytes: bytes, filename: str = "chat.txt") -> ParsedChat:
    """Parse either a .txt file or a .zip archive containing a WhatsApp chat export."""
    if filename.lower().endswith(".zip") or zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            txt_candidates = [
                info
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".txt")
            ]
            if not txt_candidates:
                raise ValueError("ZIP archive does not contain any .txt WhatsApp chat export.")
            # Prefer _chat.txt (iOS) or the largest .txt file
            txt_candidates.sort(
                key=lambda i: (0 if i.filename.lower().endswith("_chat.txt") else 1, -i.file_size)
            )
            chosen = txt_candidates[0]
            text = zf.read(chosen.filename).decode("utf-8", errors="replace")
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
    return parse_whatsapp_chat(text)


def parse_whatsapp_chat(raw_text: str) -> ParsedChat:
    """Parse raw WhatsApp exported text into structured messages."""
    lines = [_clean_line(line) for line in raw_text.splitlines()]
    raw_entries: List[Tuple[str, str, str, str]] = []
    styles = set()

    for line in lines:
        if not line.strip():
            if raw_entries:
                d, t, b, s = raw_entries[-1]
                raw_entries[-1] = (d, t, f"{b}\n", s)
            continue
        header = _match_header(line)
        if header:
            raw_entries.append(header)
            styles.add(header[3])
        elif raw_entries:
            d, t, b, s = raw_entries[-1]
            raw_entries[-1] = (d, t, f"{b}\n{line}", s)

    if not raw_entries:
        raise ValueError(
            "No valid WhatsApp messages found. Ensure the file is a standard WhatsApp .txt or .zip export."
        )

    date_order = _infer_date_order([entry[0] for entry in raw_entries])
    messages: List[ParsedMessage] = []
    system_messages: List[ParsedMessage] = []
    participants_seen: dict[str, None] = {}

    for date_str, time_str, body, _ in raw_entries:
        dt = _parse_datetime(date_str, time_str, date_order)
        if dt is None:
            continue

        body_clean = body.strip()
        if ": " in body_clean:
            candidate_sender, candidate_text = body_clean.split(": ", 1)
            # Guard against system messages containing ": " inside group names or URLs
            if len(candidate_sender) > 60 or _has_system_phrase(body_clean):
                sender, msg_text = "System", body_clean
                is_sys = True
            else:
                sender, msg_text = candidate_sender.strip(), candidate_text.strip()
                is_sys = _has_system_phrase(msg_text)
        else:
            sender, msg_text = "System", body_clean
            is_sys = True

        if is_sys:
            system_messages.append(
                ParsedMessage(
                    index=len(system_messages),
                    timestamp=dt,
                    sender=sender,
                    text=msg_text,
                    is_system=True,
                )
            )
            continue

        is_edited = False
        if "<this message was edited>" in msg_text.lower():
            is_edited = True
            msg_text = re.sub(r"<this message was edited>", "", msg_text, flags=re.IGNORECASE).strip()

        lowered = msg_text.lower()
        is_media = any(p in lowered for p in _MEDIA_PATTERNS) or lowered.startswith("<attached:")
        is_deleted = any(lowered == p or p in lowered for p in _DELETED_PATTERNS)

        urls = _URL_RE.findall(msg_text) if not is_media and not is_deleted else []
        mentions = _MENTION_RE.findall(msg_text) if not is_media and not is_deleted else []
        emojis = _extract_emojis(msg_text) if not is_media and not is_deleted else []
        is_question = "?" in msg_text and not is_media and not is_deleted and not urls
        if "?" in msg_text and urls:
            # Avoid counting URL query strings as questions unless prose ends with ?
            prose = _URL_RE.sub("", msg_text)
            is_question = "?" in prose

        word_count = _count_words(msg_text, is_media, is_deleted)
        participants_seen.setdefault(sender, None)

        messages.append(
            ParsedMessage(
                index=len(messages),
                timestamp=dt,
                sender=sender,
                text=msg_text,
                is_system=False,
                is_media=is_media,
                is_deleted=is_deleted,
                is_edited=is_edited,
                is_question=is_question,
                urls=urls,
                mentions=mentions,
                emojis=emojis,
                word_count=word_count,
                char_count=len(msg_text),
            )
        )

    if not messages:
        raise ValueError("Only system notices were found; no user chat messages to analyze.")

    format_detected = "mixed" if len(styles) > 1 else next(iter(styles))
    return ParsedChat(
        messages=messages,
        system_messages=system_messages,
        participants=list(participants_seen.keys()),
        format_detected=format_detected,
        date_order=date_order,
        raw_line_count=len(lines),
    )
