"""Parse caption files (WebVTT, SRT, yt-dlp ``json3``) into timed cues.

YouTube's automatic captions use a "rolling" WebVTT layout: each cue repeats the previous
line and adds a new one, with tiny 10 ms cues in between. Naively joining the cues makes
every sentence appear two or three times, so repeated lines are dropped.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_TAGS = re.compile(r"<[^>]*>")
_SOUND = re.compile(r"[\[(][^\])]{1,30}[\])]")  # [Music], (applause)
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Cue:
    start: float  # seconds
    end: float
    text: str


def _seconds(match: re.Match[str]) -> float:
    h, m, s, ms = match.groups()
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _clean(line: str) -> str:
    return _SPACE.sub(" ", html.unescape(_TAGS.sub("", line))).strip()


def _parse_timed_text(text: str) -> list[Cue]:
    """WebVTT and SRT share one block layout: optional id, a ``a --> b`` line, text lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    cues: list[Cue] = []
    previous: set[str] = set()
    for block in re.split(r"\n\s*\n", text):
        lines = block.split("\n")
        idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if idx is None:  # WEBVTT header, NOTE, STYLE
            continue
        left, right = lines[idx].split("-->", 1)
        t1, t2 = _TS.search(left), _TS.search(right)
        if not (t1 and t2):
            continue
        start, end = _seconds(t1), _seconds(t2)
        body = [c for c in (_clean(line) for line in lines[idx + 1 :]) if c]
        # Rolling auto-captions repeat lines inside multi-line cues and in ~10 ms cues.
        # A single normal-length cue that repeats the last line is real speech: keep it.
        drop_repeats = len(body) > 1 or (end - start) < 0.5
        fresh = [line for line in body if not (drop_repeats and line in previous)]
        previous = set(body)
        fresh = [line for line in fresh if not _SOUND.fullmatch(line)]
        if fresh:
            cues.append(Cue(start, max(end, start), " ".join(fresh)))
    return cues


def _parse_json3(text: str) -> list[Cue]:
    data = json.loads(text)
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        raise ValueError("not a json3 caption file (no 'events' list)")
    cues = []
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        line = _clean("".join(s.get("utf8", "") for s in segs).replace("\n", " "))
        if not line or _SOUND.fullmatch(line):
            continue
        start = ev.get("tStartMs", 0) / 1000
        cues.append(Cue(start, start + ev.get("dDurationMs", 0) / 1000, line))
    return cues


def parse_captions(text: str, fmt: str | None = None) -> list[Cue]:
    """Parse caption text. ``fmt`` is ``vtt``, ``srt`` or ``json3``; guessed when omitted."""
    fmt = fmt or ("json3" if text.lstrip().startswith("{") else "vtt")
    if fmt == "json3":
        cues = _parse_json3(text)
    elif fmt in {"vtt", "srt"}:
        cues = _parse_timed_text(text)
    else:
        raise ValueError(f"unknown caption format: {fmt!r}")
    if not cues:
        raise ValueError("no caption cues found")
    return cues


@dataclass(frozen=True)
class Window:
    """A passage of speech: its text plus ``(word_index, seconds)`` marks, one per cue.

    The marks let a match inside the passage be linked to the second it was actually said.
    """

    start: float
    end: float
    text: str
    marks: tuple[tuple[int, float], ...]


def build_windows(
    cues: list[Cue], window: float = 90.0, step: float = 60.0, max_chars: int = 2400
) -> list[Window]:
    """Group cues into overlapping time windows.

    A window spans about ``window`` seconds (or ``max_chars`` of text) and the next one starts
    ``step`` seconds later, so a sentence cut by one window sits whole inside the next.
    """
    if window <= 0 or step <= 0:
        raise ValueError("window and step must be positive")
    out: list[Window] = []
    i = 0
    while i < len(cues):
        start = cues[i].start
        parts: list[str] = []
        marks: list[tuple[int, float]] = []
        words = size = 0
        j = i
        while j < len(cues):
            c = cues[j]
            if j > i and (c.end - start > window or size + len(c.text) + 1 > max_chars):
                break
            marks.append((words, c.start))
            parts.append(c.text)
            words += len(c.text.split())
            size += len(c.text) + 1
            j += 1
        out.append(Window(start, cues[j - 1].end, " ".join(parts), tuple(marks)))
        if j >= len(cues):
            break
        nxt = next((k for k in range(i + 1, len(cues)) if cues[k].start >= start + step), j)
        i = max(nxt, i + 1)
    return out


def time_at_word(marks: Sequence[tuple[int, float]], word_index: int) -> float:
    """Seconds at which the cue containing ``word_index`` starts."""
    at = marks[0][1] if marks else 0.0
    for first_word, seconds in marks:
        if first_word > word_index:
            break
        at = seconds
    return at


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
