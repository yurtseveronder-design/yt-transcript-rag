"""A searchable library of video transcripts, built on compact-rag."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from compact_rag import Document, Index
from compact_rag.generators import Generator
from compact_rag.text import tokenize

from .captions import build_windows, fmt_time, parse_captions, time_at_word

_ID_IN_NAME = re.compile(r"\[([A-Za-z0-9_-]{11})\]")
_LANG_SUFFIX = re.compile(r"\.[a-z]{2,3}(?:-[A-Za-z0-9]+)*$")
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass(frozen=True)
class Moment:
    """A passage of a video that matches a query."""

    video_id: str
    title: str
    start: float  # where the passage begins
    end: float
    text: str  # the whole passage
    score: float
    rank: int
    at: float = 0.0  # the second inside the passage where the best-matching words are said

    @property
    def url(self) -> str | None:
        """Timestamped link, or None when ``video_id`` is not a real 11-character YouTube id."""
        if _VIDEO_ID.match(self.video_id):
            return f"https://youtu.be/{self.video_id}?t={int(self.at)}"
        return None

    @property
    def timestamp(self) -> str:
        return fmt_time(self.at)


@dataclass
class VideoAnswer:
    text: str
    moments: list[Moment]
    grounded: bool


def _best_start(tokens: list[str], query: str, words: int) -> int:
    """Index of the first word of the ``words``-long stretch that best matches ``query``.

    Stretches covering more *different* query terms win; ties go to the one with more hits.
    """
    if len(tokens) <= words:
        return 0
    wanted = set(tokenize(query))
    found = [set(tokenize(t)) & wanted for t in tokens]
    best_i, best_score = 0, (-1, -1)
    for i in range(len(tokens) - words + 1):
        window = found[i : i + words]
        score = (len(set().union(*window)), sum(1 for f in window if f))
        if score > best_score:
            best_i, best_score = i, score
    return best_i


def snippet(text: str, query: str, words: int = 35) -> str:
    """The ``words``-long stretch of ``text`` that best matches ``query``."""
    tokens = text.split()
    if len(tokens) <= words:
        return text
    i = _best_start(tokens, query, words)
    return (
        ("... " if i else "")
        + " ".join(tokens[i : i + words])
        + (" ..." if i + words < len(tokens) else "")
    )


class SnippetGenerator:
    """Offline "answer": the best-matching stretch of the top passage, with a citation."""

    def __init__(self, words: int = 45) -> None:
        self.words = words

    def __call__(self, question: str, contexts: Sequence[str]) -> str:
        return f"{snippet(contexts[0], question, self.words)} [1]" if contexts else ""


def guess_id_and_title(path: str | os.PathLike) -> tuple[str, str]:
    """Read ``Title [VIDEOID].en.vtt`` (yt-dlp's default name). Falls back to the file name."""
    stem = Path(path).name
    for ext in (".vtt", ".srt", ".json3", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    stem = _LANG_SUFFIX.sub("", stem)
    m = _ID_IN_NAME.search(stem)
    video_id = m.group(1) if m else stem
    title = _ID_IN_NAME.sub("", stem).strip(" -_") or video_id
    return video_id, title


class Library:
    """Add caption files, then search for moments or ask questions.

    The saved file is a plain compact-rag index (JSON), so it can also be read with
    ``compact_rag.Index.load``.
    """

    def __init__(self, window: float = 90.0, step: float = 60.0, index: Index | None = None):
        self.window, self.step = window, step
        # Windows are sized by time, so the text chunker must not split them again.
        self.index = index or Index(chunk_size=3000, overlap=0)

    # -- building ----------------------------------------------------------
    def add_captions(
        self, text: str, video_id: str, title: str | None = None, fmt: str | None = None
    ) -> int:
        """Index caption text for one video; returns the number of passages added."""
        cues = parse_captions(text, fmt)
        docs = [
            Document(
                text=body,
                source=f"youtube:{video_id}",
                metadata={
                    "video_id": video_id,
                    "title": title or video_id,
                    "start": w.start,
                    "end": w.end,
                    "window": self.window,
                    "marks": [list(m) for m in w.marks],
                },
            )
            for w in build_windows(cues, self.window, self.step)
            for body in [w.text]
        ]
        return self.index.add_documents(docs)

    def add_file(
        self, path: str | os.PathLike, video_id: str | None = None, title: str | None = None
    ) -> int:
        guessed_id, guessed_title = guess_id_and_title(path)
        fmt = "json3" if str(path).lower().endswith((".json3", ".json")) else None
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return self.add_captions(text, video_id or guessed_id, title or guessed_title, fmt)

    # -- querying ----------------------------------------------------------
    def videos(self) -> dict[str, dict]:
        """{video_id: {"title": ..., "passages": n, "seconds": covered}}"""
        out: dict[str, dict] = {}
        for c in self.index.chunks:
            v = out.setdefault(
                c.metadata["video_id"],
                {"title": c.metadata["title"], "passages": 0, "seconds": 0.0},
            )
            v["passages"] += 1
            v["seconds"] = max(v["seconds"], c.metadata["end"])
        return out

    def search(
        self, query: str, k: int = 5, mode: str = "auto", video_id: str | None = None
    ) -> list[Moment]:
        """Best moments for ``query``. Overlapping hits from one video are merged to the best."""
        results = self.index.search(query, k=max(k * 6, 20), mode=mode)  # type: ignore[arg-type]
        kept: list[Moment] = []
        for r in results:
            md = r.chunk.metadata
            if video_id and md["video_id"] != video_id:
                continue
            # Passages overlap when their starts are closer than one window apart.
            reach = md.get("window", self.window)
            if any(
                m.video_id == md["video_id"] and abs(m.start - md["start"]) < reach for m in kept
            ):
                continue
            words = r.chunk.text.split()
            at = time_at_word(md.get("marks", []), _best_start(words, query, 12))
            kept.append(
                Moment(
                    md["video_id"],
                    md["title"],
                    md["start"],
                    md["end"],
                    r.chunk.text,
                    r.score,
                    len(kept) + 1,
                    at,
                )
            )
            if len(kept) == k:
                break
        return kept

    def ask(
        self, question: str, generator: Generator | None = None, k: int = 4, min_score: float = 0.0
    ) -> VideoAnswer:
        """Retrieve moments, then answer from them. Refuses when nothing relevant matches."""
        moments = self.search(question, k=k)
        if not moments or moments[0].score <= min_score:
            return VideoAnswer("I couldn't find that in the indexed videos.", [], False)
        # The generator sees the de-duplicated moments in rank order, so "[1]" means moments[0].
        text = (generator or SnippetGenerator())(question, [m.text for m in moments])
        return VideoAnswer(text, moments, True)

    # -- persistence -------------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        self.index.save(path)

    @classmethod
    def load(cls, path: str | os.PathLike, window: float = 90.0, step: float = 60.0) -> Library:
        return cls(window, step, index=Index.load(path))
