"""A searchable library of video transcripts, built on compact-rag."""

from __future__ import annotations

import difflib
import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from compact_rag import Document, Embedder, Index
from compact_rag.generators import Generator
from compact_rag.text import tokenize

from .captions import build_windows, fmt_time, parse_captions, time_at_word

_ID_IN_NAME = re.compile(r"\[([A-Za-z0-9_-]{11})\]")
_LANG_SUFFIX = re.compile(r"\.[a-z]{2,3}(?:-[A-Za-z0-9]+)*$")
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_NUMBER = re.compile(r"^\d+$")
# Filler that is frequent in speech but says nothing about a video's subject.
_FILLER = frozenset(
    """about after again also always another around back because before being could dont each even
    every first from going gonna good great here just know like little make more most much need
    next once only other over really right same should some still sure take than that them then
    thing think those through time very want well while will with would your four five six seven
    eight nine three""".split()  # noqa: SIM905
)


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

    def __init__(
        self,
        window: float = 90.0,
        step: float = 60.0,
        index: Index | None = None,
        embedder: Embedder | None = None,
    ):
        self.window, self.step = window, step
        # Windows are sized by time, so the text chunker must not split them again.
        self.index = index or Index(chunk_size=3000, overlap=0, embedder=embedder)
        self._vocab: Counter[str] | None = None
        self._vocab_size = -1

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

    # -- forgiving queries -------------------------------------------------
    def _words(self) -> Counter[str]:
        """Every (plural-folded) word spoken anywhere in the library, with counts."""
        if self._vocab is None or self._vocab_size != len(self.index.chunks):
            vocab: Counter[str] = Counter()
            for c in self.index.chunks:
                vocab.update(tokenize(c.text))
            self._vocab, self._vocab_size = vocab, len(self.index.chunks)
        return self._vocab

    def rewrite(self, query: str) -> tuple[str, list[str]]:
        """Make a query more forgiving, touching only words nobody says in these videos.

        A word that never occurs is matched to close spellings ("puncure" -> "puncture") and
        to words it starts or is a stem of ("floating" -> "float", "ferment" -> "fermentation").
        Words that do occur are left alone, so a good query is never diluted.
        Returns the new query and a human-readable note for each change.
        """
        vocab = self._words()
        extra: list[str] = []
        notes: list[str] = []
        for tok in dict.fromkeys(tokenize(query)):
            if tok in vocab or len(tok) < 4:
                continue
            near = [w for w in vocab if len(w) >= 4 and (w.startswith(tok) or tok.startswith(w))]
            near += difflib.get_close_matches(tok, list(vocab), n=2, cutoff=0.8)
            near = sorted(dict.fromkeys(near), key=lambda w: -vocab[w])[:3]
            if near:
                extra += near
                notes.append(f"'{tok}' is never said; also trying: {', '.join(near)}")
        return (f"{query} {' '.join(extra)}" if extra else query), notes

    def topics(self, video_id: str | None = None, n: int = 8) -> dict[str, list[str]]:
        """The most characteristic words of each video: a quick answer to "what is in here?".

        Words are ranked by how often a video says them, discounted by how many other
        videos say them too.
        """
        per: dict[str, Counter[str]] = {}
        for c in self.index.chunks:
            per.setdefault(c.metadata["video_id"], Counter()).update(tokenize(c.text))
        spread = Counter(w for counts in per.values() for w in counts)
        out: dict[str, list[str]] = {}
        for vid, counts in per.items():
            if video_id and vid != video_id:
                continue
            scored = {
                w: k * math.log(1 + len(per) / spread[w])
                for w, k in counts.items()
                if len(w) >= 4 and w not in _FILLER and not _NUMBER.match(w)
            }
            out[vid] = sorted(scored, key=lambda w: (-scored[w], w))[:n]
        return out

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
        query, _ = self.rewrite(query)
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
            return VideoAnswer(self._not_found(), [], False)
        # The generator sees the de-duplicated moments in rank order, so "[1]" means moments[0].
        text = (generator or SnippetGenerator())(question, [m.text for m in moments])
        return VideoAnswer(text, moments, True)

    def _not_found(self) -> str:
        tops = self.topics(n=4)
        if not tops:
            return "The library is empty."
        hint = "; ".join(", ".join(words) for words in tops.values() if words)
        return (
            "I couldn't find that in the indexed videos. "
            "Use words the speaker might say. These videos talk about: " + hint
        )

    # -- persistence -------------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        self.index.save(path)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        window: float = 90.0,
        step: float = 60.0,
        embedder: Embedder | None = None,
    ) -> Library:
        """Load a saved library. Pass the same embedder it was built with, if any."""
        return cls(window, step, index=Index.load(path, embedder=embedder))
