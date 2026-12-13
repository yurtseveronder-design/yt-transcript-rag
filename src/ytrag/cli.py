"""``ytrag add | search | ask | videos``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from compact_rag import AnthropicGenerator, GeneratorError, OpenAICompatibleGenerator

from . import __version__
from .captions import fmt_time
from .embed import OpenAICompatibleEmbedder
from .library import Library, snippet


def _generator(args: argparse.Namespace):
    if args.llm == "offline":
        return None
    model = args.model or os.environ.get("YTRAG_MODEL")
    if not model:
        raise SystemExit("error: --model (or $YTRAG_MODEL) is required for this --llm")
    if args.llm == "anthropic":
        return AnthropicGenerator(model=model)
    base = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return OpenAICompatibleGenerator(model=model, base_url=base)


def _embedder(args: argparse.Namespace):
    model = args.embed_model or os.environ.get("YTRAG_EMBED_MODEL")
    if not model:
        return None
    base = args.embed_base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return OpenAICompatibleEmbedder(model=model, base_url=base)


def _add_embed_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embed-model",
        help="embedding model for meaning-based search (or $YTRAG_EMBED_MODEL); "
        "use the same one for add, search and ask",
    )
    parser.add_argument(
        "--embed-base-url", help="OpenAI-compatible base URL for embeddings (e.g. Ollama)"
    )


def _print_moments(moments, query: str, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "rank": m.rank,
                        "video_id": m.video_id,
                        "title": m.title,
                        "start": m.start,
                        "timestamp": m.timestamp,
                        "url": m.url,
                        "score": round(m.score, 4),
                        "text": m.text,
                    }
                    for m in moments
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    if not moments:
        print("No matches.")
    for m in moments:
        print(f"[{m.rank}] {m.timestamp}  {m.title}")
        if m.url:
            print(f"    {m.url}")
        print(f"    {snippet(m.text, query, 30)}")


def _cmd_add(args: argparse.Namespace) -> int:
    out = Path(args.output)
    lib = (
        Library.load(out, args.window, args.step, embedder=_embedder(args))
        if out.exists()
        else Library(args.window, args.step, embedder=_embedder(args))
    )
    paths: list[Path] = []
    for raw in args.files:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(p)
        paths += (
            sorted(q for q in p.rglob("*") if q.suffix.lower() in {".vtt", ".srt", ".json3"})
            if p.is_dir()
            else [p]
        )
    if (args.id or args.title) and len(paths) != 1:
        raise ValueError("--id/--title only work with exactly one caption file")
    for p in paths:
        added = lib.add_file(p, args.id, args.title)
        print(f"{p.name}: {added} passage(s)")
    lib.save(out)
    print(f"Library: {len(lib.videos())} video(s), {len(lib.index)} passage(s) -> {out}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    lib = Library.load(args.library, embedder=_embedder(args))
    for note in lib.rewrite(args.query)[1]:
        print(f"note: {note}", file=sys.stderr)
    moments = lib.search(args.query, k=args.k, video_id=args.video)
    _print_moments(moments, args.query, args.json)
    if not moments and not args.json:
        print(lib._not_found())
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    lib = Library.load(args.library, embedder=_embedder(args))
    if not args.json:
        for note in lib.rewrite(args.question)[1]:
            print(f"note: {note}", file=sys.stderr)
    ans = lib.ask(args.question, _generator(args), k=args.k, min_score=args.min_score)
    if args.json:
        print(
            json.dumps(
                {
                    "answer": ans.text,
                    "grounded": ans.grounded,
                    "sources": [
                        {"n": i, "title": m.title, "timestamp": m.timestamp, "url": m.url}
                        for i, m in enumerate(ans.moments, 1)
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    print(ans.text)
    if ans.moments:
        print("\nSources:")
        for i, m in enumerate(ans.moments, 1):
            print(f"  [{i}] {m.title} at {m.timestamp}" + (f"  {m.url}" if m.url else ""))
    return 0


def _cmd_videos(args: argparse.Namespace) -> int:
    lib = Library.load(args.library)
    vids, tops = lib.videos(), lib.topics(n=6)
    for vid, v in sorted(vids.items(), key=lambda kv: kv[1]["title"].lower()):
        print(f"{vid}  {v['title']}  ({v['passages']} passages, {fmt_time(v['seconds'])})")
        if tops.get(vid):
            print(f"    about: {', '.join(tops[vid])}")
    if not vids:
        print("Library is empty.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ytrag", description="Search and ask questions across video captions."
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("add", help="index caption files (.vtt, .srt, .json3) or folders of them")
    a.add_argument("files", nargs="+")
    a.add_argument(
        "-o", "--output", default="library.json", help="created, or extended if it exists"
    )
    _add_embed_options(a)
    a.add_argument("--id", help="YouTube video id (single file only)")
    a.add_argument("--title", help="video title (single file only)")
    a.add_argument("--window", type=float, default=90.0, help="seconds of speech per passage")
    a.add_argument("--step", type=float, default=60.0, help="seconds between passage starts")
    a.set_defaults(func=_cmd_add)

    s = sub.add_parser("search", help="find the moments that match a query")
    s.add_argument("library")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--video", help="only this video id")
    _add_embed_options(s)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_search)

    q = sub.add_parser("ask", help="answer a question, citing timestamps")
    q.add_argument("library")
    q.add_argument("question")
    q.add_argument("-k", type=int, default=4)
    q.add_argument("--llm", choices=["offline", "anthropic", "openai"], default="offline")
    q.add_argument("--model")
    q.add_argument("--base-url", help="OpenAI-compatible base URL (e.g. Ollama)")
    q.add_argument("--min-score", type=float, default=0.0)
    _add_embed_options(q)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_cmd_ask)

    v = sub.add_parser("videos", help="list indexed videos")
    v.add_argument("library")
    v.set_defaults(func=_cmd_videos)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, GeneratorError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
