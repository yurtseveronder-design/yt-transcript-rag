"""ytrag: search and ask questions across video captions, with timestamped links."""

__version__ = "0.3.0"

from .captions import Cue, build_windows, fmt_time, parse_captions
from .embed import OpenAICompatibleEmbedder
from .library import Library, Moment, SnippetGenerator, VideoAnswer, guess_id_and_title, snippet

__all__ = [
    "Cue",
    "Library",
    "Moment",
    "OpenAICompatibleEmbedder",
    "SnippetGenerator",
    "VideoAnswer",
    "__version__",
    "build_windows",
    "fmt_time",
    "guess_id_and_title",
    "parse_captions",
    "snippet",
]
