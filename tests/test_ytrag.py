from pathlib import Path

import pytest

from ytrag import Library
from ytrag.captions import Cue, build_windows, fmt_time, parse_captions, time_at_word
from ytrag.cli import main
from ytrag.library import guess_id_and_title, snippet

CAPS = Path(__file__).resolve().parent.parent / "examples" / "captions"

VTT = """WEBVTT

00:00:00.000 --> 00:00:02.000
hello <c>there</c> everyone

00:00:02.000 --> 00:00:02.010
hello there everyone

00:00:02.010 --> 00:00:04.000
hello there everyone
welcome &amp; enjoy

00:00:04.000 --> 00:00:06.000
[Music]
"""

SRT = """1
00:00:01,000 --> 00:00:03,000
first line

2
00:01:05,500 --> 00:01:08,000
second line
"""


def test_vtt_strips_tags_entities_music_and_rolling_duplicates():
    cues = parse_captions(VTT)
    text = " ".join(c.text for c in cues)
    assert "<c>" not in text and "[Music]" not in text
    assert "welcome & enjoy" in text
    assert text.count("hello there everyone") == 1


def test_srt_times():
    cues = parse_captions(SRT)
    assert [c.start for c in cues] == [1.0, 65.5]
    assert cues[1].text == "second line"


def test_json3_and_autodetect():
    data = (
        '{"events":[{"tStartMs":1000,"dDurationMs":2000,'
        '"segs":[{"utf8":"hi "},{"utf8":"you"}]},{"tStartMs":5000}]}'
    )
    cues = parse_captions(data)
    assert len(cues) == 1 and cues[0].start == 1.0 and cues[0].text == "hi you"


def test_legitimate_repeat_is_kept():
    srt = (
        "1\n00:00:00,000 --> 00:00:03,000\nno no no\n\n2\n00:00:10,000 --> 00:00:13,000\nno no no\n"
    )
    assert len(parse_captions(srt)) == 2


def test_windows_overlap_and_cover_everything():
    cues = [Cue(i * 10.0, i * 10.0 + 10, f"w{i}") for i in range(12)]
    wins = build_windows(cues, window=40, step=20)
    assert wins[0].start == 0 and wins[1].start == 20
    assert "w11" in wins[-1].text
    assert all(w.end - w.start <= 40 + 1e-6 for w in wins)


def test_windows_validate_and_handle_empty():
    assert build_windows([]) == []
    with pytest.raises(ValueError):
        build_windows([Cue(0, 1, "x")], window=0)


def test_time_at_word_and_fmt():
    marks = ((0, 0.0), (5, 12.0), (9, 30.0))
    assert time_at_word(marks, 0) == 0.0
    assert time_at_word(marks, 6) == 12.0
    assert time_at_word(marks, 99) == 30.0
    assert fmt_time(3725) == "1:02:05" and fmt_time(75) == "1:15"


def test_snippet_prefers_query_terms():
    text = " ".join(["filler"] * 40 + ["salt", "water", "ratio"] + ["filler"] * 40)
    out = snippet(text, "salt water ratio", 10)
    assert "salt water ratio" in out and out.startswith("...")


def test_guess_id_and_title():
    assert guess_id_and_title("My Video [abcdefghijk].en.vtt") == ("abcdefghijk", "My Video")


def _lib() -> Library:
    lib = Library(window=30, step=20)
    for f in sorted(CAPS.iterdir()):
        lib.add_file(f)
    return lib


def test_search_finds_right_video_with_exact_moment_link():
    hits = _lib().search("how much salt for the water", k=3)
    assert hits[0].video_id == "SAMPLE00001"
    assert hits[0].at >= hits[0].start
    assert hits[0].url is None or hits[0].url.endswith(f"?t={int(hits[0].at)}")


def test_ask_refuses_off_topic():
    ans = _lib().ask("who won the world cup?")
    assert not ans.moments


def test_ask_cites_sources():
    ans = _lib().ask("how much salt for the pasta water?")
    assert ans.moments and ans.moments[0].video_id == "SAMPLE00001"


def test_save_load_roundtrip(tmp_path):
    lib = _lib()
    path = tmp_path / "lib.json"
    lib.save(path)
    again = Library.load(path, window=30, step=20)
    assert set(again.videos()) == set(lib.videos())
    assert again.search("tyre", k=1)[0].video_id == "SAMPLE00002"


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "lib.json"
    assert main(["add", str(CAPS), "-o", str(out), "--window", "30", "--step", "20"]) == 0
    assert main(["videos", str(out)]) == 0
    assert main(["search", str(out), "sourdough starter", "--json"]) == 0
    assert "SAMPLE00003" in capsys.readouterr().out
    assert main(["ask", str(out), "how much salt for the water?"]) == 0


def test_rewrite_fixes_typos_and_stems_but_leaves_good_words():
    lib = _lib()
    q, notes = lib.rewrite("puncure kit")
    assert "puncture" in q and notes
    q, _ = lib.rewrite("floating test")
    assert "float" in q.split()
    same, none = lib.rewrite("salt water")
    assert same == "salt water" and not none


def test_typo_still_finds_the_video():
    assert _lib().search("puncure", k=1)[0].video_id == "SAMPLE00002"


def test_topics_describe_each_video():
    tops = _lib().topics(n=6)
    assert "pasta" in tops["SAMPLE00001"]
    assert "tyre" in tops["SAMPLE00002"]
    assert not {"four", "once"} & set(tops["SAMPLE00003"])


def test_not_found_suggests_what_is_in_the_library():
    ans = _lib().ask("who won the world cup?")
    assert "pasta" in ans.text and not ans.grounded


# --- optional semantic search -------------------------------------------------------------

import json  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402

from ytrag import OpenAICompatibleEmbedder  # noqa: E402

# A toy "meaning" space: words in the same group get the same dimension.
_GROUPS = [
    {"ready", "float", "floats", "active", "doubled", "frothy"},
    {"salt", "salty", "sea"},
    {"tyre", "tire", "tube", "puncture"},
]


def _vec(text: str) -> list[float]:
    words = text.lower().split()
    hits = [float(sum(w in g for w in words)) for g in _GROUPS]
    # Last dimension: all other words, so denser passages point more firmly at a group.
    return [*hits, float(len(words) - sum(hits)) + 0.001]


class FakeEmbedder:
    name = "fake-meaning"

    def __call__(self, texts):
        return [_vec(t) for t in texts]


def _semantic_lib() -> Library:
    lib = Library(window=30, step=20, embedder=FakeEmbedder())
    for f in sorted(CAPS.iterdir()):
        lib.add_file(f)
    return lib


def test_embedder_finds_a_moment_the_keywords_miss():
    # "frothy" is never said in any caption, so keyword search has nothing to go on...
    assert not _lib().search("frothy", k=1)
    # ...but in meaning-space it sits next to "floats"/"active" in the sourdough video.
    hits = _semantic_lib().search("frothy", k=1)
    assert hits[0].video_id == "SAMPLE00003"
    assert "float" in hits[0].text


def test_embedder_roundtrip_and_mismatch(tmp_path):
    lib = _semantic_lib()
    path = tmp_path / "lib.json"
    lib.save(path)
    again = Library.load(path, window=30, step=20, embedder=FakeEmbedder())
    assert again.search("frothy", k=1)[0].video_id == "SAMPLE00003"

    class Other(FakeEmbedder):
        name = "other"

    with pytest.raises(ValueError):
        Library.load(path, embedder=Other())


class _Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body["model"], len(body["input"])))
        # Return rows out of order to check that "index" is honoured.
        rows = [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(body["input"]))]
        payload = json.dumps({"data": rows[::-1]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_http_embedder_batches_and_orders():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        emb = OpenAICompatibleEmbedder(
            "m", base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="", batch_size=2
        )
        vecs = emb(["a", "b", "c"])
    finally:
        server.shutdown()
    assert vecs == [[0.0, 1.0], [1.0, 1.0], [0.0, 1.0]]
    assert [x[2] for x in _Handler.seen] == [2, 1]
    assert _Handler.seen[0][0] == "/v1/embeddings"
