# yt-transcript-rag

Ask questions across the YouTube videos **you choose to index**, and get back the exact
moments, as timestamped links. Small, pure Python, built on
[compact-rag](https://github.com/yurtseveronder-design/compact-rag).

```text
$ ytrag ask lib.json "how much salt for the pasta water?"
... the water should taste like the sea about ten grams of salt for each litre ... [1]

Sources:
  [1] How to Cook Perfect Pasta at 0:10  https://youtu.be/<id>?t=10
```

## What it is, and what it is not

- It searches the **captions** of videos you add. Not all of YouTube, and not what is shown on screen.
- It does **not download anything from YouTube itself**. You supply caption files (see below).
  That keeps it simple, testable, and leaves the question of YouTube's terms with you.
- Auto-captions contain mistakes (names, jargon). Search is only as good as the captions.
- The default offline answerer is *extractive*: it quotes the best-matching stretch of speech. It
  can pick a so-so stretch on unpunctuated captions. For real answers use `--llm anthropic` or
  `--llm openai` (needs your own API key); the links to the source moments stay the same.
- Ranking is keyword-based (BM25), made a little forgiving: a word nobody says in your videos
  is matched to close spellings and word stems ("puncure" finds "puncture", "floating" finds
  "float"), and `ytrag videos` shows what each video is about. If nothing matches, you get the
  topics in the library as hints. Synonyms need the optional meaning-based search below. A question phrased very differently from the speaker's words
  can still miss; e.g. asking "ready" when the video says "floats in water".

## Install and try it

```bash
pip install git+https://github.com/yurtseveronder-design/yt-transcript-rag.git
ytrag add examples/captions -o lib.json --window 30 --step 20
ytrag videos lib.json
ytrag search lib.json "fix a puncture"
ytrag ask lib.json "how much salt for the pasta water?"
```

The bundled examples are short, invented transcripts with fake video ids, so their links are
shown only when the id is a real 11-character one.

## Getting captions

Use any tool you are allowed to use for the videos concerned, for example yt-dlp:

```bash
yt-dlp --skip-download --write-auto-subs --sub-langs en -o "%(title)s [%(id)s].%(ext)s" <video-url>
ytrag add . -o lib.json          # picks up Title [ID].en.vtt files
```

Files named `Title [ID].ext` give the id and title automatically; otherwise pass `--id` and `--title`.
Formats: `.vtt`, `.srt`, `.json3`. Respect the terms of the platform and the creators' rights.

## Python

```python
from ytrag import Library
lib = Library()
lib.add_file("Title [dQw4w9WgXcQ].en.vtt")
for m in lib.search("how do I ...", k=3):
    print(m.title, m.timestamp, m.url)
answer = lib.ask("how do I ...")
```

## Optional: meaning-based search

By default search is keyword-based, so "is my starter ready?" can miss a video that says "drop it
in water and see if it floats". Add an embedding model and search fuses keywords with meaning:

```bash
export OPENAI_API_KEY=...
ytrag add captions/ -o lib.json --embed-model text-embedding-3-small
ytrag ask lib.json "is my starter ready?" --embed-model text-embedding-3-small
```

Any OpenAI-compatible server works, including local ones, e.g. Ollama:
`--embed-model nomic-embed-text --embed-base-url http://localhost:11434/v1`.

- Use the **same model** for `add`, `search` and `ask`; a different one is refused. Libraries
  built without embeddings can't be searched this way, so re-run `add` with the flag.
- Captions are sent to the embedding provider you choose. Use a local model if that matters.
- Embeddings are stored in the library file, so it gets larger.
- Tested here with a stub server and a toy embedder, not yet against a real embedding model, so
  how much it helps on your videos is something to check, not a promise.

## Options

`--window/--step` set passage length and overlap in seconds (default 90/60). `--llm`,
`--model`, `--base-url`, `--min-score` and `--json` are available on `ask`.

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check . && ruff format --check .
```

MIT licensed.
