# Changelog

## 0.2.0
- Forgiving queries: typos and word stems for words that never occur in the library.
- `ytrag videos` shows what each video is about; failed searches suggest topics to try.

## 0.1.0
- Parse WebVTT (including YouTube's rolling auto-captions), SRT and yt-dlp `json3`.
- Time-windowed passages indexed with compact-rag (BM25, optional hybrid).
- `ytrag add | search | ask | videos`; timestamped `youtu.be` links to the moment spoken.
- Refuses to answer when nothing relevant is found; offline, Anthropic and OpenAI-compatible answerers.
