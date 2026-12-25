# Tech-watch notes

Dated upgrade candidates for the free-mac-voice stack. Vendor numbers are
labelled as such; nothing becomes a default on vendor numbers alone.

## 2026-12-25 — xa11y v0.17.1 (implemented)

- Release: https://github.com/xa11y/xa11y/releases/tag/v0.17.1
- Vendor-reported on macOS, large Electron tree: capturing 32 nodes
  ~124 ms -> 36 ms; `[name] button` first match 735 ms -> 394 ms.
- Bug fix: window `restore` issued right after `enter_fullscreen` no longer
  fails mid-transition.
- API: performance/bugfix only. `App.by_name` / `locator` / `elements` /
  `press` / `bounds` are unchanged, so no call-site changes were needed.
- Implemented: `requirements.txt` now pins `xa11y>=0.17.1`; `_load_xa11y()`
  logs the installed version and warns (but still works) if it is older.
- Activate on the Mac: `pip install -U 'xa11y>=0.17.1'` in the voice venv,
  then restart the voice process and try "click the Reply button" in a big
  Electron app (Slack/Discord/VS Code) to feel the query speedup.

## 2026-12-25 — Obuntu Actor Pro 4B GGUF (implemented, optional, NOT default)

- Model: https://huggingface.co/obuntu-os/obuntu-actor-pro-4b-GGUF
  (2.10 GB `IQ4_XS` + 454 MB `mmproj-q8_0` = 2.55 GB total; base
  `mPLUG/GUI-Owl-1.5-4B-Instruct`, Apache-2.0; runs in llama.cpp / Ollama /
  LM Studio).
- Vendor-asserted strict official scoring, 8,896 unseen screens, measured
  on an RTX 2000 Ada laptop GPU (NOT a Mac): ScreenSpot-v2 92.06%
  single-pass; ScreenSpot-Pro 40.48% single-pass / 63.19% 3-stage
  crop-zoom cascade; OSWorld-G 57.98% / 61.17%.
- Caveats: no Mac latency published, cascade latency unstated. That is why
  qwen3-vl:8b remains the default grounding provider.
- Implemented in `vision_locate()`: optional provider behind env flags.
  Screenshot -> Ollama `/api/chat` grounding prompt -> coordinate parse
  ("512 340", "512 340 40", or JSON 0-1000 / 0-1) -> same 480px crop
  refinement pass -> same `(x, y)` pixel result. Any failure (model missing,
  timeout, unparseable, NONE) falls back to the qwen3-vl path automatically;
  an Obuntu failure does not poison the Ollama health cache.

### Enable it (Mac)

```bash
ollama pull hf.co/obuntu-os/obuntu-actor-pro-4b-GGUF   # if Ollama accepts the HF GGUF path
# If you imported it under a local tag instead, use that tag below.
export VOICE_VISION_PROVIDER=obuntu
export VOICE_OBUNTU_MODEL=hf.co/obuntu-os/obuntu-actor-pro-4b-GGUF  # or your local tag
export VOICE_OBUNTU_TIMEOUT=30   # seconds, optional
```

Obuntu publishes no Ollama tag, so `VOICE_OBUNTU_MODEL` is configurable;
the default is the HF GGUF path above. If the pull fails, download the two
GGUF files and import them with a Modelfile / run `llama-server` per the HF
quick start, then point `VOICE_OBUNTU_MODEL` at the resulting tag.

### Test Mac latency before considering it as default

1. With provider off, time 10 "click the <icon-only thing>" commands that
   miss the accessibility tree and OCR (so vision grounding runs); note
   median seconds and hit/miss.
2. `export VOICE_VISION_PROVIDER=obuntu`, restart, repeat the same 10.
3. Compare median latency + correct-click rate vs qwen3-vl:8b. Only flip
   the default in code if Obuntu wins on the actual Mac, not on paper.
