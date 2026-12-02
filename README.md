# Pinch

Turn chat screenshots into comic panels: who said what, how they felt, drawn as a comic with the
real words lettered into speech bubbles.

<p align="center"><img src="eval/library_comic.png" alt="A six-panel comic made by Pinch from a chat about failing a physics exam" width="540"></p>

**Tech stack:** Python · OpenCV · Tesseract OCR · RoBERTa (tone) · Groq LLM · Hugging Face diffusion · CLIP · PersistKV (C++)

```
screenshot -> bubbles (OpenCV) -> text (Tesseract) -> tone per message (RoBERTa ERC)
           -> cast + scenes (LLM on Groq, JSON) -> panels (Hugging Face diffusion / panel library)
           -> best-of-N pick (CLIP judge) -> page with emotion-shaped bubbles
```

Images are cached by hash and by meaning in **PersistKV**, my own C++ key-value store, so a
repeat scene never touches the GPU and the cache survives restarts.

## How it works

1. **Reading the screenshot** (`bubbles.py`, `ocr.py`). OCR alone gives one blob of text with no
   speakers. OpenCV first finds each bubble (background-colour mask, shape and fill checks) and
   assigns the speaker from which edge the bubble lines up with, not from its colour, so it works on
   WhatsApp green, dark mode, gradient bubbles and doodle wallpapers. Each bubble is upscaled,
   binarised and read by Tesseract (`--psm 6`, words under 60 confidence dropped); timestamps and
   quoted replies are stripped. Typed or exported chats skip this step.
2. **Tone** (`classifier.py`, `erc.py`, `self_report.py`, `emoji.py`). Each message gets one of 7
   emotions (Ekman's six + neutral) from RoBERTa-base fine-tuned EmoBERTa-style on 88,571 lines
   (MELD, DailyDialog, GoEmotions, dair-ai/emotion). It reads each message with the turns before
   and after it, because "ok" after bad news isn't "ok" after good news. Explicit statements
   ("I am sooo happy") and emoji irony ("I failed 😂") are handled by rules on top.
3. **Script** (`scenes.py`, `llm.py`). One LLM call (Groq by default; any OpenAI-compatible API)
   returns strict JSON: a fixed look per character, the location and one action per panel. Image
   prompts are assembled in code, so a character's description repeats word for word in every panel
   and the expression comes from the tone model. Bad JSON gets one retry, then templates take over.
4. **Panels** (`imagegen.py`, `library.py`, `render.py`, `judge.py`). Models load from the Hugging
   Face Hub via `diffusers`: SD-Turbo (default, ~1 s/panel on a 4 GB RTX 2050), SDXL-Turbo,
   Animagine XL 4.0 in 4-bit, or FLUX.1-schnell through the HF Inference API. Animagine panels take
   ~30-40 s, so a library of 504 pre-drawn panels (12 characters x 7 emotions x 3 framings x 2
   settings) serves a warm comic in ~4 s. Best-of-N draws several seeds and a CLIP-based judge
   keeps the clearest expression. The image model never draws text.
5. **Cache** (`cache.py`). Index in PersistKV, image bytes as files.
   `img:<exact_key>:<prompt_hash>` -> prompt, file, timing, MiniLM embedding. The exact key hashes
   everything that must match (model, seed, style, character look, expression), so a sad panel
   never reuses a happy one. Exact hit = one B+Tree get; semantic hit = one prefix scan, then cosine
   similarity >= 0.88 on the scene text.
6. **Memory** (`memory.py`). Each person's look is kept in PersistKV, so they look the same in
   every later comic.
7. **Page** (`layout.py`, `server.py`). Panels on a grid, real fonts in bubbles whose outline
   follows the emotion (spikes for anger, starburst for surprise, wobble for fear, sag for sadness).
   FastAPI serves the upload UI, which shows per-message emotions, judge scores and cache hits.

## Results

All numbers come from `reports/*.json`.

| What | Result |
|---|---|
| Tone vs the Sapling Tone API (618 MELD test lines) | macro-F1 0.377 vs 0.291 |
| ERC model | MELD weighted-F1 0.653 |
| Correct expression, Animagine XL vs SD-Turbo (56 prompts) | 98% vs 59%, McNemar 22-0 |
| Best-of-N with the judge (simulated) | 55% -> 74% (N=4) |
| Warm comic from the panel library | ~4 s (was ~3 min) |
| Ideas that didn't help, kept with their numbers | manga LoRA, face ControlNet, LLM-written rare-class data |

**How images were labelled.** The image A/B tests were scored blind (images shuffled, model and
requested emotion hidden), but the labeller was an AI model (Claude), not a human panel; each
`eval/*/labels.json` records this. The judge was trained on those labels, and the library review
that rejected and redrew 86 panels was also done by Claude from contact sheets
(`reports/library_review.json`). Treat the image numbers as AI-labelled, single-labeller results.

**Not built.** One screenshot per comic; stitching several screenshots of a long chat is designed
but not implemented. Typed exports cover long chats (the most recent 12 messages).

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install transformers datasets scikit-learn accelerate diffusers
```

- Install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). If it isn't on PATH or in
  `D:\Tesseract-OCR`, set `PINCH_TESSERACT_CMD`.
- Install [PersistKV](https://github.com/AltamashZahid/persist_KV) for a cache and memory that
  survive restarts. Without it, an in-memory store with the same interface is used.
- Copy `.env.example` to `.env` and add a Groq key (optional; without one, scenes come from
  templates). `PINCH_IMAGE_BACKEND` picks the image source: `local` (SD-Turbo), `sdxl`, `anime`,
  `library`, `huggingface`, `pollinations` or `placeholder`.

## Usage

```
.venv\Scripts\python training\train_emotion_erc.py              # train the tone model
.venv\Scripts\python training\build_library.py                  # pre-draw the panel library
.venv\Scripts\python -m pinch path\to\screenshot.png            # script as JSON
.venv\Scripts\python -m pinch path\to\screenshot.png --images   # comic in outputs/
.venv\Scripts\python -m uvicorn pinch.server:app --port 8000     # web app at localhost:8000
.venv\Scripts\python -m pytest                                   # 135 tests
```

Real screenshots for regression tests go in `samples/` with a `samples/expected.json`
(git-ignored, since they contain real conversations).
