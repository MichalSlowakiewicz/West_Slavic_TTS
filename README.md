# West-Slavic TTS & Speech-to-Speech Pipeline (`wstts`)

> [!WARNING]
> ## 🚧 PENDING / PRELIMINARY RESULTS — v1 Pilot (Work in Progress)
>
> **The numbers and audio samples currently published in this repository represent the first preliminary fine-tuning run (`hsb` v1 pilot: 3,750 steps, `lr=1e-5`, ~1.25 h of speech) and are actively being improved.**
>
> While v1 already demonstrates a dramatic leap over the zero-shot multilingual base model (`F5TTS_v1_Base`: **CER 58.0% → 7.2%**, **DER 92.8% → 17.3%**, **UTMOS 3.80** vs. human **3.82**), automated hold-out diagnostics revealed **three concrete engineering shortcomings** that we are addressing in **v2**:
>
> 1. **EMA Weight Lag (`beta = 0.9999`):** After only 3,750 optimizer updates, `0.9999^3750 ≈ 68.7%` of `ema_model` still reflects the untrained English/Chinese base weights. Evaluating EMA on a 6-sentence stress test yielded 104.5% WER / 64.7% CER vs. 28.3% WER / 12.0% CER on raw weights (`--no-ema`). All v1 results below therefore use raw model weights (`--no-ema`); v2 will increase training steps and/or use a faster EMA decay schedule.
> 2. **Mandarin Pinyin Tone Embedding Collision (`ě, ó, ń`):** `F5TTS_v1_Base` already contains all 10 lowercase Upper Sorbian diacritics in its 2,545-token vocabulary — including `ě` (tone 3), `ó` (tone 2), and `ń` (tone 2) trained as Mandarin Pinyin characters. Because v1 only initialized *unseen* uppercase tokens (`Ć, Ě, Ń, Ř, Ź`), pretrained Pinyin embeddings for `ě, ó, ń` resisted adaptation at `lr=1e-5`, showing **28.6%–66.7% error**, whereas purely Slavic characters (`ź, ž, č, ć, ř`) dropped to **2.6%–13.0%**.
>    - **Planned v2 fix:** Force-reinitialize *all* target language diacritics from their phonetic Latin base embeddings (`e, o, n, ...`) and increase LR (`3e-5`–`5e-5`).
>    - **Crucial takeaway for Stage 2 (Silesian `szl`):** `ō` (Silesian ślabikŏrz) is also a Mandarin Pinyin tone-1 token in `F5TTS_v1_Base` and must be force-reinitialized from `o` before training.
> 3. **Speaker Imbalance (`cyril` vs. `korla`):** The training split contains 714 clips for `korla` vs. only 119 for `cyril` (6:1 ratio), causing slightly higher error rates for `cyril` (CER 10.1% vs. 7.5%, DER 22.8% vs. 16.5%). v2 will test speaker-balanced sampling.

---

A modular, language-agnostic low-resource **West-Slavic Text-to-Speech (TTS)** and **Speech-to-Speech** pipeline built around **Flow-Matching (`SWivid/F5-TTS` / `F5TTS_v1_Base`, Vocos 24 kHz)**, phonetic vocabulary extension, and automated round-trip ASR + acoustic evaluation.

- **Interactive Audio Showcase (Ground Truth vs. Baseline vs. Fine-tuned v1):** [docs/index.html](docs/index.html) *(GitHub Pages: `https://michalslowakiewicz.github.io/West_Slavic_TTS/`)*
- **Stage 1 (Active Pilot):** Upper Sorbian (`hsb`) on [`Korla/nahrawanja-tts`](https://huggingface.co/datasets/Korla/nahrawanja-tts) (963 curated 24 kHz clips: 833 train / 50 val / 80 strict hold-out test).
- **Stage 2 (Flagship Roadmap):** Silesian (`szl`, ślabikŏrz orthography: `ã, ŏ, ō, ô, õ`) + zero-shot voice-cloning Speech-to-Speech (`faster-whisper` PL → `NASK-PIB/translategemma-4b-it-pol-szl-qlora` → F5-TTS).

---

## Preliminary Benchmark Results (Stage 1: Upper Sorbian `hsb`)

Evaluated on **80 strict hold-out `test` utterances** (`69 korla`, `11 cyril`, `7.04 min` total, `444` target diacritic occurrences — zero overlap with training or reference prompts). Round-trip intelligibility is measured with [`zalozbadev/whisper-large-v3-turbo-hsb-aug-v2`](https://huggingface.co/zalozbadev/whisper-large-v3-turbo-hsb-aug-v2).

### 1. Overall Hold-Out Comparison

| Metric | Baseline `F5TTS_v1_Base` (0 steps) | Fine-tuned HSB v1 (`--no-ema`, 3.75k steps) | Fine-tuned HSB v2 *(Planned)* | Human GT Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| **Corpus WER** (Whisper HSB) ↓ | 110.10% | **24.38%** *(-85.7 pp / 4.5×)* | *Pending* | 0.37% |
| **Corpus CER** (Whisper HSB) ↓ | 57.97% | **7.16%** *(-50.8 pp / 8.1×)* | *Pending* | 0.12% |
| **Diacritic Error Rate (DER, 10 chars, n=444)** ↓ | 92.79% *(32/444)* | **17.34%** *(367/444 — 5.4× fewer errors)* | *Pending* | 0.00% *(444/444)* |
| **UTMOS Naturalness (1–5)** ↑ | 3.7655 | **3.8044** | *Pending* | 3.8197 |
| **Speaker Similarity (WavLM cosine)** ↑ | 0.9466 | **0.9675** | *Pending* | 1.0000 |
| **Median RTF (NVIDIA L4, NFE=32)** ↓ | 0.2746 | **0.2768** *(~3.6× real-time)* | *Pending* | — |

> [!NOTE]
> **Why acoustic quality metrics alone are insufficient for low-resource TTS:**
> The 0-step baseline achieves `UTMOS = 3.77` and `SpkSim = 0.947` while speaking unintelligible gibberish (`WER = 110.1%`, `DER = 92.8%`). Round-trip ASR with a dedicated target-language recognizer (`WER / CER / DER`) is essential to separate acoustic pleasantness from actual linguistic fidelity.

### 2. Per-Speaker Hold-Out Breakdown (Mean Utterance Metrics)

| Speaker | Train Clips | Test Clips | Baseline WER / CER / DER | Fine-tuned v1 WER / CER / DER | Fine-tuned v1 UTMOS / SpkSim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `korla` | 714 | 69 | 112.2% / 59.2% / 93.3% | **26.3% / 7.5% / 16.5%** | 3.81 / 0.970 |
| `cyril` | 119 | 11 | 102.3% / 58.3% / 89.5% | **26.6% / 10.1% / 22.8%** | 3.76 / 0.955 |

### 3. Per-Diacritic Error Rate Breakdown (Hold-Out Test, n=444)

| Diacritic | Occurrences (n) | Baseline (0 steps) | Fine-tuned v1 (`--no-ema`) | Human GT | Diagnostic Note |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `ź` *(dź)* | 38 | 79.0% | **2.6%** | 0.0% | Clean Slavic adaptation |
| `ž` | 45 | 91.1% | **8.9%** | 0.0% | Clean Slavic adaptation |
| `č` | 32 | 100.0% | **9.4%** | 0.0% | Clean Slavic adaptation |
| `ć` | 58 | 94.8% | **10.3%** | 0.0% | Clean Slavic adaptation |
| `ř` | 23 | 100.0% | **13.0%** | 0.0% | Clean Slavic adaptation |
| `ł` | 38 | 92.1% | **15.8%** | 0.0% | Clean Slavic adaptation |
| `š` | 76 | 98.7% | **15.8%** | 0.0% | Clean Slavic adaptation |
| **`ě`** | 91 | 89.0% | **28.6%** | 0.0% | ⚠️ Mandarin Pinyin tone-3 collision |
| **`ó`** | 37 | 91.9% | **32.4%** | 0.0% | ⚠️ Mandarin Pinyin tone-2 collision |
| **`ń`** | 6 | 100.0% | **66.7%** | 0.0% | ⚠️ Mandarin Pinyin tone-2 collision + rare (74 in train) |

---

## Architecture & Engineering Design

The codebase strictly separates **language-specific text plugins** from the **shared acoustic / training / evaluation engine**, so onboarding Silesian (`szl`) requires only a new text normalizer and YAML config:

```text
├── configs/
│   ├── hsb_pilot.yaml          # Stage 1 Upper Sorbian L4 BF16 training & eval config
│   ├── hsb_sanity.yaml         # 5-step smoke-test config (T4)
│   └── szl_flagship.yaml       # Stage 2 Silesian (ślabikŏrz) config template
├── src/wstts/
│   ├── config.py               # Pydantic v2 typed configuration schema
│   ├── text/                   # Pluggable normalizers (hsb.py, szl.py) & sentence picker
│   ├── data/                   # 24 kHz mono PCM_16 audio prep, LUFS norm, leak-free splits
│   ├── model/                  # Phonetic vocab extension & F5-TTS trainer wrapper
│   ├── eval/                   # Round-trip Whisper ASR, UTMOS/WavLM, HTML A/B & Pages export
│   ├── infer.py                # Checkpoint/HF Hub inference engine (with --no-ema support)
│   ├── cli.py                  # `wstts synth` / `wstts speakers` CLI
│   └── app/gradio_demo.py      # Interactive Gradio demo logic
├── scripts/                    # Headless Colab L4/T4 runners (sanity, train, eval, demo)
├── assets/refs/                # Train-only reference voice prompts (korla.wav, cyril.wav)
├── app/gradio_app.py           # Gradio entrypoint
├── docs/                       # Static GitHub Pages 3-way A/B showcase + 24 WAV samples
└── tests/                      # Unit tests (CPU-only, fast, zero GPU required)
```

---

## Quickstart

### 1. Local Lightweight Setup (CPU + Dev Tools)

Heavy GPU dependencies (`torch`, `f5-tts`, `transformers`, `gradio`) are isolated under `[project.optional-dependencies.train]` so local development stays fast and lightweight:

```bash
uv sync --python 3.11 --extra dev
uv run pytest -v
uv run ruff check src tests scripts app
uv run mypy src tests scripts app
```

### 2. Inference CLI & Gradio Demo (Requires `--extra train` / GPU Environment)

```bash
# List bundled train-only reference speakers
uv run wstts speakers

# Synthesize Upper Sorbian speech from local checkpoint or HF Hub repo
uv run wstts synth \
  --text "Dźěći w šuli čitaja serbske knihi." \
  --speaker korla \
  --checkpoint MichalSlowakiewicz/hsb-f5-pilot \
  --no-ema \
  --out sample.wav

# Launch Gradio showcase app
uv run python app/gradio_app.py --checkpoint MichalSlowakiewicz/hsb-f5-pilot
```

### 3. Remote Google Colab L4 Workflow

```bash
# 1) Full L4 fine-tuning
colab run --gpu L4 --timeout 0 scripts/remote_train.py \
  --config configs/hsb_pilot.yaml \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-pilot

# 2) Strict hold-out evaluation (80 test sentences: round-trip ASR + UTMOS + WavLM SpkSim)
colab run --gpu L4 --timeout 0 scripts/remote_eval.py \
  --config configs/hsb_pilot.yaml \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-pilot \
  --ckpt-filename model_last.pt \
  --no-ema \
  --eval-tag finetuned_last_noema
```

---

## Roadmap

- [x] **Stage 1 (v1 Pilot):** Leak-free 24 kHz `hsb` dataset prep, phonetic vocab extension, F5-TTS L4 BF16 fine-tuning, automated 3-way hold-out evaluation (`Baseline` vs. `Fine-tuned v1` vs. `Human GT Ceiling`), CLI, Gradio app, and static GitHub Pages showcase.
- [ ] **Stage 1 (v2 Polish):** Force-reinitialize all target diacritics (`ě, ó, ń` Pinyin collision fix), higher LR (`3e-5`–`5e-5`), faster EMA schedule, and speaker-balanced sampling (`cyril`/`korla`).
- [ ] **Stage 2 (Flagship Silesian):** Record/curate Silesian (`szl`) speaker dataset using `wstts.text.sentence_picker`, force-reinitialize `ō` + ślabikŏrz diacritics (`ã, ŏ, ō, ô, õ`), fine-tune F5-TTS, and wire end-to-end Speech-to-Speech (`faster-whisper` PL → `translategemma-4b-it-pol-szl-qlora` → F5-TTS).

## License

MIT — see [pyproject.toml](pyproject.toml).
