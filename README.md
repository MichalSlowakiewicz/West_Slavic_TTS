# West-Slavic TTS (`wstts`)

> **PRELIMINARY RESULTS (v1 Pilot — Work in Progress)**
>
> The metrics and audio samples currently published here come from the initial Upper Sorbian (`hsb`) v1 fine-tuning pilot (3,750 steps, `lr=1e-5`, ~1.25 h of speech) and are being iterated on in v2.
>
> Automated hold-out diagnostics identified three specific issues being addressed in the upcoming v2 run:
>
> 1. **EMA weight lag (`beta = 0.9999`):** After 3,750 updates, `0.9999^3750` (~68.7%) of `ema_model` still reflects the English/Chinese base checkpoint. On a 6-sentence stress test, EMA weights produced 104.5% WER / 64.7% CER vs. 28.3% WER / 12.0% CER on raw weights (`--no-ema`). All v1 results below use raw weights; v2 scales training to ~12k–14k steps and exports lightweight `ema` and `raw` `.safetensors` checkpoints for validation selection.
> 2. **Pinyin tone embedding collision (`ě, ó, ń`):** `F5TTS_v1_Base` already contains all 10 lowercase Upper Sorbian diacritics in its 2,545-token vocabulary, including `ě`, `ó`, and `ń` pretrained as Mandarin Pinyin tone characters. Because v1 only initialized unseen uppercase characters (`Ć, Ě, Ń, Ř, Ź`), those three embeddings adapted slowly at `lr=1e-5` (28.6%–66.7% error, compared to 2.6%–15.8% for the remaining Slavic diacritics). v2 force-reinitializes all target diacritic embeddings from their Latin base characters (`e, o, n, ...`) and raises `lr` to `4e-5`.
> 3. **Dataset size and speaker imbalance (`cyril` vs. `korla`):** The v1 training split contains 714 clips for `korla` and 119 for `cyril` (6:1 ratio), resulting in higher error rates for `cyril` (CER 10.1% vs. 7.5%, DER 22.8% vs. 16.5%). v2 recovers additional aligned utterances from the raw studio sessions (~3.5–4.0 h total train, improving the speaker ratio to ~2.5:1) with strict deduplication against the frozen `val` and `test` splits.

---

A modular low-resource **West-Slavic Text-to-Speech (TTS)** training, inference, and evaluation pipeline built on **Flow-Matching (`SWivid/F5-TTS` / `F5TTS_v1_Base`, Vocos 24 kHz)**, phonetic vocabulary initialization, and round-trip ASR + acoustic evaluation.

- **Audio Showcase (Ground Truth vs. Baseline vs. Fine-tuned v1):** [docs/index.html](docs/index.html) (`https://michalslowakiewicz.github.io/West_Slavic_TTS/`)
- **Current Target Language:** Upper Sorbian (`hsb`) using [`Korla/nahrawanja-tts`](https://huggingface.co/datasets/Korla/nahrawanja-tts) (v1 split: 833 train / 50 val / 80 strict hold-out test at 24 kHz mono `PCM_16`).

---

## Preliminary Benchmark Results (Upper Sorbian `hsb`)

Evaluated on 80 strict hold-out `test` utterances (`69 korla`, `11 cyril`, `7.04 min` total, `444` target diacritic occurrences, zero overlap with training data or reference prompts). Round-trip intelligibility is measured with [`zalozbadev/whisper-large-v3-turbo-hsb-aug-v2`](https://huggingface.co/zalozbadev/whisper-large-v3-turbo-hsb-aug-v2).

### 1. Overall Hold-Out Comparison

| Metric | Baseline `F5TTS_v1_Base` (0 steps) | Fine-tuned HSB v1 (`--no-ema`, 3.75k steps) | Fine-tuned HSB v2 (Pending) | Human GT Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| Corpus WER (Whisper HSB) ↓ | 110.10% | **24.38%** | Pending | 0.37% |
| Corpus CER (Whisper HSB) ↓ | 57.97% | **7.16%** | Pending | 0.12% |
| Diacritic Error Rate (10 chars, n=444) ↓ | 92.79% (32/444) | **17.34%** (367/444) | Pending | 0.00% (444/444) |
| UTMOS Naturalness (1–5) ↑ | 3.7655 | **3.8044** | Pending | 3.8197 |
| Speaker Similarity (WavLM cosine) ↑ | 0.9466 | **0.9675** | Pending | 1.0000 |
| Median RTF (NVIDIA L4, NFE=32) ↓ | 0.2746 | **0.2768** | Pending | — |

Acoustic scores alone are not sufficient for low-resource TTS evaluation: the 0-step baseline achieves `UTMOS = 3.77` and `SpkSim = 0.947` while producing unintelligible speech (`WER = 110.1%`, `DER = 92.8%`). Round-trip ASR with a target-language model is required to verify pronunciation accuracy.

### 2. Per-Speaker Hold-Out Breakdown (Mean Utterance Metrics)

| Speaker | Train Clips | Test Clips | Baseline WER / CER / DER | Fine-tuned v1 WER / CER / DER | Fine-tuned v1 UTMOS / SpkSim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `korla` | 714 | 69 | 112.2% / 59.2% / 93.3% | **26.3% / 7.5% / 16.5%** | 3.81 / 0.970 |
| `cyril` | 119 | 11 | 102.3% / 58.3% / 89.5% | **26.6% / 10.1% / 22.8%** | 3.76 / 0.955 |

### 3. Per-Diacritic Error Rate Breakdown (Hold-Out Test, n=444)

| Diacritic | Occurrences (n) | Baseline (0 steps) | Fine-tuned v1 (`--no-ema`) | Human GT | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `ź` (`dź`) | 38 | 79.0% | **2.6%** | 0.0% | — |
| `ž` | 45 | 91.1% | **8.9%** | 0.0% | — |
| `č` | 32 | 100.0% | **9.4%** | 0.0% | — |
| `ć` | 58 | 94.8% | **10.3%** | 0.0% | — |
| `ř` | 23 | 100.0% | **13.0%** | 0.0% | — |
| `ł` | 38 | 92.1% | **15.8%** | 0.0% | — |
| `š` | 76 | 98.7% | **15.8%** | 0.0% | — |
| `ě` | 91 | 89.0% | 28.6% | 0.0% | Pinyin tone-3 embedding collision |
| `ó` | 37 | 91.9% | 32.4% | 0.0% | Pinyin tone-2 embedding collision |
| `ń` | 6 | 100.0% | 66.7% | 0.0% | Pinyin tone-2 collision + low train count (74) |

---

## Repository Layout

The codebase separates language-specific text normalization from the shared audio preprocessing, training, and evaluation modules:

```text
├── configs/
│   ├── hsb_pilot.yaml          # v1 Upper Sorbian L4 BF16 baseline config
│   ├── hsb_v2_full.yaml        # v2 config (force_reinit_tokens, scaled LR/batch, safetensors)
│   └── hsb_sanity.yaml         # T4 smoke-test config
├── src/wstts/
│   ├── config.py               # Pydantic v2 experiment schema
│   ├── text/                   # Pluggable text normalizers and sentence selection
│   ├── data/                   # 24 kHz audio prep, LUFS norm, leak-free splits, root alignment
│   ├── model/                  # Phonetic vocab extension/reinit & F5-TTS trainer wrapper
│   ├── eval/                   # Round-trip Whisper ASR, UTMOS/WavLM, HTML A/B & Pages export
│   ├── infer.py                # Local / HF Hub inference engine
│   └── cli.py                  # `wstts synth` / `wstts speakers` CLI
├── scripts/                    # Headless Colab L4/T4 runners (align, sanity, train, eval, demo)
├── assets/refs/                # Train-only reference voice prompts (korla.wav, cyril.wav)
├── app/gradio_app.py           # Gradio demo entrypoint
├── docs/                       # Static GitHub Pages 3-way A/B showcase + 24 WAV samples
└── tests/                      # Fast CPU-only unit tests
```

---

## Quickstart

### 1. Local Development Setup (CPU Only)

Heavy GPU dependencies (`torch`, `f5-tts`, `transformers`, `gradio`) live under `[project.optional-dependencies.train]` to keep local development lightweight:

```bash
uv sync --python 3.11 --extra dev
uv run pytest -v
uv run ruff check src tests scripts app
uv run mypy src tests scripts app
```

### 2. Inference CLI & Gradio Demo (Requires `--extra train` / GPU)

```bash
# List bundled train-only reference speakers
uv run wstts speakers

# Synthesize Upper Sorbian speech from a local checkpoint or HF Hub repo
uv run wstts synth \
  --text "Dźěći w šuli čitaja serbske knihi." \
  --speaker korla \
  --checkpoint MichalSlowakiewicz/hsb-f5-pilot \
  --no-ema \
  --out sample.wav

# Launch Gradio demo
uv run python app/gradio_app.py --checkpoint MichalSlowakiewicz/hsb-f5-pilot
```

### 3. Remote Colab L4 Pipeline (v2)

```bash
# 1) Build leak-free v2 dataset from raw recordings + frozen v1 val/test splits
colab run --gpu L4 --timeout 0 scripts/remote_align_root.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --base-prepared-hf-repo MichalSlowakiewicz/hsb-f5-prepared \
  --output-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2

# 2) Fine-tune F5-TTS on NVIDIA L4
colab run --gpu L4 --timeout 0 scripts/remote_train.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2 \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-v2

# 3) Evaluate candidate checkpoints on frozen validation split (before final test run)
colab run --gpu L4 --timeout 0 scripts/remote_eval.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2 \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-v2 \
  --ckpt-filename model_last_ema.safetensors \
  --split val \
  --run-tag v2_val_last_ema
```
