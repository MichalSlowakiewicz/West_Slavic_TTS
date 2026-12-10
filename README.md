# West-Slavic TTS (`wstts`)

A modular low-resource **West-Slavic Text-to-Speech (TTS)** training, inference, and evaluation pipeline built on **Flow-Matching (`SWivid/F5-TTS` / `F5TTS_v1_Base`, Vocos 24 kHz)**, phonetically guided vocabulary reinitialization, and automated round-trip ASR + acoustic evaluation.

- **Interactive Audio Showcase (Ground Truth vs. Baseline vs. Fine-tuned v2):** [docs/index.html](docs/index.html) (`https://michalslowakiewicz.github.io/West_Slavic_TTS/`)
- **Target Language:** Upper Sorbian (`hsb`), trained on [`Korla/nahrawanja-tts`](https://huggingface.co/datasets/Korla/nahrawanja-tts) (24 kHz mono `PCM_16`, strict zero-leakage hold-out evaluation).

---

## Hold-Out Benchmark Results (Upper Sorbian `hsb`)

All systems are evaluated on the **exact same 80 strict hold-out `test` utterances** (`69 korla`, `11 cyril`, `7.04 min` total, `444` target diacritic occurrences — zero overlap with training splits or voice reference prompts). Round-trip intelligibility is measured with [`zalozbadev/whisper-large-v3-turbo-hsb-aug-v2`](https://huggingface.co/zalozbadev/whisper-large-v3-turbo-hsb-aug-v2), naturalness with `UTMOSv2` (`utmos22_strong`), and speaker similarity with `microsoft/wavlm-base-plus-sv`.

### 1. Overall Progression (Baseline → v1 → v2 → Human GT)

| Metric | Baseline `F5TTS_v1_Base` (0 steps) | Fine-tuned HSB v1 (1.25 h, 3.75k steps) | **Fine-tuned HSB v2 (2.82 h, reinit)** | Human GT Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| **Corpus WER** (Whisper HSB) ↓ | 110.10% | 24.38% | **7.88%** *(3.1x lower than v1)* | 0.37% |
| **Corpus CER** (Whisper HSB) ↓ | 57.97% | 7.16% | **2.10%** *(3.4x lower than v1)* | 0.12% |
| **Diacritic Error Rate (10 chars, n=444)** ↓ | 92.79% (412/444) | 17.34% (77/444) | **6.08%** *(27/444 — 2.9x fewer errors)* | 0.00% (0/444) |
| **UTMOS Naturalness (1–5)** ↑ | 3.766 | 3.804 | **3.870** | 3.820 |
| **Speaker Similarity (WavLM cosine)** ↑ | 0.9466 | 0.9675 | **0.9698** | 1.0000 |
| **Median RTF (NVIDIA L4, NFE=32)** ↓ | 0.275 | 0.277 | **0.270** *(~3.7x real-time)* | — |

### 2. Per-Speaker Hold-Out Breakdown (Mean Utterance Metrics)

| Speaker | Train Clips (v1 → v2) | Test Clips | v1 WER / CER / DER | **v2 WER / CER / DER** | **v2 UTMOS / SpkSim** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `korla` | 714 → 1,377 | 69 | 26.3% / 7.5% / 15.8% | **7.8% / 2.0% / 5.9%** | **3.908 / 0.971** |
| `cyril` | 119 → 540 *(4.5x)* | 11 | 26.6% / 10.1% / 18.5% | **7.8% / 3.0% / 11.5%** | **3.631 / 0.964** |

### 3. Per-Diacritic Error Rate Breakdown (Hold-Out Test, n=444)

| Diacritic | Occurrences (n) | Baseline (0 steps) | HSB v1 (no reinit) | **HSB v2 (force reinit)** | Human GT | v1 → v2 Note |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ź` (`dź`) | 38 | 79.0% | 2.6% | **0.0%** (0/38) | 0.0% | Zero errors on hold-out |
| `ž` | 45 | 91.1% | 8.9% | **2.2%** (1/45) | 0.0% | 4.0x reduction |
| `č` | 32 | 100.0% | 9.4% | **3.1%** (1/32) | 0.0% | 3.0x reduction |
| `ć` | 58 | 94.8% | 10.3% | **5.2%** (3/58) | 0.0% | 2.0x reduction |
| `ě` | 91 | 89.0% | 28.6% | **5.5%** (5/91) | 0.0% | Pinyin tone-3 collision resolved (5.2x) |
| `ł` | 38 | 92.1% | 15.8% | **7.9%** (3/38) | 0.0% | 2.0x reduction |
| `ó` | 37 | 91.9% | 32.4% | **8.1%** (3/37) | 0.0% | Pinyin tone-2 collision resolved (4.0x) |
| `ř` | 23 | 100.0% | 13.0% | **8.7%** (2/23) | 0.0% | 1.5x reduction |
| `š` | 76 | 98.7% | 15.8% | **10.5%** (8/76) | 0.0% | 1.5x reduction |
| `ń` | 6 | 100.0% | 66.7% | **16.7%** (1/6) | 0.0% | Pinyin tone-2 collision + 2.1x more train samples (4.0x) |

---

## Key Engineering Findings (v1 → v2)

1. **Mandarin Pinyin tone embedding collision (`ě, ó, ń`):** `F5TTS_v1_Base` already contains all 10 lowercase Upper Sorbian diacritics in its 2,545-token vocabulary, including `ě` (tone 3), `ó` (tone 2), and `ń` (tone 2) pretrained as Mandarin Pinyin characters. In v1, only unseen uppercase tokens were initialized, leaving `ě, ó, ń` stuck at 28.6%–66.7% error. Adding `force_reinit_tokens` in [vocab_extend.py](src/wstts/model/vocab_extend.py) to overwrite existing target diacritic embeddings from Latin phonetic bases (`e, o, n, ...`) alongside `lr=4e-5` cut their error rates by 4x–5x.
2. **Leak-free recovery of raw studio recordings (`1.25 h → 2.82 h`):** The raw sessions in `Korla/nahrawanja-tts` contain ~50% pauses and retakes. [align_root.py](src/wstts/data/align_root.py) segments audio via Silero-VAD, transcribes with `whisper-large-v3-turbo-hsb-aug-v2`, keeps only single lowest-CER takes (`CER <= 0.08`, `1.5–15.0 s`, `7–22 chars/s`), and enforces a strict anti-leakage gate (`exact`, substring, and `fuzzy >= 0.75`) against the frozen v1 `val` (50) and `test` (80) splits. This added 1,122 clean clips (+95.2 min), increased `cyril` 4.5x (closing the speaker ratio from `6.0:1` to `2.55:1`), and doubled `ń` coverage.
3. **EMA lag vs. raw checkpoints & live HF sync:** Because upstream `f5-tts` uses a fixed `EMA(beta=0.9999)`, even at ~9k–10k updates roughly 40% of `ema_model` remains anchored to the English/Chinese base weights (`val` WER 94.7% EMA vs. 7.0% raw). [trainer_wrapper.py](src/wstts/model/trainer_wrapper.py) exports lightweight BF16 `_ema.safetensors` and `_raw.safetensors` checkpoints (~643 MB each) via a background sync thread (`CheckpointSyncWatcher`) with automatic `super_squash_history` to keep private Hub storage compact (~11.3 GB total).
4. **Acoustic metrics alone are misleading in low-resource TTS:** The 0-step baseline achieves `UTMOS = 3.77` and `SpkSim = 0.947` while speaking unintelligible gibberish (`WER = 110.1%`, `DER = 92.8%`). Pairing round-trip target-language ASR with a real human GT ceiling (`WER = 0.37%`, `DER = 0.00%`) plus CUDA-synchronized warmup RTF benchmarking eliminates both blind spots.

---

## Repository Layout

```text
├── configs/
│   ├── hsb_pilot.yaml          # v1 Upper Sorbian L4 BF16 baseline config
│   ├── hsb_v2_full.yaml        # v2 config (force_reinit_tokens, scaled LR/batch, live HF sync)
│   └── hsb_sanity.yaml         # T4 smoke-test config
├── src/wstts/
│   ├── config.py               # Pydantic v2 experiment schema
│   ├── text/                   # Pluggable text normalizers and sentence selection
│   ├── data/                   # 24 kHz audio prep (normalize -> trim), splits, root alignment
│   ├── model/                  # Phonetic vocab extension/reinit & F5-TTS trainer wrapper
│   ├── eval/                   # Round-trip Whisper ASR, UTMOS/WavLM, HTML A/B & Pages export
│   ├── infer.py                # Local / HF Hub inference engine (safetensors-first, VRAM cleanup)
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

Heavy GPU dependencies (`torch`, `f5-tts`, `transformers`, `gradio`) are isolated under `[project.optional-dependencies.train]` so local development and testing stay fast:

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
  --checkpoint MichalSlowakiewicz/hsb-f5-v2 \
  --ckpt-filename model_last_raw.safetensors \
  --out sample.wav

# Launch Gradio demo
uv run python app/gradio_app.py \
  --checkpoint MichalSlowakiewicz/hsb-f5-v2 \
  --ckpt-filename model_last_raw.safetensors
```

### 3. Remote Colab L4 Pipeline (v2)

```bash
# 1) Build leak-free v2 dataset from raw recordings + frozen v1 val/test splits
colab run --gpu L4 --timeout 0 scripts/remote_align_root.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --base-prepared-hf-repo MichalSlowakiewicz/hsb-f5-prepared \
  --output-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2

# 2) Fine-tune F5-TTS on NVIDIA L4 (with live HF checkpoint sync & history squashing)
colab run --gpu L4 --timeout 0 scripts/remote_train.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2 \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-v2

# 3) Select best checkpoint on frozen validation split, then run final test benchmark
colab run --gpu L4 --timeout 0 scripts/remote_eval.py \
  --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
  --config configs/hsb_v2_full.yaml \
  --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2 \
  --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-v2 \
  --ckpt-filename model_last_raw.safetensors \
  --split test \
  --upload-synth-wavs \
  --run-tag v2_test_final_raw
```
