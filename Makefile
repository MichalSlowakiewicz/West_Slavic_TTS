.PHONY: sync-dev test lint typecheck inspect-hsb prep-hsb colab-sanity colab-train colab-eval eval-report

CONFIG ?= configs/hsb_pilot.yaml
SANITY_CONFIG ?= configs/hsb_sanity.yaml
PREPARED_DIR ?= data/prepared/hsb_pilot
REPO_URL ?=
DATASET_HF_REPO ?=
CKPT_HF_REPO ?=

sync-dev:
	uv sync --python 3.11 --extra dev

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts

typecheck:
	uv run mypy src tests scripts

inspect-hsb:
	uv run python -m wstts.data.inspect_hsb --output reports/hsb_inspection.json

prep-hsb:
	uv run python -m wstts.data.prepare_f5 --config $(CONFIG) --output-dir $(PREPARED_DIR)

colab-sanity:
	colab run --gpu T4 --timeout 0 scripts/remote_sanity.py --config $(SANITY_CONFIG) $(if $(REPO_URL),--repo-url $(REPO_URL),) $(if $(DATASET_HF_REPO),--dataset-hf-repo $(DATASET_HF_REPO),) $(if $(CKPT_HF_REPO),--checkpoint-hf-repo $(CKPT_HF_REPO),)

colab-train:
	colab run --gpu L4 --timeout 0 scripts/remote_train.py --config $(CONFIG) $(if $(REPO_URL),--repo-url $(REPO_URL),) $(if $(DATASET_HF_REPO),--dataset-hf-repo $(DATASET_HF_REPO),) $(if $(CKPT_HF_REPO),--checkpoint-hf-repo $(CKPT_HF_REPO),)

colab-eval:
	colab run --gpu L4 --timeout 0 scripts/remote_eval.py --config $(CONFIG) $(if $(REPO_URL),--repo-url $(REPO_URL),) $(if $(DATASET_HF_REPO),--dataset-hf-repo $(DATASET_HF_REPO),) $(if $(CKPT_HF_REPO),--checkpoint-hf-repo $(CKPT_HF_REPO),)

SYNTH_DIR ?= reports/synth_test
ASR_JSON ?= reports/roundtrip_asr.json
ACOUSTIC_JSON ?= reports/acoustic_metrics.json
AB_HTML ?= reports/ab_report.html

eval-report:
	uv run python -m wstts.eval.build_ab_report --config $(CONFIG) --manifest $(PREPARED_DIR)/splits_manifest.json --prepared-dir $(PREPARED_DIR) --synth-dir $(SYNTH_DIR) --asr-json $(ASR_JSON) --acoustic-json $(ACOUSTIC_JSON) --output $(AB_HTML)
