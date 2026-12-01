"""Unit tests for GitHub Pages A/B showcase export and baseline remote_eval dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from wstts.config import load_config
from wstts.eval.export_pages import export_github_pages, select_representative_test_samples

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_select_representative_test_samples_balances_speakers() -> None:
    records = [
        {"utt_id": f"k{i}", "speaker": "korla", "duration_sec": 5.0, "text": "Čěske dźěći řěč."}
        for i in range(6)
    ] + [
        {"utt_id": f"c{i}", "speaker": "cyril", "duration_sec": 5.5, "text": "Łódź a šula ó ž."}
        for i in range(3)
    ]
    picked = select_representative_test_samples(
        records,
        target_diacritics=("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž"),
        count=6,
    )
    assert len(picked) == 6
    speakers = [r["speaker"] for r in picked]
    assert speakers.count("cyril") == 3
    assert speakers.count("korla") == 3


def test_export_github_pages_with_gt_base_and_ft_audio(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    prep_dir = tmp_path / "prepared"
    base_dir = tmp_path / "base_synth"
    ft_dir = tmp_path / "ft_synth"
    for d in (prep_dir / "wavs", base_dir, ft_dir):
        d.mkdir(parents=True)

    wave = np.zeros(24000, dtype=np.float32)
    sf.write(prep_dir / "wavs" / "korla_u01.wav", wave, 24000, subtype="PCM_16")
    sf.write(base_dir / "korla_u01.wav", wave, 24000, subtype="PCM_16")
    sf.write(ft_dir / "korla_u01.wav", wave, 24000, subtype="PCM_16")

    manifest = tmp_path / "splits_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "splits": {
                    "test": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
                            "duration_sec": 5.0,
                            "audio_rel_path": "wavs/korla_u01.wav",
                            "text": "Čěske dźěći łódź.",
                        }
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    base_asr = tmp_path / "base_asr.json"
    base_asr.write_text(
        json.dumps(
            {
                "corpus_wer": 0.62,
                "corpus_cer": 0.35,
                "corpus_diacritic_error_rate": 0.48,
                "per_diacritic": {"č": {"ref_count": 10, "error_rate": 0.9}},
            }
        ),
        encoding="utf-8",
    )
    ft_asr = tmp_path / "ft_asr.json"
    ft_asr.write_text(
        json.dumps(
            {
                "corpus_wer": 0.14,
                "corpus_cer": 0.05,
                "corpus_diacritic_error_rate": 0.07,
                "per_diacritic": {"č": {"ref_count": 10, "error_rate": 0.1}},
            }
        ),
        encoding="utf-8",
    )
    gt_asr = tmp_path / "gt_asr.json"
    gt_asr.write_text(
        json.dumps(
            {
                "corpus_wer": 0.004,
                "corpus_cer": 0.001,
                "corpus_diacritic_error_rate": 0.0,
                "per_diacritic": {"č": {"ref_count": 10, "error_rate": 0.0}},
            }
        ),
        encoding="utf-8",
    )

    docs_dir = tmp_path / "docs"
    index_path = export_github_pages(
        cfg=cfg,
        output_dir=docs_dir,
        manifest_path=manifest,
        prepared_dir=prep_dir,
        base_synth_dir=base_dir,
        ft_synth_dir=ft_dir,
        base_asr_json=base_asr,
        ft_asr_json=ft_asr,
        gt_asr_json=gt_asr,
        num_samples=4,
    )
    html_text = index_path.read_text(encoding="utf-8")
    assert "PRELIMINARY / PENDING RESULTS" in html_text
    assert "62.0%" in html_text
    assert "14.0%" in html_text
    assert "0.4%" in html_text
    assert "Per-Diacritic Error Rate Breakdown" in html_text
    assert "audio/gt/01_korla_u01.wav" in html_text
    assert "audio/base/01_korla_u01.wav" in html_text
    assert "audio/ft/01_korla_u01.wav" in html_text
    assert (docs_dir / "audio" / "ft" / "01_korla_u01.wav").is_file()
