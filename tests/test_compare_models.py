"""Unit tests for internal multi-model benchmark comparison and Coqui config patching."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from wstts.eval.compare_models import (
    SystemSpec,
    build_internal_comparison,
    parse_system_arg,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_external_script() -> object:
    script_path = REPO_ROOT / "scripts" / "remote_eval_external.py"
    spec = importlib.util.spec_from_file_location("remote_eval_external_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_coqui_config_speakers_rewrites_top_and_nested_paths(tmp_path: Path) -> None:
    mod = _load_external_script()
    cfg_in = tmp_path / "config.json"
    spk_pth = tmp_path / "speakers.pth"
    spk_pth.write_bytes(b"stub")
    cfg_in.write_text(
        json.dumps(
            {
                "model": "vits",
                "speakers_file": "models/kostrjanc/korla/speakers.pth",
                "model_args": {
                    "num_speakers": 1,
                    "speakers_file": "models/kostrjanc/korla/speakers.pth",
                },
            }
        ),
        encoding="utf-8",
    )
    out_cfg = tmp_path / "patched.json"
    mod.patch_coqui_config_speakers(cfg_in, spk_pth, out_cfg)  # type: ignore[attr-defined]
    patched = json.loads(out_cfg.read_text(encoding="utf-8"))
    expected = str(spk_pth.resolve())
    assert patched["speakers_file"] == expected
    assert patched["model_args"]["speakers_file"] == expected


def test_parse_system_arg_and_build_internal_comparison(tmp_path: Path) -> None:
    prep_dir = tmp_path / "prepared"
    (prep_dir / "wavs").mkdir(parents=True)
    v2_synth = tmp_path / "v2_synth"
    ext_synth = tmp_path / "ext_synth"
    v2_synth.mkdir()
    ext_synth.mkdir()

    wave = np.zeros(24000, dtype=np.float32)
    sf.write(prep_dir / "wavs" / "korla_u01.wav", wave, 24000, subtype="PCM_16")
    sf.write(v2_synth / "korla_u01.wav", wave, 24000, subtype="PCM_16")
    sf.write(ext_synth / "korla_u01.wav", wave, 24000, subtype="PCM_16")

    manifest = tmp_path / "splits_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "splits": {
                    "test": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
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

    def _write_eval(
        prefix: str, wer: float, cer: float, der: float, utmos: float, spksim: float, rtf: float
    ) -> tuple[Path, Path]:
        asr_p = tmp_path / f"{prefix}_asr.json"
        ac_p = tmp_path / f"{prefix}_ac.json"
        asr_p.write_text(
            json.dumps(
                {
                    "utterance_count": 1,
                    "corpus_wer": wer,
                    "corpus_cer": cer,
                    "corpus_diacritic_error_rate": der,
                    "diacritic_ref_total": 4,
                    "diacritic_errors": int(round(der * 4)),
                    "per_diacritic": {
                        "č": {"ref_count": 1, "errors": 0, "error_rate": 0.0},
                        "ě": {"ref_count": 2, "errors": 1 if der > 0.1 else 0, "error_rate": der},
                    },
                    "utterances": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
                            "hyp_text": "Čěske dźěći łódź",
                            "wer": wer,
                            "cer": cer,
                            "diacritic_error_rate": der,
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        ac_p.write_text(
            json.dumps(
                {
                    "utterance_count": 1,
                    "utmos": {"mean": utmos},
                    "speaker_similarity": {"mean": spksim},
                    "rtf": {"median": rtf, "mean": rtf},
                    "utterances": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
                            "utmos": utmos,
                            "speaker_similarity": spksim,
                            "rtf": rtf,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return asr_p, ac_p

    v2_asr, v2_ac = _write_eval("v2", 0.08, 0.02, 0.05, 4.05, 0.975, 0.27)
    ext_asr, ext_ac = _write_eval("ext", 0.12, 0.04, 0.15, 3.65, 0.920, 0.08)
    gt_asr, gt_ac = _write_eval("gt", 0.004, 0.001, 0.0, 3.82, 1.0, 0.0)

    parsed = parse_system_arg(f"Human GT|{gt_asr}|{gt_ac}")
    assert parsed.is_gt is True
    assert parsed.acoustic_json == gt_ac

    out_html = tmp_path / "internal_benchmark.html"
    out_json = tmp_path / "internal_benchmark.json"
    payload = build_internal_comparison(
        specs=[
            SystemSpec("F5-TTS v2", v2_asr, v2_ac, v2_synth, is_gt=False),
            SystemSpec("Korla Coqui VITS", ext_asr, ext_ac, ext_synth, is_gt=False),
            parsed,
        ],
        target_diacritics=("č", "ě"),
        output_html=out_html,
        output_json=out_json,
        manifest_path=manifest,
        prepared_dir=prep_dir,
    )
    assert len(payload["systems"]) == 3
    html_text = out_html.read_text(encoding="utf-8")
    assert "F5-TTS v2" in html_text
    assert "Korla Coqui VITS" in html_text
    assert "Internal Benchmark Note" in html_text
    assert "data:audio/wav;base64," in html_text
    assert out_json.is_file()
