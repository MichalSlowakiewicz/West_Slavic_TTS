"""Unit tests for roundtrip ASR metrics, acoustic metrics, and static HTML A/B report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from wstts.config import load_config
from wstts.eval.acoustic_metrics import (
    AcousticMetricsEvaluator,
    UtteranceAcousticResult,
    aggregate_acoustic_metrics,
    compute_rtf,
    cosine_similarity,
    run_acoustic_eval,
)
from wstts.eval.build_ab_report import build_ab_report_from_files
from wstts.eval.roundtrip_asr import (
    compute_cer,
    compute_diacritic_error_rate,
    compute_wer,
    evaluate_transcript_pairs,
    normalize_for_asr_eval,
)
from wstts.text import get_normalizer

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_wer_cer_and_diacritic_error_rate() -> None:
    norm = get_normalizer("hsb")
    ref = normalize_for_asr_eval("Dźěćo čita knihu w šuli!", norm)
    hyp_perfect = normalize_for_asr_eval("dźěćo čita knihu w šuli", norm)

    wer_ok, _, _ = compute_wer(ref, hyp_perfect)
    cer_ok, _, _ = compute_cer(ref, hyp_perfect)
    assert wer_ok == 0.0
    assert cer_ok == 0.0

    diacritics = ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž")
    der_ok = compute_diacritic_error_rate(ref, hyp_perfect, diacritics)
    assert der_ok.error_rate == 0.0
    assert der_ok.ref_total == 5  # ź, ě, ć, č, š

    # Drop carons on č -> c and š -> s (2 errors out of 5 target diacritics = 0.40)
    hyp_degraded = normalize_for_asr_eval("dźěćo cita knihu w suli", norm)
    der_deg = compute_diacritic_error_rate(ref, hyp_degraded, diacritics)
    assert der_deg.ref_total == 5
    assert der_deg.errors == 2
    assert der_deg.correct == 3
    assert der_deg.error_rate == pytest.approx(0.4, abs=1e-4)
    assert der_deg.per_diacritic["č"]["errors"] == 1
    assert der_deg.per_diacritic["š"]["errors"] == 1
    assert der_deg.per_diacritic["ź"]["errors"] == 0


def test_evaluate_transcript_pairs_corpus_aggregation() -> None:
    norm = get_normalizer("hsb")
    diacritics = ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž")
    items = [
        {"utt_id": "001", "speaker": "korla", "ref_text": "Łódź jědźe.", "hyp_text": "Łódź jědźe"},
        {
            "utt_id": "002",
            "speaker": "cyril",
            "ref_text": "Řěč je rjana.",
            "hyp_text": "Rec je rjana",
        },
    ]
    res = evaluate_transcript_pairs(items, normalizer=norm, target_diacritics=diacritics)
    assert res["utterance_count"] == 2
    assert 0.0 < res["corpus_wer"] < 0.5
    assert res["diacritic_ref_total"] == 8  # ł, ó, ź, ě, ź + ř, ě, č
    assert res["diacritic_errors"] == 3     # ř->r, ě->e, č->c
    assert res["corpus_diacritic_error_rate"] == pytest.approx(3 / 8, abs=1e-3)


def test_cosine_similarity_rtf_and_acoustic_aggregation() -> None:
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(v1, v2) == pytest.approx(1.0)
    assert cosine_similarity(v1, v3) == pytest.approx(0.0)
    assert cosine_similarity(np.zeros(3), v1) == 0.0

    assert compute_rtf(0.5, 2.0) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        compute_rtf(0.5, 0.0)

    records = [
        UtteranceAcousticResult("001", "korla", "gt1.wav", "s1.wav", 2.0, 4.1, 0.85, 0.25),
        UtteranceAcousticResult("002", "cyril", "gt2.wav", "s2.wav", 3.0, 3.9, 0.81, 0.35),
    ]
    agg = aggregate_acoustic_metrics(records)
    assert agg["utterance_count"] == 2
    assert agg["utmos"]["mean"] == pytest.approx(4.0)
    assert agg["speaker_similarity"]["mean"] == pytest.approx(0.83)
    assert agg["rtf"]["mean"] == pytest.approx(0.30)


def test_build_ab_report_html_embedded_and_relative(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    prep_dir = tmp_path / "prepared"
    synth_dir = tmp_path / "synth"
    (prep_dir / "wavs").mkdir(parents=True)
    synth_dir.mkdir(parents=True)

    sr = 24000
    wave = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.linspace(0, 1.0, sr, endpoint=False))).astype(
        np.float32
    )
    sf.write(prep_dir / "wavs" / "korla_u01.wav", wave, sr, subtype="PCM_16")
    sf.write(synth_dir / "korla_u01.wav", wave, sr, subtype="PCM_16")

    manifest_path = prep_dir / "splits_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "splits": {
                    "test": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
                            "audio_rel_path": "wavs/korla_u01.wav",
                            "text": 'Dźěćo čita <knihu> "w šuli".',
                        }
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    asr_json = tmp_path / "asr.json"
    asr_json.write_text(
        json.dumps(
            {
                "asr_model_id": "zalozbadev/whisper-large-v3-turbo-hsb-aug-v2",
                "corpus_wer": 0.05,
                "corpus_cer": 0.02,
                "corpus_diacritic_error_rate": 0.01,
                "per_diacritic": {"č": {"ref_count": 1, "error_rate": 0.0}},
                "utterances": [
                    {
                        "utt_id": "u01",
                        "speaker": "korla",
                        "hyp_text": "Dźěćo čita knihu w šuli",
                        "wer": 0.0,
                        "cer": 0.0,
                        "diacritic_error_rate": 0.0,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    acoustic_json = tmp_path / "acoustic.json"
    acoustic_json.write_text(
        json.dumps(
            {
                "utmos": {"mean": 4.2},
                "speaker_similarity": {"mean": 0.88},
                "rtf": {"mean": 0.22},
                "utterances": [
                    {
                        "utt_id": "u01",
                        "speaker": "korla",
                        "utmos": 4.2,
                        "speaker_similarity": 0.88,
                        "rtf": 0.22,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_embedded = build_ab_report_from_files(
        cfg=cfg,
        manifest_path=manifest_path,
        prepared_dir=prep_dir,
        synth_dir=synth_dir,
        output_html=tmp_path / "report_embedded.html",
        asr_json_path=asr_json,
        acoustic_json_path=acoustic_json,
        embed_audio=True,
    )
    html_text = out_embedded.read_text(encoding="utf-8")
    assert "data:audio/wav;base64," in html_text
    assert "&lt;knihu&gt;" in html_text  # properly HTML-escaped
    assert '<span class="dia">č</span>' in html_text
    assert "zalozbadev/whisper-large-v3-turbo-hsb-aug-v2" in html_text
    assert "4.20" in html_text

    out_rel = build_ab_report_from_files(
        cfg=cfg,
        manifest_path=manifest_path,
        prepared_dir=prep_dir,
        synth_dir=synth_dir,
        output_html=tmp_path / "report_rel.html",
        embed_audio=False,
    )
    rel_text = out_rel.read_text(encoding="utf-8")
    assert "prepared/wavs/korla_u01.wav" in rel_text
    assert "synth/korla_u01.wav" in rel_text


def test_run_acoustic_eval_handles_zero_timing_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    prep_dir = tmp_path / "prepared"
    synth_dir = tmp_path / "synth"
    (prep_dir / "wavs").mkdir(parents=True)
    synth_dir.mkdir(parents=True)

    wave = np.zeros(24000, dtype=np.float32)
    sf.write(prep_dir / "wavs" / "korla_u01.wav", wave, 24000, subtype="PCM_16")
    sf.write(synth_dir / "korla_u01.wav", wave, 24000, subtype="PCM_16")

    manifest_path = tmp_path / "splits_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "splits": {
                    "test": [
                        {
                            "utt_id": "u01",
                            "speaker": "korla",
                            "audio_rel_path": "wavs/korla_u01.wav",
                            "text": "Witajće k nam.",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    timings_path = tmp_path / "timings.json"
    timings_path.write_text(json.dumps({"korla_u01": 0.0, "u01": 5.0}), encoding="utf-8")

    monkeypatch.setattr(AcousticMetricsEvaluator, "score_utmos", lambda self, p: 4.0)
    monkeypatch.setattr(
        AcousticMetricsEvaluator, "score_speaker_similarity", lambda self, a, b: 0.9
    )

    summary = run_acoustic_eval(
        cfg=cfg,
        manifest_path=manifest_path,
        prepared_dir=prep_dir,
        synth_dir=synth_dir,
        timings_json=timings_path,
        split_name="test",
    )
    assert summary["utterances"][0]["rtf"] == 0.0
    assert summary["rtf"]["count"] == 1
    assert summary["rtf"]["mean"] == 0.0
