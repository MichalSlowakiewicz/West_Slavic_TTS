"""CPU unit tests for round-trip demo sample verification, visual diff, and HTML rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from wstts.eval.verify_samples import (
    classify_intelligibility,
    render_char_diff_html,
    render_verified_demo_html,
    score_demo_sample,
    verified_rows_to_json_dict,
)
from wstts.text import get_normalizer


def test_char_diff_and_intelligibility_grades() -> None:
    diff_exact = render_char_diff_html("dźěćo", "dźěćo")
    assert "diff-sub" not in diff_exact
    assert "diff-ok" in diff_exact

    diff_sub = render_char_diff_html("čita", "cita")
    assert "<del>č</del><ins>c</ins>" in diff_sub

    assert classify_intelligibility(0.02, 0.05) == "EXCELLENT"
    assert classify_intelligibility(0.09, 0.15) == "GOOD"
    assert classify_intelligibility(0.20, 0.30) == "FAIR"
    assert classify_intelligibility(0.40, 0.50) == "POOR"


def test_score_demo_sample_and_render_verified_html(tmp_path: Path) -> None:
    wav_path = tmp_path / "01_short_korla.wav"
    sf.write(wav_path, np.zeros(24000, dtype=np.float32), 24000, subtype="PCM_16")

    norm = get_normalizer("hsb")
    row = score_demo_sample(
        sample_id="01_short",
        label="Krótka (~3 s)",
        speaker="korla",
        intended_text="Witajće k nam! Dźensa je rjany dźeń.",
        wav_path=wav_path,
        duration_sec=3.1,
        rtf=0.22,
        asr_primary_text="Witajće k nam dźensa je rjany dźeń",
        asr_secondary_text="Witajce k nam dźensa je rjany dźeń",
        normalizer=norm,
        target_diacritics=norm.diacritics,
        utmos=4.15,
        speaker_similarity=0.87,
    )
    assert row.wer == 0.0
    assert row.cer == 0.0
    assert row.diacritic_error_rate == 0.0
    assert row.verdict == "EXCELLENT"

    html_out = render_verified_demo_html(
        title="Verified Demo",
        rows=[row],
        primary_asr_id="zalozbadev/whisper-large-v3-turbo-hsb-aug-v2",
        secondary_asr_id="Korla/whisper-large-v3-turbo-hsb-v1",
    )
    assert "EXCELLENT" in html_out
    assert "data:audio/wav;base64," in html_out
    assert "Korla/whisper-large-v3-turbo-hsb-v1" in html_out
    assert "4.15" in html_out

    payload = verified_rows_to_json_dict([row], "primary-asr", "secondary-asr")
    assert payload["sample_count"] == 1
    assert payload["mean_cer"] == 0.0
