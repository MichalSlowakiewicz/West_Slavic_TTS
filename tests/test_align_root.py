"""CPU unit tests for leak-free <root> alignment, retake deduplication, and VAD merging."""

from __future__ import annotations

import pytest

from wstts.data.align_root import (
    AlignedClip,
    SpeechSegment,
    assert_zero_leakage,
    char_error_rate,
    filter_anti_leakage,
    match_segments_to_lines,
    merge_vad_segments,
)
from wstts.text import get_normalizer


def test_merge_vad_segments_merges_short_intra_sentence_pauses() -> None:
    raw = [
        SpeechSegment(start_sec=1.0, end_sec=3.0),
        SpeechSegment(start_sec=3.3, end_sec=5.5),  # gap 0.3s -> merge
        SpeechSegment(start_sec=7.0, end_sec=9.0),  # gap 1.5s -> keep separate
        SpeechSegment(start_sec=12.0, end_sec=12.2),  # 0.2s < min_seg_sec -> drop
    ]
    merged = merge_vad_segments(raw, max_gap_sec=0.45, max_merged_sec=14.5, min_seg_sec=0.4)
    assert len(merged) == 2
    assert merged[0].start_sec == pytest.approx(1.0)
    assert merged[0].end_sec == pytest.approx(5.5)
    assert merged[1].start_sec == pytest.approx(7.0)
    assert merged[1].end_sec == pytest.approx(9.0)


def test_match_segments_picks_cleanest_retake_and_filters_quality() -> None:
    norm = get_normalizer("hsb")
    lines = [
        "Łazowska wosada je z Delnim Wujězdom zwjazana.",  # 47 chars
        "Dźěćo čita zajimawu knihu w šuli.",               # 34 chars
        "Kr.",                                             # too short
    ]
    segments = [
        # Retake 1 (higher CER, minor typo)
        SpeechSegment(
            start_sec=0.0,
            end_sec=4.0,
            transcript="Łazowska wosada je z Delnim Wujězdom zwjasana",
        ),
        # Retake 2 (exact match, lower CER -> must win!)
        SpeechSegment(
            start_sec=10.0,
            end_sec=14.0,
            transcript="Łazowska wosada je z Delnim Wujězdom zwjazana",
        ),
        # Split across 2 adjacent segments -> should merge cleanly
        SpeechSegment(start_sec=20.0, end_sec=21.6, transcript="Dźěćo čita"),
        SpeechSegment(start_sec=22.0, end_sec=23.2, transcript="zajimawu knihu w šuli"),
        # Too short (< 1.5s)
        SpeechSegment(start_sec=30.0, end_sec=30.8, transcript="Kr"),
        # Hallucinated / high CER (> 0.08)
        SpeechSegment(
            start_sec=40.0,
            end_sec=44.0,
            transcript="Kompletnje druha sada kotraž njepasuje",
        ),
    ]
    accepted, rej = match_segments_to_lines(
        segments=segments,
        lines=lines,
        source_file="Korla 10",
        speaker="korla",
        normalizer=norm,
        max_cer=0.08,
        min_duration_sec=1.5,
        max_duration_sec=15.0,
        min_cps=7.0,
        max_cps=22.0,
    )
    assert len(accepted) == 2
    assert accepted[0].line_index == 0
    assert accepted[0].start_sec == pytest.approx(10.0)
    assert accepted[0].cer == 0.0
    assert accepted[1].line_index == 1
    assert accepted[1].is_merged_vad is True
    assert accepted[1].cer == 0.0
    assert rej.get("duplicate_retake_dropped", 0) == 1
    assert char_error_rate("Łódź", "Łódź") == 0.0


def test_filter_anti_leakage_and_assert_zero_leakage() -> None:
    clips = [
        AlignedClip(
            source_file="Cyril 9",
            speaker="cyril",
            line_index=0,
            text="Witajće k nam do Budyšina na swjedźeń.",
            start_sec=0.0,
            end_sec=3.5,
            duration_sec=3.5,
            chars_per_sec=11.1,
            whisper_text="Witajće k nam do Budyšina na swjedźeń.",
            cer=0.0,
        ),
        AlignedClip(
            source_file="Cyril 4",
            speaker="cyril",
            line_index=1,
            text="Smědźa so hordźić! Njeje to šwarne hněžko?",
            start_sec=5.0,
            end_sec=8.0,
            duration_sec=3.0,
            chars_per_sec=14.0,
            whisper_text="Smědźa so hordźić Njeje to šwarne hněžko",
            cer=0.0,
        ),
        AlignedClip(
            source_file="Korla 7",
            speaker="korla",
            line_index=2,
            text="W towaršnosći, w kotrejž smy nětkle žiwi, je ćežko.",
            start_sec=10.0,
            end_sec=14.0,
            duration_sec=4.0,
            chars_per_sec=12.5,
            whisper_text="W towaršnosći, w kotrejž smy nětkle žiwi, je ćežko.",
            cer=0.0,
        ),
        AlignedClip(
            source_file="Korla 1",
            speaker="korla",
            line_index=3,
            text="Powěda tola stajnje to samsne.",
            start_sec=16.0,
            end_sec=19.0,
            duration_sec=3.0,
            chars_per_sec=10.0,
            whisper_text="Powěda tola stajnje to samsne.",
            cer=0.0,
        ),
    ]
    val_texts = ["W towaršnosći, w kotrejž smy nětkle žiwi, je jara ćežko."]
    test_texts = ["Smědźa so hordźić Njeje to šwarne hněžko?"]
    base_train_texts = ["Powěda tola stajnje to samsne.."]

    kept, stats = filter_anti_leakage(
        clips,
        val_texts=val_texts,
        test_texts=test_texts,
        base_train_texts=base_train_texts,
        fuzzy_threshold=0.75,
    )
    assert len(kept) == 1
    assert kept[0].source_file == "Cyril 9"
    assert stats["rejected_leak_test"] == 1
    assert stats["rejected_leak_val"] == 1
    assert stats["rejected_dup_base_train"] == 1

    # Passes cleanly for safe kept text
    assert_zero_leakage(
        final_train_texts=[c.text for c in kept],
        val_texts=val_texts,
        test_texts=test_texts,
    )
    # Raises immediately if leak slips into train
    with pytest.raises(AssertionError):
        assert_zero_leakage(
            final_train_texts=[c.text for c in clips],
            val_texts=val_texts,
            test_texts=test_texts,
        )
