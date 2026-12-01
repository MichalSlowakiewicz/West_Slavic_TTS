"""Offline unit tests for Korla/nahrawanja-tts metadata inspection logic."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from wstts.data.inspect_hsb import (
    RepoFileInfo,
    TranscriptRecord,
    analyze_transcripts,
    filter_metadata_files,
    parse_speaker_transcripts,
    summarize_repo_tree,
)
from wstts.text import get_normalizer


def test_summarize_repo_tree_and_filter_metadata() -> None:
    files = [
        RepoFileInfo("README.md", 2048),
        RepoFileInfo("Korla/metadata.csv", 1024),
        RepoFileInfo("Korla/wavs/001.wav", 120_000),
        RepoFileInfo("Korla/wavs/002.wav", 180_000),
        RepoFileInfo("Cyril/raw_session.wav", 12_000_000),
    ]
    summary = summarize_repo_tree(files, large_audio_threshold_bytes=5_000_000)
    assert summary["total_files"] == 5
    assert summary["folders"]["Korla"][".wav"]["count"] == 2
    assert len(summary["large_audio_files"]) == 1
    assert summary["large_audio_files"][0]["path"] == "Cyril/raw_session.wav"

    meta = filter_metadata_files(files)
    assert [m.path for m in meta] == ["README.md", "Korla/metadata.csv"]


def test_parse_ljspeech_table_and_paired_txt(tmp_path: Path) -> None:
    korla_csv = tmp_path / "Korla" / "metadata.csv"
    korla_csv.parent.mkdir(parents=True)
    korla_csv.write_text(
        "001|Dźěns je rjany dźeń.\n002|Witajće!\n003|Missing wav.\n",
        encoding="utf-8",
    )
    cyril_txt1 = tmp_path / "Cyril" / "c01.txt"
    cyril_txt1.parent.mkdir(parents=True)
    cyril_txt1.write_text("Łódź jědźe po rěce.", encoding="utf-8")

    repo_files = [
        RepoFileInfo("Korla/metadata.csv", 100),
        RepoFileInfo("Korla/wavs/001.wav", 50_000),
        RepoFileInfo("Korla/wavs/002.wav", 50_000),
        RepoFileInfo("Korla/wavs/999.wav", 50_000),
        RepoFileInfo("Cyril/c01.txt", 30),
        RepoFileInfo("Cyril/c01.wav", 60_000),
    ]
    local_files = {
        "Korla/metadata.csv": korla_csv,
        "Cyril/c01.txt": cyril_txt1,
    }

    records_by_speaker, alignment = parse_speaker_transcripts(repo_files, local_files)
    assert len(records_by_speaker["Korla"]) == 3
    assert alignment["Korla"]["metadata_format"] == "ljspeech_table"
    assert alignment["Korla"]["matched_pairs"] == 2
    assert alignment["Korla"]["missing_audio_count"] == 1
    assert alignment["Korla"]["orphan_audio_count"] == 1

    assert len(records_by_speaker["Cyril"]) == 1
    assert alignment["Cyril"]["metadata_format"] == "paired_txt"
    assert alignment["Cyril"]["matched_pairs"] == 1
    assert alignment["Cyril"]["missing_audio_count"] == 0


def test_analyze_transcripts_counts_diacritics_and_unexpected() -> None:
    norm = get_normalizer("hsb")
    nfd_text = unicodedata.normalize("NFD", "Čěske dźěći 5.")
    records = [
        TranscriptRecord("Korla", "001", nfd_text, "Korla/metadata.csv"),
        TranscriptRecord("Cyril", "002", "Što je řěč a łódź?", "Cyril/002.txt"),
    ]
    report = analyze_transcripts(records, norm)
    assert report["utterance_count"] == 2
    assert report["non_nfc_count"] == 1
    assert report["diacritic_counts"]["č"] == 2
    assert report["diacritic_counts"]["dź"[-1]] >= 1
    assert report["diacritic_counts"]["ř"] == 1
    unexpected_chars = {entry["char"] for entry in report["normalized_unexpected_chars"]}
    assert unexpected_chars == {"5"}
