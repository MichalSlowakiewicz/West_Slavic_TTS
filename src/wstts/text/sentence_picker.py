"""Greedy diphone-coverage sentence picker for designing Stage 2 recording scripts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wstts.text import TextNormalizer, get_normalizer


@dataclass(frozen=True)
class SentenceSelectionResult:
    """Selected sentences and phonetic/diphone coverage summary."""

    selected: list[str]
    pool_size: int
    total_unique_diphones: int
    covered_diphones: int
    diphone_coverage_ratio: float
    diacritic_counts: dict[str, int]
    estimated_minutes: float


def extract_diphones(text: str) -> set[str]:
    """Extract word-internal and boundary character bigrams (diphones) from normalized text."""
    cleaned = " ".join(text.lower().split())
    if not cleaned:
        return set()
    padded = f"^{cleaned}$"
    return {padded[i : i + 2] for i in range(len(padded) - 1)}


def _is_valid_candidate(
    text: str,
    normalizer: TextNormalizer,
    min_words: int,
    max_words: int,
    min_chars: int,
    max_chars: int,
    reject_unexpected: bool,
) -> bool:
    if not text:
        return False
    if not (min_chars <= len(text) <= max_chars):
        return False
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    return not (reject_unexpected and normalizer.find_unexpected_chars(text))


def select_sentences_greedy(
    candidates: Sequence[str],
    normalizer: TextNormalizer,
    target_count: int,
    min_words: int = 4,
    max_words: int = 20,
    min_chars: int = 20,
    max_chars: int = 160,
    diacritic_boost: float = 2.5,
    reject_unexpected: bool = True,
    chars_per_second_estimate: float = 13.0,
) -> SentenceSelectionResult:
    """Greedily pick sentences maximizing weighted diphone & diacritic coverage.

    Each uncovered diphone scores `1.0`, or `diacritic_boost` if it contains any of the
    language's target diacritics (e.g. Silesian `ã, ŏ, ō, ô, õ`). Normalized by mild
    length penalty (`len(text) ** 0.25`) to prefer crisp, readable recording prompts.
    """
    if target_count <= 0:
        raise ValueError(f"target_count must be positive, got {target_count}")

    # Deduplicate and filter normalized candidates deterministically
    filtered: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        norm = normalizer.normalize(raw)
        if norm in seen:
            continue
        if _is_valid_candidate(
            norm,
            normalizer=normalizer,
            min_words=min_words,
            max_words=max_words,
            min_chars=min_chars,
            max_chars=max_chars,
            reject_unexpected=reject_unexpected,
        ):
            seen.add(norm)
            filtered.append(norm)

    if not filtered:
        return SentenceSelectionResult(
            selected=[],
            pool_size=0,
            total_unique_diphones=0,
            covered_diphones=0,
            diphone_coverage_ratio=0.0,
            diacritic_counts={d: 0 for d in normalizer.diacritics},
            estimated_minutes=0.0,
        )

    diacritic_set = {d.lower() for d in normalizer.diacritics}
    diphones_by_idx: list[set[str]] = [extract_diphones(s) for s in filtered]
    all_diphones: set[str] = set().union(*diphones_by_idx)

    diphone_weight: dict[str, float] = {
        dp: (diacritic_boost if any(ch in diacritic_set for ch in dp) else 1.0)
        for dp in all_diphones
    }

    covered: set[str] = set()
    remaining_indices = list(range(len(filtered)))
    selected: list[str] = []
    limit = min(target_count, len(filtered))

    for _ in range(limit):
        best_pos = -1
        best_score = -1.0

        for pos, idx in enumerate(remaining_indices):
            new_dps = diphones_by_idx[idx] - covered
            if new_dps:
                gain = sum(diphone_weight[dp] for dp in new_dps)
                score = gain / (max(len(filtered[idx]), 1) ** 0.25)
            else:
                # Secondary tie-breaker once all diphones are covered: rare diacritic density
                dia_hits = sum(1 for ch in filtered[idx].lower() if ch in diacritic_set)
                score = 1e-4 * dia_hits / max(len(filtered[idx]), 1)

            if score > best_score:
                best_score = score
                best_pos = pos

        chosen_idx = remaining_indices.pop(best_pos)
        selected.append(filtered[chosen_idx])
        covered.update(diphones_by_idx[chosen_idx])

    dia_totals: Counter[str] = Counter({d: 0 for d in normalizer.diacritics})
    total_chars = 0
    for sent in selected:
        total_chars += len(sent)
        for d, cnt in normalizer.diacritic_counts(sent).items():
            dia_totals[d] += cnt

    coverage_ratio = len(covered) / len(all_diphones) if all_diphones else 0.0
    est_minutes = (total_chars / max(chars_per_second_estimate, 1.0)) / 60.0

    return SentenceSelectionResult(
        selected=selected,
        pool_size=len(filtered),
        total_unique_diphones=len(all_diphones),
        covered_diphones=len(covered),
        diphone_coverage_ratio=round(coverage_ratio, 4),
        diacritic_counts=dict(dia_totals),
        estimated_minutes=round(est_minutes, 2),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for selecting phonetically rich sentences for recording."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Greedy diphone-coverage sentence picker for TTS corpus recording."
    )
    parser.add_argument("--language", default="szl", help="Normalizer key (e.g. szl, hsb)")
    parser.add_argument("--input", required=True, help="UTF-8 text file (one sentence per line)")
    parser.add_argument("--count", type=int, default=500, help="Number of sentences to select")
    parser.add_argument("--output", required=True, help="Output file for selected sentences")
    parser.add_argument("--report", default=None, help="Optional JSON coverage report path")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    candidates = in_path.read_text(encoding="utf-8").splitlines()
    normalizer = get_normalizer(args.language)
    result = select_sentences_greedy(candidates, normalizer=normalizer, target_count=args.count)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(result.selected) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "language": args.language,
        "selected_count": len(result.selected),
        "pool_size": result.pool_size,
        "total_unique_diphones": result.total_unique_diphones,
        "covered_diphones": result.covered_diphones,
        "diphone_coverage_ratio": result.diphone_coverage_ratio,
        "diacritic_counts": result.diacritic_counts,
        "estimated_minutes": result.estimated_minutes,
    }
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
