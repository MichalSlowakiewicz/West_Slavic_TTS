"""Internal multi-model TTS benchmark comparison (JSON + self-contained HTML report)."""

from __future__ import annotations

import argparse
import base64
import html
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from wstts.config import load_config


@dataclass(frozen=True)
class SystemSpec:
    """Input specification for one evaluated TTS system (or Human GT ceiling)."""

    label: str
    asr_json: Path
    acoustic_json: Path | None = None
    synth_dir: Path | None = None
    is_gt: bool = False


def parse_system_arg(spec: str) -> SystemSpec:
    """Parse CLI `--system 'Label|asr.json|acoustic.json[|synth_dir]'`."""
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid --system spec {spec!r}. "
            "Expected 'Label|asr_json[|acoustic_json[|synth_dir]]'."
        )
    label = parts[0]
    asr_json = Path(parts[1])
    acoustic_json = Path(parts[2]) if len(parts) >= 3 and parts[2] else None
    synth_dir = Path(parts[3]) if len(parts) >= 4 and parts[3] else None
    low = label.lower()
    is_gt = "gt" in low or "human" in low or "ceiling" in low
    return SystemSpec(
        label=label,
        asr_json=asr_json,
        acoustic_json=acoustic_json,
        synth_dir=synth_dir,
        is_gt=is_gt,
    )


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(float(statistics.mean(valid)), 4)


def _summarize_system(spec: SystemSpec, target_diacritics: Sequence[str]) -> dict[str, Any]:
    asr_data = json.loads(spec.asr_json.read_text(encoding="utf-8"))
    ac_data: dict[str, Any] = {}
    if spec.acoustic_json is not None and spec.acoustic_json.is_file():
        ac_data = json.loads(spec.acoustic_json.read_text(encoding="utf-8"))

    # Per-speaker aggregation across ASR and acoustic utterance records
    spk_asr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    utt_asr_map: dict[tuple[str, str], dict[str, Any]] = {}
    for u in asr_data.get("utterances", []):
        spk = str(u.get("speaker", "unknown"))
        uid = str(u.get("utt_id", ""))
        spk_asr[spk].append(u)
        utt_asr_map[(spk, uid)] = u

    spk_ac: dict[str, list[dict[str, Any]]] = defaultdict(list)
    utt_ac_map: dict[tuple[str, str], dict[str, Any]] = {}
    for u in ac_data.get("utterances", []):
        spk = str(u.get("speaker", "unknown"))
        uid = str(u.get("utt_id", ""))
        spk_ac[spk].append(u)
        utt_ac_map[(spk, uid)] = u

    all_speakers = sorted(set(spk_asr) | set(spk_ac))
    per_speaker: dict[str, dict[str, float | int | None]] = {}
    for spk in all_speakers:
        au = spk_asr.get(spk, [])
        cu = spk_ac.get(spk, [])
        per_speaker[spk] = {
            "count": max(len(au), len(cu)),
            "wer_mean": _mean_or_none([x.get("wer") for x in au]),
            "cer_mean": _mean_or_none([x.get("cer") for x in au]),
            "der_mean": _mean_or_none([x.get("diacritic_error_rate") for x in au]),
            "utmos_mean": _mean_or_none([x.get("utmos") for x in cu]),
            "spksim_mean": _mean_or_none([x.get("speaker_similarity") for x in cu]),
        }

    raw_per_dia = asr_data.get("per_diacritic", {}) or {}
    per_diacritic: dict[str, dict[str, Any]] = {}
    for ch in target_diacritics:
        info = raw_per_dia.get(ch.lower()) or raw_per_dia.get(ch) or {}
        per_diacritic[ch] = {
            "ref_count": int(info.get("ref_count", 0)),
            "errors": int(info.get("errors", 0)),
            "error_rate": info.get("error_rate"),
        }

    return {
        "label": spec.label,
        "is_gt": spec.is_gt,
        "utterance_count": int(asr_data.get("utterance_count", 0)),
        "corpus_wer": asr_data.get("corpus_wer"),
        "corpus_cer": asr_data.get("corpus_cer"),
        "corpus_der": asr_data.get("corpus_diacritic_error_rate"),
        "diacritic_ref_total": asr_data.get("diacritic_ref_total"),
        "diacritic_errors": asr_data.get("diacritic_errors"),
        "utmos_mean": (ac_data.get("utmos") or {}).get("mean"),
        "spksim_mean": (ac_data.get("speaker_similarity") or {}).get("mean"),
        "rtf_median": (ac_data.get("rtf") or {}).get("median"),
        "rtf_mean": (ac_data.get("rtf") or {}).get("mean"),
        "per_speaker": per_speaker,
        "per_diacritic": per_diacritic,
        "_utt_asr": utt_asr_map,
        "_utt_ac": utt_ac_map,
        "_synth_dir": spec.synth_dir,
    }


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _encode_wav_data_uri(wav_path: Path) -> str:
    raw = wav_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _find_synth_wav(synth_dir: Path | None, speaker: str, utt_id: str) -> Path | None:
    if synth_dir is None or not synth_dir.is_dir():
        return None
    for candidate in (
        synth_dir / f"{speaker}_{utt_id}.wav",
        synth_dir / f"{utt_id}.wav",
    ):
        if candidate.is_file():
            return candidate
    return None


def _pick_listening_records(
    manifest_records: Sequence[dict[str, Any]],
    systems: Sequence[dict[str, Any]],
    max_samples: int = 12,
) -> list[dict[str, Any]]:
    """Select balanced, informative hold-out utterances (hardest/diacritic-rich + both speakers)."""
    non_gt = [s for s in systems if not s["is_gt"]]
    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in manifest_records:
        by_spk[str(rec["speaker"])].append(rec)

    def _difficulty(rec: dict[str, Any]) -> tuple[float, int, str]:
        key = (str(rec["speaker"]), str(rec["utt_id"]))
        cers = [
            float(s["_utt_asr"][key]["cer"])
            for s in non_gt
            if key in s["_utt_asr"] and s["_utt_asr"][key].get("cer") is not None
        ]
        # Prefer utterances with spread across models or moderate-high CER
        spread = (max(cers) - min(cers)) if len(cers) >= 2 else (cers[0] if cers else 0.0)
        return (spread, len(str(rec.get("text", ""))), str(rec["utt_id"]))

    for spk in by_spk:
        by_spk[spk].sort(key=_difficulty, reverse=True)

    picked: list[dict[str, Any]] = []
    speakers = sorted(by_spk)
    idx = 0
    while len(picked) < max_samples:
        added = False
        for spk in speakers:
            if idx < len(by_spk[spk]) and len(picked) < max_samples:
                picked.append(by_spk[spk][idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def _best_non_gt_value(
    systems: Sequence[dict[str, Any]],
    getter: Any,
    *,
    lower_is_better: bool,
) -> float | None:
    vals = [getter(s) for s in systems if not s["is_gt"] and getter(s) is not None]
    if not vals:
        return None
    return float(min(vals) if lower_is_better else max(vals))


def render_comparison_html(
    *,
    title: str,
    systems: Sequence[dict[str, Any]],
    target_diacritics: Sequence[str],
    listening_records: Sequence[dict[str, Any]] = (),
    prepared_dir: Path | None = None,
    embed_audio: bool = True,
) -> str:
    """Render an internal multi-model HTML comparison report."""
    # 1. Overall table
    overall_metrics: list[tuple[str, Any, bool, Any]] = [
        ("Corpus WER ↓", lambda s: s["corpus_wer"], True, _fmt_pct),
        ("Corpus CER ↓", lambda s: s["corpus_cer"], True, _fmt_pct),
        ("Diacritic Error Rate (DER) ↓", lambda s: s["corpus_der"], True, _fmt_pct),
        ("UTMOS Naturalness (1–5) ↑", lambda s: s["utmos_mean"], False, lambda v: _fmt_num(v, 3)),
        ("WavLM Speaker Similarity ↑", lambda s: s["spksim_mean"], False, lambda v: _fmt_num(v, 4)),
        ("Median RTF (GPU) ↓", lambda s: s["rtf_median"], True, lambda v: _fmt_num(v, 4)),
        ("Mean RTF (GPU) ↓", lambda s: s["rtf_mean"], True, lambda v: _fmt_num(v, 4)),
    ]

    sys_headers = "".join(f"<th>{html.escape(s['label'])}</th>" for s in systems)
    overall_rows: list[str] = []
    for label, getter, lower_better, fmt in overall_metrics:
        best = _best_non_gt_value(systems, getter, lower_is_better=lower_better)
        cells: list[str] = []
        for s in systems:
            v = getter(s)
            cls = "muted" if s["is_gt"] else ""
            if (
                not s["is_gt"]
                and v is not None
                and best is not None
                and abs(float(v) - best) <= 1e-9
            ):
                cls = "best"
            cells.append(f"<td class='{cls}'>{fmt(v)}</td>")
        overall_rows.append(f"<tr><td>{html.escape(label)}</td>{''.join(cells)}</tr>")

    # 2. Per-speaker table
    speakers = sorted({spk for s in systems for spk in s["per_speaker"]})
    spk_rows: list[str] = []
    for spk in speakers:
        for metric_name, key, fmt in (
            ("WER", "wer_mean", _fmt_pct),
            ("CER", "cer_mean", _fmt_pct),
            ("DER", "der_mean", _fmt_pct),
            ("UTMOS", "utmos_mean", lambda v: _fmt_num(v, 3)),
            ("SpkSim", "spksim_mean", lambda v: _fmt_num(v, 4)),
        ):
            cells = []
            for s in systems:
                info = s["per_speaker"].get(spk, {})
                cls = "muted" if s["is_gt"] else ""
                cells.append(f"<td class='{cls}'>{fmt(info.get(key))}</td>")
            spk_rows.append(
                f"<tr><td><code>{html.escape(spk)}</code> · {metric_name}</td>"
                f"{''.join(cells)}</tr>"
            )

    # 3. Per-diacritic matrix
    dia_rows: list[str] = []
    for ch in target_diacritics:
        ref_n = next(
            (
                s["per_diacritic"][ch]["ref_count"]
                for s in systems
                if s["per_diacritic"][ch]["ref_count"] > 0
            ),
            0,
        )
        best_dia = _best_non_gt_value(
            systems,
            lambda s, c=ch: s["per_diacritic"][c]["error_rate"],
            lower_is_better=True,
        )
        cells = []
        for s in systems:
            er = s["per_diacritic"][ch]["error_rate"]
            cls = "muted" if s["is_gt"] else ""
            if (
                not s["is_gt"]
                and er is not None
                and best_dia is not None
                and abs(float(er) - best_dia) <= 1e-9
            ):
                cls = "best"
            cells.append(f"<td class='{cls}'>{_fmt_pct(er)}</td>")
        dia_rows.append(
            f"<tr><td><span class='dia'>{html.escape(ch)}</span></td>"
            f"<td>{ref_n}</td>{''.join(cells)}</tr>"
        )

    # 4. Optional listening section
    listening_html = ""
    if listening_records:
        audio_systems = [s for s in systems if s["_synth_dir"] is not None]
        audio_headers = "".join(f"<th>{html.escape(s['label'])}</th>" for s in audio_systems)
        gt_header = "<th>Ground Truth</th>" if prepared_dir is not None else ""
        l_rows: list[str] = []
        for idx, rec in enumerate(listening_records, start=1):
            spk = str(rec["speaker"])
            uid = str(rec["utt_id"])
            txt = str(rec["text"])
            gt_cell = ""
            if prepared_dir is not None:
                gt_wav = prepared_dir / str(rec["audio_rel_path"])
                if gt_wav.is_file():
                    src = _encode_wav_data_uri(gt_wav) if embed_audio else gt_wav.as_posix()
                    gt_cell = f"<td><audio controls preload='none' src='{src}'></audio></td>"
                else:
                    gt_cell = "<td class='muted'>missing</td>"

            sys_cells: list[str] = []
            for s in audio_systems:
                wav = _find_synth_wav(s["_synth_dir"], spk, uid)
                asr_u = s["_utt_asr"].get((spk, uid), {})
                ac_u = s["_utt_ac"].get((spk, uid), {})
                meta_line = (
                    f"CER={_fmt_pct(asr_u.get('cer'))} · "
                    f"UTMOS={_fmt_num(ac_u.get('utmos'), 2)}"
                )
                hyp = html.escape(str(asr_u.get("hyp_text", "")))
                if wav is not None:
                    src = _encode_wav_data_uri(wav) if embed_audio else wav.as_posix()
                    audio_tag = f"<audio controls preload='none' src='{src}'></audio>"
                else:
                    audio_tag = "<span class='muted'>no wav</span>"
                sys_cells.append(
                    f"<td>{audio_tag}<div class='small'>{meta_line}</div>"
                    f"<div class='hyp'>{hyp}</div></td>"
                )

            l_rows.append(
                f"<tr><td>#{idx}<br><code>{html.escape(spk)}</code><br>"
                f"<small>{html.escape(uid[:10])}</small></td>"
                f"<td class='txt'>{html.escape(txt)}</td>{gt_cell}{''.join(sys_cells)}</tr>"
            )
        n_listen = len(listening_records)
        listening_html = f"""
        <h2>4. Side-by-Side Listening &amp; ASR Diagnostics ({n_listen} Utterances)</h2>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Target Text</th>
              {gt_header}
              {audio_headers}
            </tr>
          </thead>
          <tbody>{"".join(l_rows)}</tbody>
        </table>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      margin: 0; padding: 28px 20px 60px; background: #0f172a; color: #f8fafc;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1360px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 1.7rem; }}
    h2 {{ margin: 28px 0 10px; font-size: 1.15rem; color: #38bdf8; }}
    .note {{
      background: #1e293b; border-left: 4px solid #f59e0b; padding: 12px 16px;
      border-radius: 6px; margin: 14px 0 22px; font-size: 0.9rem; color: #cbd5e1;
    }}
    table {{
      width: 100%; border-collapse: collapse; background: #111827;
      border: 1px solid #334155; font-size: 0.88rem;
    }}
    th, td {{
      padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; vertical-align: top;
    }}
    th {{ background: #1e293b; color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; }}
    .best {{ color: #34d399; font-weight: 700; }}
    .muted {{ color: #94a3b8; }}
    .dia {{
      background: #1e3a5f; color: #7dd3fc; padding: 1px 5px; border-radius: 4px; font-weight: 600;
    }}
    .txt {{ min-width: 220px; }}
    .small {{ font-size: 0.76rem; color: #94a3b8; margin-top: 4px; }}
    .hyp {{ font-size: 0.78rem; color: #e2e8f0; margin-top: 2px; font-style: italic; }}
    audio {{ width: 190px; height: 32px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{html.escape(title)}</h1>
    <div class="note">
      <strong>Internal Benchmark Note (Not for Public README):</strong>
      All systems are evaluated on the exact same frozen hold-out split using the same
      <code>zalozbadev/whisper-large-v3-turbo-hsb-aug-v2</code> ASR model, UTMOS, and
      WavLM speaker encoder. Note that external pre-trained checkpoints from
      <code>Korla/tts-modele</code> (Coqui VITS) may have seen part or all of the 80 test
      sentences during their original training, whereas our F5-TTS v1/v2 splits enforce strict
      zero-leakage hold-out. Green values mark the best non-GT system per row.
    </div>

    <h2>1. Overall Comparison</h2>
    <table>
      <thead><tr><th>Metric</th>{sys_headers}</tr></thead>
      <tbody>{"".join(overall_rows)}</tbody>
    </table>

    <h2>2. Per-Speaker Breakdown (Mean Utterance Metrics)</h2>
    <table>
      <thead><tr><th>Speaker / Metric</th>{sys_headers}</tr></thead>
      <tbody>{"".join(spk_rows)}</tbody>
    </table>

    <h2>3. Per-Diacritic Error Rate Matrix</h2>
    <table>
      <thead><tr><th>Diacritic</th><th>n</th>{sys_headers}</tr></thead>
      <tbody>{"".join(dia_rows)}</tbody>
    </table>

    {listening_html}
  </div>
</body>
</html>
"""


def build_internal_comparison(
    *,
    specs: Sequence[SystemSpec],
    target_diacritics: Sequence[str],
    output_html: Path,
    output_json: Path | None = None,
    title: str = "Internal Upper Sorbian TTS Benchmark (F5-TTS v1/v2 vs. Korla Coqui VITS)",
    manifest_path: Path | None = None,
    prepared_dir: Path | None = None,
    split_name: str = "test",
    max_listening_samples: int = 12,
    embed_audio: bool = True,
) -> dict[str, Any]:
    """Aggregate metrics across multiple evaluated TTS systems and write HTML + JSON reports."""
    if not specs:
        raise ValueError("Provide at least one SystemSpec to compare.")

    summarized = [_summarize_system(spec, target_diacritics) for spec in specs]

    listening_records: list[dict[str, Any]] = []
    if manifest_path is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_recs = manifest.get("splits", {}).get(split_name, [])
        if any(s["_synth_dir"] is not None for s in summarized):
            listening_records = _pick_listening_records(
                split_recs, summarized, max_samples=max_listening_samples
            )

    html_doc = render_comparison_html(
        title=title,
        systems=summarized,
        target_diacritics=target_diacritics,
        listening_records=listening_records,
        prepared_dir=prepared_dir,
        embed_audio=embed_audio,
    )
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_doc, encoding="utf-8")

    # Strip private internal lookup dicts before serializing JSON
    clean_systems = [
        {k: v for k, v in s.items() if not k.startswith("_")}
        for s in summarized
    ]
    payload: dict[str, Any] = {
        "title": title,
        "split": split_name,
        "target_diacritics": list(target_diacritics),
        "systems": clean_systems,
        "output_html": str(output_html),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return payload


def _print_rich_summary(payload: dict[str, Any]) -> None:
    console = Console()
    table = Table(title=payload["title"])
    table.add_column("Metric")
    for s in payload["systems"]:
        table.add_column(s["label"], justify="right")

    rows = [
        ("Corpus WER", lambda s: _fmt_pct(s["corpus_wer"])),
        ("Corpus CER", lambda s: _fmt_pct(s["corpus_cer"])),
        ("Corpus DER", lambda s: _fmt_pct(s["corpus_der"])),
        ("UTMOS", lambda s: _fmt_num(s["utmos_mean"], 3)),
        ("WavLM SpkSim", lambda s: _fmt_num(s["spksim_mean"], 4)),
        ("Median RTF", lambda s: _fmt_num(s["rtf_median"], 4)),
    ]
    for label, fn in rows:
        table.add_row(label, *[fn(s) for s in payload["systems"]])
    console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for internal multi-model benchmark comparison."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Generate an internal side-by-side HTML/JSON comparison across TTS models."
    )
    parser.add_argument("--config", default="configs/hsb_v2_full.yaml")
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        help="Repeatable 'Label|asr_json[|acoustic_json[|synth_dir]]' entry.",
    )
    parser.add_argument("--manifest", default=None, help="Optional splits_manifest.json")
    parser.add_argument("--prepared-dir", default=None, help="Optional prepared dataset dir")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--no-embed-audio", action="store_true")
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-html", default="reports/internal_benchmark.html")
    parser.add_argument("--output-json", default="reports/internal_benchmark.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config(args.config)
    specs = [parse_system_arg(s) for s in args.system]
    payload = build_internal_comparison(
        specs=specs,
        target_diacritics=cfg.text.target_diacritics,
        output_html=Path(args.output_html),
        output_json=Path(args.output_json) if args.output_json else None,
        title=args.title
        or f"Internal Upper Sorbian TTS Benchmark ({args.split} split)",
        manifest_path=Path(args.manifest) if args.manifest else None,
        prepared_dir=Path(args.prepared_dir) if args.prepared_dir else None,
        split_name=args.split,
        max_listening_samples=args.max_samples,
        embed_audio=not args.no_embed_audio,
    )
    _print_rich_summary(payload)
    print(f"Wrote internal benchmark HTML: {args.output_html}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
