"""Generate a self-contained static HTML A/B listening report for TTS evaluation."""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wstts.config import ExperimentConfig, load_config


@dataclass(frozen=True)
class ABReportRow:
    """Single A/B comparison row combining GT audio, synthesized audio, ASR, and metrics."""

    utt_id: str
    speaker: str
    target_text: str
    gt_audio_path: Path
    synth_audio_path: Path
    asr_transcript: str
    wer: float | None = None
    cer: float | None = None
    diacritic_error_rate: float | None = None
    utmos: float | None = None
    speaker_similarity: float | None = None
    rtf: float | None = None


def _encode_audio_src(audio_path: Path, report_dir: Path, embed_audio: bool) -> str:
    if embed_audio and audio_path.is_file():
        encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        return f"data:audio/wav;base64,{encoded}"
    rel = os.path.relpath(audio_path.resolve(), report_dir.resolve())
    return rel.replace("\\", "/")


def _highlight_diacritics(text: str, diacritics: Sequence[str]) -> str:
    target = {ch for d in diacritics for ch in (d.lower(), d.upper())}
    parts: list[str] = []
    for ch in text:
        escaped = html.escape(ch)
        if ch in target:
            parts.append(f'<span class="dia">{escaped}</span>')
        else:
            parts.append(escaped)
    return "".join(parts)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def render_ab_report_html(
    title: str,
    rows: Sequence[ABReportRow],
    report_dir: Path,
    target_diacritics: Sequence[str] = (),
    asr_summary: dict[str, Any] | None = None,
    acoustic_summary: dict[str, Any] | None = None,
    embed_audio: bool = True,
) -> str:
    """Render a standalone HTML A/B report page with audio players and metrics."""
    corpus_wer = asr_summary.get("corpus_wer") if asr_summary else None
    corpus_cer = asr_summary.get("corpus_cer") if asr_summary else None
    corpus_der = asr_summary.get("corpus_diacritic_error_rate") if asr_summary else None
    asr_model = asr_summary.get("asr_model_id", "—") if asr_summary else "—"

    mean_utmos = (acoustic_summary or {}).get("utmos", {}).get("mean")
    mean_spk = (acoustic_summary or {}).get("speaker_similarity", {}).get("mean")
    mean_rtf = (acoustic_summary or {}).get("rtf", {}).get("mean")

    dia_chips = ""
    if asr_summary and isinstance(asr_summary.get("per_diacritic"), dict):
        chip_items: list[str] = []
        for ch, stats in asr_summary["per_diacritic"].items():
            ref_cnt = stats.get("ref_count", 0)
            err_rate = stats.get("error_rate")
            chip_items.append(
                f'<span class="chip"><b>{html.escape(str(ch))}</b>: '
                f"{_fmt_pct(err_rate)} (n={ref_cnt})</span>"
            )
        dia_chips = (
            '<div class="diacritics-bar"><strong>Diacritic Error Rate (per char):</strong> '
            + " ".join(chip_items)
            + "</div>"
        )

    table_rows: list[str] = []
    for idx, row in enumerate(rows, start=1):
        gt_src = _encode_audio_src(row.gt_audio_path, report_dir, embed_audio=embed_audio)
        synth_src = _encode_audio_src(row.synth_audio_path, report_dir, embed_audio=embed_audio)
        text_html = _highlight_diacritics(row.target_text, target_diacritics)
        asr_html = html.escape(row.asr_transcript or "—")

        metrics_html = (
            f"<div><b>WER:</b> {_fmt_pct(row.wer)}</div>"
            f"<div><b>CER:</b> {_fmt_pct(row.cer)}</div>"
            f"<div><b>DER:</b> {_fmt_pct(row.diacritic_error_rate)}</div>"
            f"<div><b>UTMOS:</b> {_fmt_num(row.utmos, 2)}</div>"
            f"<div><b>SpkSim:</b> {_fmt_num(row.speaker_similarity, 3)}</div>"
            f"<div><b>RTF:</b> {_fmt_num(row.rtf, 3)}</div>"
        )
        spk_esc = html.escape(row.speaker)
        uid_esc = html.escape(row.utt_id)
        table_rows.append(
            f"""
            <tr>
              <td class="id-col">#{idx}<br><code>{spk_esc}</code><br><small>{uid_esc}</small></td>
              <td class="text-col">{text_html}</td>
              <td class="audio-col"><audio controls preload="none" src="{gt_src}"></audio></td>
              <td class="audio-col"><audio controls preload="none" src="{synth_src}"></audio></td>
              <td class="asr-col">{asr_html}</td>
              <td class="metrics-col">{metrics_html}</td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --dia-bg: #1e3a5f;
    }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.6rem; }}
    .subtitle {{ color: var(--muted); margin-bottom: 18px; font-size: 0.92rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
    .kpi-value {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); margin-top: 4px; }}
    .diacritics-bar {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 18px;
      font-size: 0.88rem;
    }}
    .chip {{
      display: inline-block;
      background: var(--dia-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 2px 8px;
      margin: 3px 4px 3px 0;
    }}
    .dia {{
      background: var(--dia-bg);
      color: #7dd3fc;
      padding: 0 2px;
      border-radius: 3px;
      font-weight: 600;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      text-align: left;
    }}
    th {{ background: #0b1220; color: var(--muted); font-size: 0.8rem; text-transform: uppercase; }}
    audio {{ width: 220px; height: 34px; }}
    .id-col {{ width: 110px; color: var(--muted); }}
    .metrics-col {{ width: 140px; font-size: 0.82rem; white-space: nowrap; }}
    code {{ color: var(--accent); }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">
    Samples shown: {len(rows)} | Round-Trip ASR: <code>{html.escape(str(asr_model))}</code>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Corpus WER</div>
      <div class="kpi-value">{_fmt_pct(corpus_wer)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Corpus CER</div>
      <div class="kpi-value">{_fmt_pct(corpus_cer)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Diacritic ER</div>
      <div class="kpi-value">{_fmt_pct(corpus_der)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Mean UTMOS</div>
      <div class="kpi-value">{_fmt_num(mean_utmos, 2)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Speaker Sim</div>
      <div class="kpi-value">{_fmt_num(mean_spk, 3)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Mean RTF</div>
      <div class="kpi-value">{_fmt_num(mean_rtf, 3)}</div>
    </div>
  </div>

  {dia_chips}

  <table>
    <thead>
      <tr>
        <th>ID / Speaker</th>
        <th>Tekst docelowy</th>
        <th>Oryginał (Ground Truth)</th>
        <th>Nasz F5-TTS</th>
        <th>Transkrypcja Round-Trip Whispera</th>
        <th>WER / UTMOS / Metryki</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>
</body>
</html>
"""


def build_ab_report_from_files(
    cfg: ExperimentConfig,
    manifest_path: str | Path,
    prepared_dir: str | Path,
    synth_dir: str | Path,
    output_html: str | Path,
    asr_json_path: str | Path | None = None,
    acoustic_json_path: str | Path | None = None,
    split_name: str = "test",
    max_samples: int | None = None,
    embed_audio: bool = True,
) -> Path:
    """Assemble an A/B HTML listening report from manifest, audio dirs, and eval JSONs."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split_records = manifest["splits"][split_name]
    prep_root = Path(prepared_dir)
    synth_root = Path(synth_dir)

    asr_summary = (
        json.loads(Path(asr_json_path).read_text(encoding="utf-8"))
        if asr_json_path is not None and Path(asr_json_path).is_file()
        else None
    )
    acoustic_summary = (
        json.loads(Path(acoustic_json_path).read_text(encoding="utf-8"))
        if acoustic_json_path is not None and Path(acoustic_json_path).is_file()
        else None
    )

    asr_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if asr_summary:
        for item in asr_summary.get("utterances", []):
            asr_by_key[(item.get("speaker", ""), item.get("utt_id", ""))] = item

    ac_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if acoustic_summary:
        for item in acoustic_summary.get("utterances", []):
            ac_by_key[(item.get("speaker", ""), item.get("utt_id", ""))] = item

    limit = max_samples or cfg.eval.ab_report_samples
    rows: list[ABReportRow] = []

    for rec in split_records:
        if len(rows) >= limit:
            break
        speaker = rec["speaker"]
        utt_id = rec["utt_id"]
        gt_wav = prep_root / rec["audio_rel_path"]
        candidates = [
            synth_root / f"{speaker}_{utt_id}.wav",
            synth_root / f"{utt_id}.wav",
            synth_root / Path(rec["audio_rel_path"]).name,
        ]
        synth_wav = next((p for p in candidates if p.is_file()), None)
        if synth_wav is None or not gt_wav.is_file():
            continue

        asr_item = asr_by_key.get((speaker, utt_id), {})
        ac_item = ac_by_key.get((speaker, utt_id), {})
        rows.append(
            ABReportRow(
                utt_id=utt_id,
                speaker=speaker,
                target_text=rec["text"],
                gt_audio_path=gt_wav,
                synth_audio_path=synth_wav,
                asr_transcript=str(asr_item.get("hyp_text", "")),
                wer=asr_item.get("wer"),
                cer=asr_item.get("cer"),
                diacritic_error_rate=asr_item.get("diacritic_error_rate"),
                utmos=ac_item.get("utmos"),
                speaker_similarity=ac_item.get("speaker_similarity"),
                rtf=ac_item.get("rtf"),
            )
        )

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_ab_report_html(
        title=f"A/B TTS Evaluation Report — {cfg.experiment_name} ({cfg.text.language})",
        rows=rows,
        report_dir=out_path.parent,
        target_diacritics=cfg.text.target_diacritics,
        asr_summary=asr_summary,
        acoustic_summary=acoustic_summary,
        embed_audio=embed_audio,
    )
    out_path.write_text(html_content, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building the static HTML A/B listening report."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Build a static HTML A/B listening report.")
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--manifest", required=True, help="Path to splits_manifest.json")
    parser.add_argument("--prepared-dir", required=True, help="Prepared dataset dir with GT WAVs")
    parser.add_argument("--synth-dir", required=True, help="Directory with synthesized WAV clips")
    parser.add_argument("--asr-json", default=None, help="Optional roundtrip_asr JSON path")
    parser.add_argument("--acoustic-json", default=None, help="Optional acoustic_metrics JSON path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-embed-audio", action="store_true", help="Link WAVs relatively")
    parser.add_argument("--output", default="reports/ab_report.html")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path = build_ab_report_from_files(
        cfg=cfg,
        manifest_path=args.manifest,
        prepared_dir=args.prepared_dir,
        synth_dir=args.synth_dir,
        output_html=args.output,
        asr_json_path=args.asr_json,
        acoustic_json_path=args.acoustic_json,
        split_name=args.split,
        max_samples=args.max_samples,
        embed_audio=not args.no_embed_audio,
    )
    print(f"Generated A/B HTML report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
