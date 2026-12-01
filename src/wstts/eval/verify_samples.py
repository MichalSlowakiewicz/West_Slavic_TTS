"""Round-trip ASR + visual character diff verification for custom demo TTS samples."""

from __future__ import annotations

import base64
import html
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wstts.eval.roundtrip_asr import (
    _align_sequences,
    compute_cer,
    compute_diacritic_error_rate,
    compute_wer,
    normalize_for_asr_eval,
)
from wstts.text import TextNormalizer


@dataclass(frozen=True)
class VerifiedSampleRow:
    """Single synthesized demo clip enriched with round-trip ASR, diff, and acoustic checks."""

    sample_id: str
    label: str
    speaker: str
    intended_text: str
    wav_path: Path
    duration_sec: float
    rtf: float
    asr_primary_text: str
    asr_secondary_text: str | None
    wer: float
    cer: float
    diacritic_error_rate: float | None
    diff_html: str
    verdict: str
    utmos: float | None = None
    speaker_similarity: float | None = None


def render_char_diff_html(ref_norm: str, hyp_norm: str) -> str:
    """Render an aligned HTML character diff between normalized intended text and ASR output."""
    ops = _align_sequences(list(ref_norm), list(hyp_norm))
    chunks: list[str] = []
    for op, r_ch, h_ch in ops:
        if op == "eq" and r_ch is not None:
            chunks.append(f'<span class="diff-ok">{html.escape(r_ch)}</span>')
        elif op == "sub" and r_ch is not None and h_ch is not None:
            chunks.append(
                f'<span class="diff-sub" title="expected {html.escape(r_ch)}, '
                f'heard {html.escape(h_ch)}">'
                f"<del>{html.escape(r_ch)}</del><ins>{html.escape(h_ch)}</ins></span>"
            )
        elif op == "del" and r_ch is not None:
            chunks.append(f'<span class="diff-del"><del>{html.escape(r_ch)}</del></span>')
        elif op == "ins" and h_ch is not None:
            chunks.append(f'<span class="diff-ins"><ins>{html.escape(h_ch)}</ins></span>')
    return "".join(chunks)


def classify_intelligibility(cer: float, diacritic_error_rate: float | None) -> str:
    """Assign an intuitive intelligibility grade based on CER and Diacritic-ER."""
    der = diacritic_error_rate if diacritic_error_rate is not None else 0.0
    if cer <= 0.05 and der <= 0.10:
        return "EXCELLENT"
    if cer <= 0.12 and der <= 0.20:
        return "GOOD"
    if cer <= 0.25:
        return "FAIR"
    return "POOR"


def score_demo_sample(
    *,
    sample_id: str,
    label: str,
    speaker: str,
    intended_text: str,
    wav_path: Path,
    duration_sec: float,
    rtf: float,
    asr_primary_text: str,
    normalizer: TextNormalizer,
    target_diacritics: Sequence[str],
    asr_secondary_text: str | None = None,
    utmos: float | None = None,
    speaker_similarity: float | None = None,
) -> VerifiedSampleRow:
    """Compute WER, CER, Diacritic-ER, visual character diff, and verdict for one demo sample."""
    ref_norm = normalize_for_asr_eval(intended_text, normalizer)
    hyp_norm = normalize_for_asr_eval(asr_primary_text, normalizer)
    wer, _, _ = compute_wer(ref_norm, hyp_norm)
    cer, _, _ = compute_cer(ref_norm, hyp_norm)
    der_info = compute_diacritic_error_rate(ref_norm, hyp_norm, target_diacritics)
    diff_html = render_char_diff_html(ref_norm, hyp_norm)
    verdict = classify_intelligibility(cer, der_info.error_rate)

    return VerifiedSampleRow(
        sample_id=sample_id,
        label=label,
        speaker=speaker,
        intended_text=intended_text,
        wav_path=wav_path,
        duration_sec=duration_sec,
        rtf=rtf,
        asr_primary_text=asr_primary_text,
        asr_secondary_text=asr_secondary_text,
        wer=round(wer, 4),
        cer=round(cer, 4),
        diacritic_error_rate=der_info.error_rate,
        diff_html=diff_html,
        verdict=verdict,
        utmos=utmos,
        speaker_similarity=speaker_similarity,
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def render_verified_demo_html(
    title: str,
    rows: Sequence[VerifiedSampleRow],
    primary_asr_id: str,
    secondary_asr_id: str | None = None,
    embed_audio: bool = True,
) -> str:
    """Render a self-contained HTML verification report with audio, visual diffs, and verdicts."""
    cards: list[str] = []
    for row in rows:
        if embed_audio and row.wav_path.is_file():
            b64 = base64.b64encode(row.wav_path.read_bytes()).decode("ascii")
            src = f"data:audio/wav;base64,{b64}"
        else:
            src = row.wav_path.name

        badge_cls = f"badge-{row.verdict.lower()}"
        sec_block = ""
        if row.asr_secondary_text is not None:
            sec_label = html.escape(secondary_asr_id or "Secondary ASR")
            sec_block = (
                f'<div class="field"><span class="lbl">ASR #2 ({sec_label}):</span> '
                f"{html.escape(row.asr_secondary_text)}</div>"
            )

        cards.append(
            f"""
            <div class="card">
              <div class="card-head">
                <div>
                  <b>{html.escape(row.label)}</b> · speaker:
                  <code>{html.escape(row.speaker)}</code> ·
                  {row.duration_sec:.2f}s · RTF={row.rtf:.3f}
                </div>
                <span class="badge {badge_cls}">{html.escape(row.verdict)}</span>
              </div>
              <audio controls src="{src}"></audio>
              <div class="field">
                <span class="lbl">Intended text:</span> {html.escape(row.intended_text)}
              </div>
              <div class="field">
                <span class="lbl">Whisper HSB ({html.escape(primary_asr_id)}):</span>
                {html.escape(row.asr_primary_text)}
              </div>
              {sec_block}
              <div class="field">
                <span class="lbl">Aligned char diff:</span>
                <span class="diff-box">{row.diff_html}</span>
              </div>
              <div class="metrics">
                <span><b>WER:</b> {_fmt_pct(row.wer)}</span>
                <span><b>CER:</b> {_fmt_pct(row.cer)}</span>
                <span><b>Diacritic-ER:</b> {_fmt_pct(row.diacritic_error_rate)}</span>
                <span><b>UTMOS:</b> {_fmt_num(row.utmos, 2)}</span>
                <span><b>Speaker Sim:</b> {_fmt_num(row.speaker_similarity, 3)}</span>
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1120;
      color: #f8fafc;
      margin: 0;
      padding: 28px 18px;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 1.5rem; }}
    .sub {{ color: #94a3b8; font-size: 0.88rem; margin-bottom: 20px; }}
    .card {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 16px 18px;
      margin-bottom: 16px;
    }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      color: #cbd5e1;
      font-size: 0.9rem;
    }}
    audio {{ width: 100%; margin-bottom: 10px; }}
    .field {{ margin: 6px 0; font-size: 0.92rem; }}
    .lbl {{ color: #94a3b8; font-weight: 600; margin-right: 6px; }}
    .metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid #334155;
      font-size: 0.84rem;
      color: #cbd5e1;
    }}
    .badge {{
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .badge-excellent {{ background: #064e3b; color: #34d399; }}
    .badge-good {{ background: #1e3a8a; color: #60a5fa; }}
    .badge-fair {{ background: #78350f; color: #fbbf24; }}
    .badge-poor {{ background: #7f1d1d; color: #f87171; }}
    .diff-box {{ font-family: ui-monospace, Consolas, monospace; }}
    .diff-ok {{ color: #86efac; }}
    .diff-sub del, .diff-del del {{ color: #fca5a5; text-decoration: line-through; }}
    .diff-sub ins, .diff-ins ins {{ color: #fde047; text-decoration: none; font-weight: 700; }}
    code {{ color: #38bdf8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{html.escape(title)}</h1>
    <div class="sub">
      Round-trip ASR intelligibility check · Primary ASR:
      <code>{html.escape(primary_asr_id)}</code>
    </div>
    {"".join(cards)}
  </div>
</body>
</html>
"""


def verified_rows_to_json_dict(
    rows: Sequence[VerifiedSampleRow],
    primary_asr_id: str,
    secondary_asr_id: str | None = None,
) -> dict[str, Any]:
    """Serialize verified sample rows into a compact JSON-ready dictionary."""
    return {
        "primary_asr_model": primary_asr_id,
        "secondary_asr_model": secondary_asr_id,
        "sample_count": len(rows),
        "mean_wer": round(sum(r.wer for r in rows) / len(rows), 4) if rows else 0.0,
        "mean_cer": round(sum(r.cer for r in rows) / len(rows), 4) if rows else 0.0,
        "samples": [
            {
                "sample_id": r.sample_id,
                "label": r.label,
                "speaker": r.speaker,
                "intended_text": r.intended_text,
                "asr_primary_text": r.asr_primary_text,
                "asr_secondary_text": r.asr_secondary_text,
                "wer": r.wer,
                "cer": r.cer,
                "diacritic_error_rate": r.diacritic_error_rate,
                "utmos": r.utmos,
                "speaker_similarity": r.speaker_similarity,
                "duration_sec": r.duration_sec,
                "rtf": r.rtf,
                "verdict": r.verdict,
            }
            for r in rows
        ],
    }
