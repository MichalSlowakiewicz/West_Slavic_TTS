"""Export a lightweight GitHub Pages A/B showcase (`docs/index.html`) for portfolio presentation."""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wstts.config import ExperimentConfig, load_config


@dataclass(frozen=True)
class ShowcaseSample:
    """Single 3-way listening sample (Ground Truth vs Base F5-TTS vs Fine-tuned HSB)."""

    utt_id: str
    speaker: str
    text: str
    gt_rel_src: str | None
    base_rel_src: str | None
    ft_rel_src: str | None
    base_wer: float | None = None
    ft_wer: float | None = None
    base_der: float | None = None
    ft_der: float | None = None


def select_representative_test_samples(
    test_records: Sequence[dict[str, Any]],
    target_diacritics: Sequence[str],
    count: int = 8,
) -> list[dict[str, Any]]:
    """Select `count` diacritic-rich, speaker-balanced hold-out test utterances."""
    if not test_records or count <= 0:
        return []

    dia_set = {d.lower() for d in target_diacritics}

    def _richness(rec: dict[str, Any]) -> tuple[int, int, float, str]:
        low = str(rec.get("text", "")).lower()
        unique_dias = len({ch for ch in low if ch in dia_set})
        total_dias = sum(1 for ch in low if ch in dia_set)
        dur = float(rec.get("duration_sec", 5.0))
        return (-unique_dias, -total_dias, abs(dur - 5.5), str(rec.get("utt_id", "")))

    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for rec in test_records:
        by_speaker.setdefault(str(rec["speaker"]), []).append(rec)
    for spk in by_speaker:
        by_speaker[spk].sort(key=_richness)

    speakers = sorted(by_speaker)
    chosen: list[dict[str, Any]] = []
    cursors = {spk: 0 for spk in speakers}

    while len(chosen) < count:
        progressed = False
        for spk in speakers:
            if len(chosen) >= count:
                break
            idx = cursors[spk]
            if idx < len(by_speaker[spk]):
                chosen.append(by_speaker[spk][idx])
                cursors[spk] = idx + 1
                progressed = True
        if not progressed:
            break
    return chosen


def _highlight_diacritics(text: str, diacritics: Sequence[str]) -> str:
    target = {ch for d in diacritics for ch in (d.lower(), d.upper())}
    out: list[str] = []
    for ch in text:
        esc = html.escape(ch)
        out.append(f'<span class="dia">{esc}</span>' if ch in target else esc)
    return "".join(out)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "Pending"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "Pending"


def _audio_cell(src: str | None, empty_label: str) -> str:
    if src:
        return f'<audio controls preload="none" src="{html.escape(src)}"></audio>'
    return f'<span class="pending-pill">{html.escape(empty_label)}</span>'


def render_pages_html(
    title: str,
    subtitle: str,
    samples: Sequence[ShowcaseSample],
    target_diacritics: Sequence[str],
    base_metrics: dict[str, float | None] | None = None,
    ft_metrics: dict[str, float | None] | None = None,
    gt_metrics: dict[str, float | None] | None = None,
    v1_metrics: dict[str, float | None] | None = None,
    per_diacritic_rows: Sequence[dict[str, Any]] = (),
    preliminary_notice: bool = True,
    ft_label: str = "Fine-tuned HSB v2",
) -> str:
    """Render a self-contained responsive HTML page for GitHub Pages (`docs/index.html`)."""
    bm = base_metrics or {}
    v1m = v1_metrics or {}
    fm = ft_metrics or {}
    gm = gt_metrics or {}
    has_v1 = bool(v1_metrics) and any(v is not None for v in v1m.values())

    banner_html = ""
    if preliminary_notice:
        banner_html = """
        <div class="notice">
          <div class="notice-title">
            PRELIMINARY / PENDING RESULTS (v1 Pilot — Work in Progress)
          </div>
          <p>
            The metrics and audio samples below come from the initial Upper Sorbian fine-tuning
            pilot (v1, 3,750 steps, <code>lr=1e-5</code>, ~1.25 h of speech) and are currently
            being refined for v2. Automated diagnostics identified three concrete limitations
            being addressed next:
          </p>
          <ul>
            <li><strong>EMA weight lag (<code>beta=0.9999</code>):</strong> after 3,750 steps,
              ~69% of <code>ema_model</code> still reflects the base checkpoint; v1 results
              therefore use raw weights (<code>--no-ema</code>).</li>
            <li><strong>Pinyin tone collision (<code>ě, ó, ń</code>):</strong> these three
              characters already existed in <code>F5TTS_v1_Base</code> as Mandarin Pinyin tones
              and adapted slowly at <code>lr=1e-5</code> (28.6–66.7% error, vs. 2.6–15.8% for
              the other diacritics). v2 force-reinitializes all target diacritics from Latin
              base embeddings (<code>e, o, n, ...</code>).</li>
            <li><strong>Speaker imbalance:</strong> <code>cyril</code> has 119 training clips
              vs. 714 for <code>korla</code>, contributing to slightly higher CER/DER for
              Cyril.</li>
          </ul>
        </div>
        """

    kpi_html = ""
    if not preliminary_notice and fm.get("wer") is not None:
        v1_wer_note = (
            f"v1: {_fmt_pct(v1m.get('wer'))} · Base: {_fmt_pct(bm.get('wer'))}"
            if has_v1
            else f"Base: {_fmt_pct(bm.get('wer'))}"
        )
        v1_cer_note = (
            f"v1: {_fmt_pct(v1m.get('cer'))} · Base: {_fmt_pct(bm.get('cer'))}"
            if has_v1
            else f"Base: {_fmt_pct(bm.get('cer'))}"
        )
        v1_der_note = (
            f"v1: {_fmt_pct(v1m.get('der'))} · Base: {_fmt_pct(bm.get('der'))}"
            if has_v1
            else f"Base: {_fmt_pct(bm.get('der'))}"
        )
        gt_utmos_note = (
            f"Human GT: {_fmt_num(gm.get('utmos'), 2)} · "
            f"WavLM: {_fmt_num(fm.get('speaker_similarity'), 3)}"
        )
        kpi_html = f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Corpus WER ↓</div>
            <div class="kpi-value">{_fmt_pct(fm.get("wer"))}</div>
            <div class="kpi-sub">{v1_wer_note}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Corpus CER ↓</div>
            <div class="kpi-value">{_fmt_pct(fm.get("cer"))}</div>
            <div class="kpi-sub">{v1_cer_note}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Diacritic Error Rate ↓</div>
            <div class="kpi-value">{_fmt_pct(fm.get("der"))}</div>
            <div class="kpi-sub">{v1_der_note}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">UTMOS Naturalness ↑</div>
            <div class="kpi-value">{_fmt_num(fm.get("utmos"), 2)}</div>
            <div class="kpi-sub">{gt_utmos_note}</div>
          </div>
        </div>
        """

    metric_specs = [
        ("Corpus WER (Whisper HSB) ↓", "wer", _fmt_pct),
        ("Corpus CER (Whisper HSB) ↓", "cer", _fmt_pct),
        ("Diacritic Error Rate (10 chars, n=444) ↓", "der", _fmt_pct),
        ("UTMOS Naturalness (1–5) ↑", "utmos", lambda v: _fmt_num(v, 2)),
        ("Speaker Similarity (WavLM) ↑", "speaker_similarity", lambda v: _fmt_num(v, 3)),
        ("Real-Time Factor (median, L4) ↓", "rtf", lambda v: _fmt_num(v, 3)),
    ]
    metrics_rows_html: list[str] = []
    for label, key, fmt in metric_specs:
        base_v = fmt(bm.get(key))
        ft_v = fmt(fm.get(key))
        gt_v = "—" if key == "rtf" else fmt(gm.get(key))
        if has_v1:
            v1_v = fmt(v1m.get(key))
            metrics_rows_html.append(
                f"<tr><td>{html.escape(label)}</td><td class='num'>{base_v}</td>"
                f"<td class='num'>{v1_v}</td><td class='num hi'>{ft_v}</td>"
                f"<td class='num muted'>{gt_v}</td></tr>"
            )
        else:
            metrics_rows_html.append(
                f"<tr><td>{html.escape(label)}</td><td class='num'>{base_v}</td>"
                f"<td class='num hi'>{ft_v}</td><td class='num muted'>{gt_v}</td></tr>"
            )
    metrics_tbody = "".join(metrics_rows_html)
    v1_metric_th = "<th>Fine-tuned HSB v1 (1.25 h)</th>" if has_v1 else ""

    diacritic_section = ""
    if per_diacritic_rows:
        has_v1_dia = any(r.get("v1_er") is not None for r in per_diacritic_rows)
        dia_rows_list: list[str] = []
        for r in per_diacritic_rows:
            v1_td = f"<td class='num'>{_fmt_pct(r.get('v1_er'))}</td>" if has_v1_dia else ""
            dia_rows_list.append(
                f"<tr><td><span class='dia'>{html.escape(str(r['char']))}</span></td>"
                f"<td class='num'>{r['ref_count']}</td>"
                f"<td class='num'>{_fmt_pct(r.get('base_er'))}</td>"
                f"{v1_td}"
                f"<td class='num hi'>{_fmt_pct(r.get('ft_er'))}</td>"
                f"<td class='num muted'>{_fmt_pct(r.get('gt_er'))}</td></tr>"
            )
        v1_dia_th = "<th>HSB v1 (1.25 h)</th>" if has_v1_dia else ""
        diacritic_section = f"""
        <h2>2. Per-Diacritic Error Rate Breakdown (Hold-Out Test)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Diacritic</th>
                <th>Occurrences (n)</th>
                <th>Base F5-TTS (0 steps)</th>
                {v1_dia_th}
                <th>{html.escape(ft_label)}</th>
                <th>Human GT Ceiling</th>
              </tr>
            </thead>
            <tbody>{"".join(dia_rows_list)}</tbody>
          </table>
        </div>
        """

    sample_rows: list[str] = []
    for idx, sample in enumerate(samples, start=1):
        spk_esc = html.escape(sample.speaker)
        uid_esc = html.escape(sample.utt_id[:12])
        txt_html = _highlight_diacritics(sample.text, target_diacritics)
        sample_rows.append(
            f"""
            <tr>
              <td class="id-col">#{idx}<br><code>{spk_esc}</code><br><small>{uid_esc}</small></td>
              <td class="text-col">{txt_html}</td>
              <td>{_audio_cell(sample.gt_rel_src, "GT audio (pending)")}</td>
              <td>{_audio_cell(sample.base_rel_src, "Base F5-TTS (pending)")}</td>
              <td>{_audio_cell(sample.ft_rel_src, "Fine-tuned HSB (pending)")}</td>
            </tr>
            """
        )

    sec_num = "3" if per_diacritic_rows else "2"
    notes_html = ""
    if not preliminary_notice:
        notes_html = """
        <section class="notes-card">
          <h3>Key Engineering Findings (v1 to v2)</h3>
          <ul>
            <li><strong>Pinyin tone embedding collision resolved:</strong> In
              <code>F5TTS_v1_Base</code>, lowercase <code>ě</code>, <code>ó</code>, and
              <code>ń</code> were pretrained as Mandarin Pinyin tones and lagged behind other
              diacritics in v1 (28.6%–66.7% error). Force-reinitializing all target diacritics
              from Latin phonetic bases (<code>e, o, n, ...</code>) reduced their error rates by
              4x–5x (<code>ě</code> 5.5%, <code>ó</code> 8.1%, <code>ń</code> 16.7%).</li>
            <li><strong>Leak-free dataset expansion:</strong> Silero-VAD segmentation paired
              with <code>whisper-large-v3-turbo-hsb-aug-v2</code> verification (CER &le; 0.08)
              and strict anti-leakage deduplication expanded training data from 1.25 h to 2.82 h
              (growing <code>cyril</code> 4.5x) while keeping the 50 validation and 80 test
              utterances frozen 1:1.</li>
            <li><strong>Evaluation rigor:</strong> The 0-step baseline reaches UTMOS 3.77 and
              speaker similarity 0.947 despite producing unintelligible speech (WER 110.1%),
              demonstrating why target-language round-trip ASR and a human GT ceiling are
              required alongside acoustic metrics.</li>
          </ul>
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #090e1a;
      --surface: #0f172a;
      --card: #162033;
      --border: #243247;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --good: #34d399;
      --dia-bg: rgba(56, 189, 248, 0.14);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 40px 20px 72px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background: radial-gradient(circle at top, #111c33 0%, var(--bg) 52%);
      color: var(--text);
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 22px;
      margin-bottom: 26px;
    }}
    .eyebrow {{
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 8px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 2rem;
      letter-spacing: -0.025em;
      font-weight: 700;
    }}
    h2 {{
      margin: 36px 0 14px;
      font-size: 1.15rem;
      font-weight: 600;
      color: var(--text);
      letter-spacing: -0.01em;
    }}
    .subtitle {{ color: var(--muted); margin: 0; font-size: 0.94rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 0 0 28px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
    }}
    .kpi-label {{
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 1.7rem;
      font-weight: 700;
      color: var(--good);
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
    }}
    .kpi-sub {{
      margin-top: 6px;
      font-size: 0.8rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    .notice {{
      background: #451a03;
      border: 1px solid #d97706;
      border-radius: 12px;
      padding: 16px 20px;
      margin-bottom: 24px;
      font-size: 0.92rem;
    }}
    .notice-title {{
      font-size: 1.02rem;
      font-weight: 700;
      color: #fcd34d;
      margin-bottom: 8px;
      letter-spacing: 0.02em;
    }}
    .notice p {{ margin: 0 0 8px; }}
    .notice ul {{ margin: 6px 0 0; padding-left: 20px; }}
    .notice li {{ margin-bottom: 4px; }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--surface);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: middle;
    }}
    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: rgba(255, 255, 255, 0.02); }}
    th {{
      background: var(--card);
      color: var(--muted);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
    }}
    .num {{ font-variant-numeric: tabular-nums; }}
    .hi {{ color: var(--good); font-weight: 700; }}
    .muted {{ color: var(--muted); }}
    .dia {{
      background: var(--dia-bg);
      color: #7dd3fc;
      padding: 1px 4px;
      border-radius: 4px;
      font-weight: 600;
    }}
    .id-col {{ width: 112px; color: var(--muted); vertical-align: top; }}
    .text-col {{ min-width: 250px; vertical-align: top; }}
    audio {{ width: 205px; height: 34px; }}
    .pending-pill {{
      display: inline-block;
      font-size: 0.78rem;
      color: var(--muted);
      border: 1px dashed var(--border);
      border-radius: 6px;
      padding: 5px 10px;
    }}
    .notes-card {{
      margin-top: 32px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 24px;
      font-size: 0.92rem;
    }}
    .notes-card h3 {{
      margin: 0 0 10px;
      font-size: 1rem;
      color: var(--accent);
    }}
    .notes-card ul {{ margin: 0; padding-left: 20px; color: #cbd5e1; }}
    .notes-card li {{ margin-bottom: 8px; }}
    .notes-card li:last-child {{ margin-bottom: 0; }}
    code {{
      color: #7dd3fc;
      background: rgba(56, 189, 248, 0.08);
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.86em;
    }}
    footer {{
      margin-top: 44px;
      padding-top: 20px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="eyebrow">Low-Resource Speech Synthesis · Upper Sorbian (hsb)</div>
      <h1>{html.escape(title)}</h1>
      <p class="subtitle">{html.escape(subtitle)}</p>
    </header>
    {banner_html}
    {kpi_html}

    <h2>1. Quantitative Hold-Out Results (80 Strict Hold-Out Test Sentences)</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th>Baseline: F5TTS_v1_Base (0 steps)</th>
            {v1_metric_th}
            <th>{html.escape(ft_label)}</th>
            <th>Human GT (ASR Ceiling)</th>
          </tr>
        </thead>
        <tbody>
          {metrics_tbody}
        </tbody>
      </table>
    </div>

    {diacritic_section}

    <h2>
      {sec_num}. Hold-Out Audio Samples (Ground Truth vs. Baseline vs. {html.escape(ft_label)})
    </h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Speaker / ID</th>
            <th>Upper Sorbian Target Text</th>
            <th>Ground Truth</th>
            <th>Base F5-TTS (0 steps)</th>
            <th>{html.escape(ft_label)}</th>
          </tr>
        </thead>
        <tbody>
          {"".join(sample_rows)}
        </tbody>
      </table>
    </div>

    {notes_html}

    <footer>
      West-Slavic TTS Pipeline (Upper Sorbian F5-TTS)
      · Audio: 24 kHz mono PCM_16 · Vocoder: Vocos
    </footer>
  </div>
</body>
</html>
"""


def _extract_summary_metrics(
    asr_path: Path | None,
    acoustic_path: Path | None,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "wer": None,
        "cer": None,
        "der": None,
        "utmos": None,
        "speaker_similarity": None,
        "rtf": None,
    }
    if asr_path is not None and asr_path.is_file():
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
        out["wer"] = asr.get("corpus_wer")
        out["cer"] = asr.get("corpus_cer")
        out["der"] = asr.get("corpus_diacritic_error_rate")
    if acoustic_path is not None and acoustic_path.is_file():
        ac = json.loads(acoustic_path.read_text(encoding="utf-8"))
        out["utmos"] = ac.get("utmos", {}).get("mean")
        out["speaker_similarity"] = ac.get("speaker_similarity", {}).get("mean")
        out["rtf"] = ac.get("rtf", {}).get("median") or ac.get("rtf", {}).get("mean")
    return out


def _extract_per_diacritic_table(
    diacritics: Sequence[str],
    base_asr: Path | None,
    ft_asr: Path | None,
    gt_asr: Path | None,
    v1_asr: Path | None = None,
) -> list[dict[str, Any]]:
    def _load(p: Path | None) -> dict[str, Any]:
        if p is not None and p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            return dict(raw.get("per_diacritic", {}))
        return {}

    b_map = _load(base_asr)
    v1_map = _load(v1_asr)
    f_map = _load(ft_asr)
    g_map = _load(gt_asr)
    if not b_map and not f_map:
        return []

    rows: list[dict[str, Any]] = []
    for ch in diacritics:
        dl = ch.lower()
        ref_n = int((f_map.get(dl) or b_map.get(dl) or {}).get("ref_count", 0))
        rows.append(
            {
                "char": dl,
                "ref_count": ref_n,
                "base_er": b_map.get(dl, {}).get("error_rate"),
                "v1_er": v1_map.get(dl, {}).get("error_rate"),
                "ft_er": f_map.get(dl, {}).get("error_rate"),
                "gt_er": g_map.get(dl, {}).get("error_rate"),
            }
        )
    return rows


def _find_wav(root: Path | None, speaker: str, utt_id: str, rel_hint: str) -> Path | None:
    if root is None or not root.is_dir():
        return None
    for candidate in (
        root / f"{speaker}_{utt_id}.wav",
        root / f"{utt_id}.wav",
        root / rel_hint,
        root / Path(rel_hint).name,
    ):
        if candidate.is_file():
            return candidate
    return None


def export_github_pages(
    cfg: ExperimentConfig,
    output_dir: str | Path = "docs",
    manifest_path: str | Path | None = None,
    prepared_dir: str | Path | None = None,
    base_synth_dir: str | Path | None = None,
    ft_synth_dir: str | Path | None = None,
    base_asr_json: str | Path | None = None,
    base_acoustic_json: str | Path | None = None,
    v1_asr_json: str | Path | None = None,
    v1_acoustic_json: str | Path | None = None,
    ft_asr_json: str | Path | None = None,
    ft_acoustic_json: str | Path | None = None,
    gt_asr_json: str | Path | None = None,
    gt_acoustic_json: str | Path | None = None,
    num_samples: int = 8,
    placeholder: bool = False,
    preliminary_notice: bool = True,
    ft_label: str = "Fine-tuned HSB v2",
) -> Path:
    """Export `docs/index.html` and optional showcase WAVs (`docs/audio/{gt,base,ft}/`)."""
    docs_root = Path(output_dir)
    docs_root.mkdir(parents=True, exist_ok=True)

    test_records: list[dict[str, Any]] = []
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        test_records = manifest.get("splits", {}).get("test", [])

    picked = select_representative_test_samples(
        test_records=test_records,
        target_diacritics=cfg.text.target_diacritics,
        count=num_samples,
    )

    prep_root = Path(prepared_dir) if prepared_dir is not None else None
    base_root = Path(base_synth_dir) if base_synth_dir is not None else None
    ft_root = Path(ft_synth_dir) if ft_synth_dir is not None else None

    samples: list[ShowcaseSample] = []
    for idx, rec in enumerate(picked, start=1):
        speaker = str(rec["speaker"])
        utt_id = str(rec["utt_id"])
        rel_hint = str(rec.get("audio_rel_path", ""))
        slug = f"{idx:02d}_{speaker}_{utt_id[:10]}.wav"

        gt_rel: str | None = None
        base_rel: str | None = None
        ft_rel: str | None = None

        if not placeholder:
            for folder_key, src_root in (("gt", prep_root), ("base", base_root), ("ft", ft_root)):
                src_wav = _find_wav(src_root, speaker, utt_id, rel_hint)
                if src_wav is not None:
                    dst = docs_root / "audio" / folder_key / slug
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_wav, dst)
                    rel_url = f"audio/{folder_key}/{slug}"
                    if folder_key == "gt":
                        gt_rel = rel_url
                    elif folder_key == "base":
                        base_rel = rel_url
                    else:
                        ft_rel = rel_url

        samples.append(
            ShowcaseSample(
                utt_id=utt_id,
                speaker=speaker,
                text=str(rec["text"]),
                gt_rel_src=gt_rel,
                base_rel_src=base_rel,
                ft_rel_src=ft_rel,
            )
        )

    base_asr_p = Path(base_asr_json) if base_asr_json else None
    v1_asr_p = Path(v1_asr_json) if v1_asr_json else None
    ft_asr_p = Path(ft_asr_json) if ft_asr_json else None
    gt_asr_p = Path(gt_asr_json) if gt_asr_json else None

    base_metrics = _extract_summary_metrics(
        base_asr_p, Path(base_acoustic_json) if base_acoustic_json else None
    )
    v1_metrics = (
        _extract_summary_metrics(v1_asr_p, Path(v1_acoustic_json) if v1_acoustic_json else None)
        if v1_asr_p or v1_acoustic_json
        else None
    )
    ft_metrics = _extract_summary_metrics(
        ft_asr_p, Path(ft_acoustic_json) if ft_acoustic_json else None
    )
    gt_metrics = _extract_summary_metrics(
        gt_asr_p, Path(gt_acoustic_json) if gt_acoustic_json else None
    )
    per_dia = _extract_per_diacritic_table(
        cfg.text.target_diacritics, base_asr_p, ft_asr_p, gt_asr_p, v1_asr=v1_asr_p
    )

    html_doc = render_pages_html(
        title=f"West-Slavic F5-TTS — Audio Showcase ({cfg.text.language.upper()})",
        subtitle=(
            f"Experiment: {cfg.experiment_name} · Base: {cfg.model.base_model_name} · "
            "Phonetic diacritic reinitialization & leak-free 24 kHz hold-out evaluation"
        ),
        samples=samples,
        target_diacritics=cfg.text.target_diacritics,
        base_metrics=base_metrics,
        v1_metrics=v1_metrics,
        ft_metrics=ft_metrics,
        gt_metrics=gt_metrics,
        per_diacritic_rows=per_dia,
        preliminary_notice=preliminary_notice,
        ft_label=ft_label,
    )
    index_path = docs_root / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for exporting `docs/index.html` for GitHub Pages."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Export a static GitHub Pages showcase (`docs/index.html`) for TTS A/B samples."
    )
    parser.add_argument("--config", default="configs/hsb_pilot.yaml")
    parser.add_argument("--output-dir", default="docs")
    parser.add_argument("--manifest", default=None, help="Path to splits_manifest.json")
    parser.add_argument("--prepared-dir", default=None, help="Prepared dataset dir with GT WAVs")
    parser.add_argument("--base-synth-dir", default=None, help="Baseline F5-TTS WAV directory")
    parser.add_argument("--ft-synth-dir", default=None, help="Fine-tuned F5-TTS WAV directory")
    parser.add_argument("--base-asr-json", default=None)
    parser.add_argument("--base-acoustic-json", default=None)
    parser.add_argument("--v1-asr-json", default=None)
    parser.add_argument("--v1-acoustic-json", default=None)
    parser.add_argument("--ft-asr-json", default=None)
    parser.add_argument("--ft-acoustic-json", default=None)
    parser.add_argument("--gt-asr-json", default=None)
    parser.add_argument("--gt-acoustic-json", default=None)
    parser.add_argument("--ft-label", default="Fine-tuned HSB v2")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--placeholder", action="store_true")
    parser.add_argument("--final", action="store_true", help="Hide preliminary results banner.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    index_path = export_github_pages(
        cfg=cfg,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        prepared_dir=args.prepared_dir,
        base_synth_dir=args.base_synth_dir,
        ft_synth_dir=args.ft_synth_dir,
        base_asr_json=args.base_asr_json,
        base_acoustic_json=args.base_acoustic_json,
        v1_asr_json=args.v1_asr_json,
        v1_acoustic_json=args.v1_acoustic_json,
        ft_asr_json=args.ft_asr_json,
        ft_acoustic_json=args.ft_acoustic_json,
        gt_asr_json=args.gt_asr_json,
        gt_acoustic_json=args.gt_acoustic_json,
        num_samples=args.num_samples,
        placeholder=args.placeholder,
        preliminary_notice=not args.final,
        ft_label=args.ft_label,
    )
    print(f"Exported GitHub Pages showcase: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
