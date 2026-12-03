#!/usr/bin/env python3
"""Generate SVG figures for the README from pipeline result data.

No external dependencies — pure stdlib SVG generation.
Colors from the validated reference palette (palette.md).
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# -- Validated palette (from dataviz reference palette.md) --
# Ordinal blue ramp (light mode, monotone L, single hue)
ORD_LIGHT = '#6aabf1'   # step 300  — conservative
ORD_MID   = '#257de0'   # step 450  — moderate
ORD_DARK  = '#0f4a96'   # step 650  — exploratory

# Single-series
SERIES_1  = '#257de0'   # categorical slot 1

# Chrome
SURFACE    = '#ffffff'
TEXT_PRI   = '#191919'
TEXT_SEC   = '#666666'
GRID       = '#e7e7e7'
BASELINE   = '#c2c2c2'

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg_open(w, h, title=''):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" style="font-family: {FONT}; background: {SURFACE}">\n'
        f'<title>{esc(title)}</title>\n'
    )


def svg_close():
    return '</svg>\n'


def nice_ticks(lo, hi, target_count=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw_step = span / target_count
    mag = 10 ** math.floor(math.log10(raw_step))
    for s in [1, 2, 5, 10]:
        step = s * mag
        if span / step <= target_count + 1:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.01:
        ticks.append(round(v, 10))
        v += step
    return ticks


# ── Figure 1: Generation stats ─────────────────────────────────────────

def fig_generation_stats(outdir):
    """Grouped bars: mean nt mutations per combo, ordinal color by rate."""
    combos = []
    for d in sorted(os.listdir(REPO_ROOT / 'results' / 'generate' / 'evo2')):
        p = REPO_ROOT / 'results' / 'generate' / 'evo2' / d / 'generation_stats.json'
        if p.is_file():
            with open(p) as f:
                combos.append(json.load(f))
    if not combos:
        return

    rates = sorted(set(c['mutation_rate'] for c in combos))
    temps = sorted(set(c['temperature'] for c in combos))
    rate_color = {rates[0]: ORD_LIGHT, rates[1]: ORD_MID, rates[2]: ORD_DARK}

    W, H = 540, 320
    ml, mr, mt, mb = 62, 16, 42, 60
    pw = W - ml - mr
    ph = H - mt - mb

    vals = [c['mean_mutations_per_candidate'] for c in combos]
    y_max = nice_ticks(0, max(vals) * 1.1)[-1]

    n_groups = len(rates)
    n_bars = len(temps)
    group_w = pw / n_groups
    bar_w = min(20, group_w / (n_bars + 1))
    bar_gap = 2

    svg = svg_open(W, H, 'Mean nucleotide mutations per candidate')
    svg += f'<text x="{ml + pw/2}" y="{mt - 16}" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT_PRI}">Mean nucleotide mutations per candidate</text>\n'

    # Y gridlines
    for t in nice_ticks(0, y_max, 4):
        y = mt + ph - (t / y_max * ph)
        svg += f'<line x1="{ml}" y1="{y:.1f}" x2="{W - mr}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n'
        svg += f'<text x="{ml - 6}" y="{y + 4}" text-anchor="end" font-size="10" fill="{TEXT_SEC}">{int(t)}</text>\n'

    # Baseline
    base_y = mt + ph
    svg += f'<line x1="{ml}" y1="{base_y}" x2="{W - mr}" y2="{base_y}" stroke="{BASELINE}" stroke-width="1"/>\n'

    # Bars
    lookup = {(c['mutation_rate'], c['temperature']): c for c in combos}
    for gi, rate in enumerate(rates):
        gx = ml + gi * group_w
        for bi, temp in enumerate(temps):
            c = lookup.get((rate, temp))
            if not c:
                continue
            val = c['mean_mutations_per_candidate']
            x = gx + (group_w - n_bars * (bar_w + bar_gap)) / 2 + bi * (bar_w + bar_gap)
            bh = val / y_max * ph
            y = base_y - bh
            # 4px rounded top, square at baseline
            svg += (
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'fill="{rate_color[rate]}" rx="3" ry="3"/>\n'
            )
            # Square bottom by overlaying a small rect
            if bh > 6:
                svg += (
                    f'<rect x="{x:.1f}" y="{base_y - min(4, bh):.1f}" width="{bar_w:.1f}" '
                    f'height="{min(4, bh):.1f}" fill="{rate_color[rate]}"/>\n'
                )

        # Group label
        cx = gx + group_w / 2
        svg += f'<text x="{cx:.1f}" y="{base_y + 16}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}">rate={rate}</text>\n'
        # Label the middle bar of each group with the value
        mid_c = lookup.get((rate, temps[1]))
        if mid_c:
            mid_val = mid_c['mean_mutations_per_candidate']
            mid_y = base_y - mid_val / y_max * ph
            svg += f'<text x="{cx:.1f}" y="{mid_y - 6:.1f}" text-anchor="middle" font-size="9" font-weight="500" fill="{TEXT_PRI}">{mid_val:.0f}</text>\n'

    # Y axis label
    svg += f'<text x="14" y="{mt + ph/2}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}" transform="rotate(-90, 14, {mt + ph/2})">Mutations (nt)</text>\n'

    # Legend — top-left, above the short rate=0.01 bars
    lx = ml + 8
    ly = mt + 4
    for i, (rate, color) in enumerate(rate_color.items()):
        svg += f'<rect x="{lx}" y="{ly + i * 16}" width="10" height="10" fill="{color}" rx="2"/>\n'
        svg += f'<text x="{lx + 14}" y="{ly + i * 16 + 9}" font-size="9" fill="{TEXT_SEC}">rate {rate}</text>\n'
    svg += f'<text x="{lx}" y="{ly + 3 * 16 + 6}" font-size="9" fill="{TEXT_SEC}">bars: T=0.8, 1.0, 1.2</text>\n'

    svg += svg_close()
    (outdir / 'fig_generation_stats.svg').write_text(svg)
    print(f'  fig_generation_stats.svg')


# ── Figure 2: Filter funnel ─────────────────────────────────────────────

def fig_filter_funnel(outdir):
    """Horizontal bars showing candidate counts at each pipeline stage."""
    n_generated = 0
    for d in sorted(os.listdir(REPO_ROOT / 'results' / 'generate' / 'evo2')):
        p = REPO_ROOT / 'results' / 'generate' / 'evo2' / d / 'generation_stats.json'
        if p.is_file():
            with open(p) as f:
                n_generated += json.load(f)['n_candidates']

    t1_path = REPO_ROOT / 'results' / 'filter' / 'tier1_candidates' / 'tier1_summary.tsv'
    n_tier1 = 0
    with open(t1_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['tier1_pass'] == 'True':
                n_tier1 += 1

    t2_path = REPO_ROOT / 'results' / 'filter' / 'tier2_candidates' / 'tier2_summary.tsv'
    n_tier2 = 0
    with open(t2_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['tier2_pass'] == 'True':
                n_tier2 += 1

    scores_path = REPO_ROOT / 'results' / 'score' / 'composite_candidates' / 'composite_scores.tsv'
    with open(scores_path) as f:
        n_scored = sum(1 for _ in csv.DictReader(f, delimiter='\t'))

    panel_path = REPO_ROOT / 'results' / 'select' / 'panel' / 'panel_stats.tsv'
    with open(panel_path) as f:
        n_panel = sum(1 for _ in csv.DictReader(f, delimiter='\t'))

    stages = [
        ('Generated',  n_generated),
        ('Tier 1 pass', n_tier1),
        ('Tier 2 pass', n_tier2),
        ('Scored',      n_scored),
        ('Final panel', n_panel),
    ]

    W, H = 480, 210
    ml, mr, mt = 110, 60, 30
    bw = W - ml - mr
    bar_h = 22
    gap = 10
    max_val = stages[0][1]

    svg = svg_open(W, H, 'Filter cascade')
    svg += f'<text x="{W/2}" y="{mt - 8}" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT_PRI}">Filter cascade</text>\n'

    # Ordinal blue ramp — first stage lightest, last darkest
    n = len(stages)
    ramp = ['#b6d5f8', '#84b9f3', '#519ced', '#257de0', '#0f4a96']

    for i, (label, count) in enumerate(stages):
        y = mt + i * (bar_h + gap)
        w = max(count / max_val * bw, 2)
        color = ramp[i]

        # Label left of bar
        svg += f'<text x="{ml - 6}" y="{y + bar_h/2 + 4}" text-anchor="end" font-size="10" fill="{TEXT_SEC}">{label}</text>\n'

        # Bar — 4px rounded right end, square left at baseline
        svg += f'<rect x="{ml}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{color}" rx="3" ry="3"/>\n'
        if w > 6:
            svg += f'<rect x="{ml}" y="{y}" width="{min(4, w):.1f}" height="{bar_h}" fill="{color}"/>\n'

        # Value at tip
        svg += f'<text x="{ml + w + 6:.1f}" y="{y + bar_h/2 + 4}" font-size="11" font-weight="500" fill="{TEXT_PRI}">{count:,}</text>\n'

    svg += svg_close()
    (outdir / 'fig_filter_funnel.svg').write_text(svg)
    print(f'  fig_filter_funnel.svg')


# ── Figure 3: Delta LL distribution ─────────────────────────────────────

def fig_delta_ll_distribution(outdir):
    """Histogram of delta log-likelihood across 1119 candidates."""
    scores_path = REPO_ROOT / 'results' / 'score' / 'composite_candidates' / 'composite_scores.tsv'
    deltas = []
    with open(scores_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            deltas.append(float(row['delta_loglik']))

    nbins = 16
    lo, hi = min(deltas), max(deltas)
    span = hi - lo
    bw_data = span / nbins
    bins = [0] * nbins
    for d in deltas:
        idx = min(int((d - lo) / bw_data), nbins - 1)
        bins[idx] += 1

    peak = max(bins)
    mean_val = sum(deltas) / len(deltas)

    W, H = 500, 300
    ml, mr, mt, mb = 56, 16, 50, 54
    pw = W - ml - mr
    ph = H - mt - mb

    y_ticks = nice_ticks(0, peak, 4)
    y_max = y_ticks[-1]
    bw_px = pw / nbins

    svg = svg_open(W, H, f'Delta log-likelihood distribution (n={len(deltas)})')
    svg += f'<text x="{ml + pw/2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT_PRI}">Delta log-likelihood distribution (n={len(deltas):,})</text>\n'

    # Y gridlines
    for t in y_ticks:
        y = mt + ph - (t / y_max * ph)
        svg += f'<line x1="{ml}" y1="{y:.1f}" x2="{W - mr}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n'
        svg += f'<text x="{ml - 6}" y="{y + 4}" text-anchor="end" font-size="10" fill="{TEXT_SEC}">{int(t)}</text>\n'

    # Baseline
    base_y = mt + ph
    svg += f'<line x1="{ml}" y1="{base_y}" x2="{W - mr}" y2="{base_y}" stroke="{BASELINE}" stroke-width="1"/>\n'

    # Bars — single series, slot 1 blue
    for i, count in enumerate(bins):
        if count == 0:
            continue
        x = ml + i * bw_px
        bh = count / y_max * ph
        y = base_y - bh
        svg += (
            f'<rect x="{x + 1:.1f}" y="{y:.1f}" width="{bw_px - 2:.1f}" height="{bh:.1f}" '
            f'fill="{SERIES_1}" rx="2" ry="2"/>\n'
        )
        # Square base
        if bh > 4:
            svg += f'<rect x="{x + 1:.1f}" y="{base_y - min(3, bh):.1f}" width="{bw_px - 2:.1f}" height="{min(3, bh):.1f}" fill="{SERIES_1}"/>\n'

    # X axis ticks
    x_ticks = nice_ticks(lo, hi, 4)
    for t in x_ticks:
        x = ml + (t - lo) / span * pw
        svg += f'<text x="{x:.1f}" y="{base_y + 16}" text-anchor="middle" font-size="9" fill="{TEXT_SEC}">{t:.3f}</text>\n'

    # Axis labels
    svg += f'<text x="{ml + pw/2}" y="{H - 8}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}">Delta LL (fine-tuned − generic)</text>\n'
    svg += f'<text x="14" y="{mt + ph/2}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}" transform="rotate(-90, 14, {mt + ph/2})">Count</text>\n'

    # Mean line — dashed black for contrast against blue bars
    mean_x = ml + (mean_val - lo) / span * pw
    svg += f'<line x1="{mean_x:.1f}" y1="{mt}" x2="{mean_x:.1f}" y2="{base_y}" stroke="{TEXT_PRI}" stroke-width="1.5" stroke-dasharray="6,3"/>\n'
    svg += f'<text x="{mean_x + 5:.1f}" y="{mt + ph/2:.1f}" font-size="9" font-weight="500" fill="{TEXT_PRI}">mean = {mean_val:.4f}</text>\n'

    svg += svg_close()
    (outdir / 'fig_delta_ll_distribution.svg').write_text(svg)
    print(f'  fig_delta_ll_distribution.svg')


# ── Figure 4: Panel diversity ───────────────────────────────────────────

def fig_panel_diversity(outdir):
    """Scatter: AA mutations vs delta LL for the 24-variant panel."""
    panel_path = REPO_ROOT / 'results' / 'select' / 'panel' / 'panel_stats.tsv'
    scores_path = REPO_ROOT / 'results' / 'score' / 'composite_candidates' / 'composite_scores.tsv'

    score_map = {}
    with open(scores_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            score_map[row['name']] = float(row['delta_loglik'])

    panel = []
    with open(panel_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            name = row['name']
            panel.append({
                'name': name,
                'aa_mut': int(row['aa_mutations_vs_wt']),
                'dll': score_map.get(name, 0.0),
            })

    W, H = 500, 320
    ml, mr, mt, mb = 64, 16, 42, 54
    pw = W - ml - mr
    ph = H - mt - mb

    x_vals = [p['aa_mut'] for p in panel]
    y_vals = [p['dll'] for p in panel]
    x_lo, x_hi = 0, max(x_vals) * 1.08
    y_lo = min(y_vals) - 0.001
    y_hi = max(y_vals) + 0.001
    y_span = y_hi - y_lo

    svg = svg_open(W, H, 'Panel diversity: AA mutations vs delta LL')
    svg += f'<text x="{ml + pw/2}" y="{mt - 16}" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT_PRI}">24-variant panel</text>\n'

    # Y gridlines
    y_ticks = nice_ticks(y_lo, y_hi, 4)
    for t in y_ticks:
        y = mt + (y_hi - t) / y_span * ph
        svg += f'<line x1="{ml}" y1="{y:.1f}" x2="{W - mr}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n'
        svg += f'<text x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="9" fill="{TEXT_SEC}">{t:.3f}</text>\n'

    # X gridlines
    x_ticks = nice_ticks(0, x_hi, 5)
    base_y = mt + ph
    for t in x_ticks:
        x = ml + t / x_hi * pw
        svg += f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{base_y}" stroke="{GRID}" stroke-width="1"/>\n'
        svg += f'<text x="{x:.1f}" y="{base_y + 16}" text-anchor="middle" font-size="9" fill="{TEXT_SEC}">{int(t)}</text>\n'

    # Baseline
    svg += f'<line x1="{ml}" y1="{base_y}" x2="{W - mr}" y2="{base_y}" stroke="{BASELINE}" stroke-width="1"/>\n'
    svg += f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{base_y}" stroke="{BASELINE}" stroke-width="1"/>\n'

    # Dots — ordinal color by stratum
    for p in panel:
        x = ml + p['aa_mut'] / x_hi * pw
        y = mt + (y_hi - p['dll']) / y_span * ph
        muts = p['aa_mut']
        color = ORD_LIGHT if muts < 10 else (ORD_MID if muts < 30 else ORD_DARK)
        # 2px surface ring for overlap legibility
        svg += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>\n'

    # Axis labels
    svg += f'<text x="{ml + pw/2}" y="{H - 8}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}">AA mutations vs wild type</text>\n'
    svg += f'<text x="14" y="{mt + ph/2}" text-anchor="middle" font-size="10" fill="{TEXT_SEC}" transform="rotate(-90, 14, {mt + ph/2})">Delta LL</text>\n'

    # Legend — ordinal, 3 entries
    lx = W - mr - 148
    ly = mt + 4
    for i, (label, color) in enumerate([
        ('<10 AA', ORD_LIGHT),
        ('10–30 AA', ORD_MID),
        ('>30 AA', ORD_DARK),
    ]):
        svg += f'<circle cx="{lx + 5}" cy="{ly + i * 16 + 5}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="1.5"/>\n'
        svg += f'<text x="{lx + 14}" y="{ly + i * 16 + 9}" font-size="9" fill="{TEXT_SEC}">{esc(label)}</text>\n'

    svg += svg_close()
    (outdir / 'fig_panel_diversity.svg').write_text(svg)
    print(f'  fig_panel_diversity.svg')


# ── Main ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=REPO_ROOT / 'figures')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    print(f'Generating SVG figures in {args.outdir}/')
    fig_generation_stats(args.outdir)
    fig_filter_funnel(args.outdir)
    fig_delta_ll_distribution(args.outdir)
    fig_panel_diversity(args.outdir)
    print('Done.')


if __name__ == '__main__':
    main()
