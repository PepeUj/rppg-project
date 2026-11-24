"""Summary figure: V8 rPPG heart rate vs contact-PPG waveform reference.

Reads evaluated_recordings_waveform.csv (from reference_from_waveform.py)
and saves one PNG with (left) estimated vs reference BPM and (right) the
signed error of every recording by condition. Recordings with a doubtful
reference are drawn as hollow grey markers and are not in the statistics.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITIONS = [('rest', 'Rest', '#2a78d6', 'o'),
              ('talking', 'Talking', '#eb6834', 's'),
              ('post_movement', 'After movement', '#1baf7a', '^')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, default=Path(
        'results/summary/evaluation/evaluated_recordings_waveform.csv'))
    parser.add_argument('--version', default='v8')
    parser.add_argument('--out', type=Path,
                        default=Path('results/summary/results_overview.png'))
    args = parser.parse_args()

    data = pd.read_csv(args.evaluation)
    data = data[(data['version'] == args.version) &
                (data['evaluation_status'] == 'evaluated')].copy()
    data['doubtful'] = data['reference_doubtful'].astype(str).str.lower().eq('true')
    data['error'] = data['estimated_bpm'] - data['reference_bpm']
    good = data[~data['doubtful']]

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6),
                                      gridspec_kw={'width_ratios': [1, 1.15]})
    fig.patch.set_facecolor('#fcfcfb')

    # Left: agreement scatter.
    lo, hi = 40, 150
    left.fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5],
                      color=GRID, zorder=0, label='±5 BPM')
    left.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1)
    shown = data[data['reference_bpm'].between(lo, hi)]
    for key, label, color, marker in CONDITIONS:
        part = shown[(shown['condition'] == key) & ~shown['doubtful']]
        left.scatter(part['reference_bpm'], part['estimated_bpm'], s=70,
                     color=color, marker=marker, edgecolor='#fcfcfb',
                     linewidth=1.2, zorder=3, label=f'{label} (n={len(part)})')
    excluded = shown[shown['doubtful']]
    left.scatter(excluded['reference_bpm'], excluded['estimated_bpm'], s=55,
                 facecolor='none', edgecolor=MUTED, linewidth=1, zorder=2,
                 label=f'Doubtful reference (n={int(data["doubtful"].sum())})')
    left.set(xlim=(lo, hi), ylim=(lo, hi), aspect='equal',
             xlabel='Contact PPG heart rate, from waveform (BPM)',
             ylabel=f'Video rPPG heart rate, {args.version.upper()} (BPM)')
    left.set_title('Estimated vs reference', loc='left', color=INK, fontsize=12)
    left.grid(color=GRID, lw=.6, zorder=0)
    left.legend(frameon=False, loc='upper left', fontsize=9)

    # Right: signed error of every recording, one column per condition.
    rng = np.random.default_rng(0)
    right.axhspan(-5, 5, color=GRID, zorder=0)
    right.axhline(0, color=MUTED, lw=1, zorder=1)
    ticks = []
    for x, (key, label, color, marker) in enumerate(CONDITIONS):
        part = good[good['condition'] == key]
        jitter = rng.uniform(-.16, .16, len(part))
        right.scatter(x + jitter, part['error'], s=70, color=color, marker=marker,
                      edgecolor='#fcfcfb', linewidth=1.2, zorder=3)
        if len(part):
            median = part['error'].abs().median()
            mae = part['error'].abs().mean()
            within = (part['error'].abs() <= 5).mean()
            ticks.append(f'{label}\nMAE {mae:.1f} · median {median:.1f}\n'
                         f'{within:.0%} within ±5 BPM')
            worst = part.loc[part['error'].abs().idxmax()]
            if abs(worst['error']) > 15:
                right.annotate(str(worst['participant']),
                               (x + .2, worst['error']), fontsize=8,
                               color=MUTED, va='center')
        else:
            ticks.append(label)
    right.set_xticks(range(len(CONDITIONS)), ticks)
    right.set_xlim(-.5, len(CONDITIONS) - .5)
    right.set_ylabel('rPPG minus contact PPG (BPM)')
    right.set_title('Error of each recording', loc='left', color=INK, fontsize=12)
    right.grid(axis='y', color=GRID, lw=.6, zorder=0)
    right.tick_params(axis='x', length=0, labelcolor=INK)

    fig.suptitle(f'{args.version.upper()} rPPG vs fingertip PPG: '
                 f'{len(good)} of {len(data)} recordings with a usable reference',
                 x=.01, ha='left', fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, facecolor=fig.get_facecolor())
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()