"""Agreement statistics for rPPG vs contact PPG (run after evaluate.py).

Reads results/summary/evaluation/evaluated_recordings.csv and writes
Bland-Altman plots plus the statistics normally reported in a
method-comparison study. No videos or PPG files are processed.
"""

# ------------------------------------------------------------
# WHAT IS REPORTED
# ------------------------------------------------------------
# Per version, and per version x condition:
# - Bias (mean of rPPG - reference) and 95% limits of agreement
#   (bias +/- 1.96 SD), Bland & Altman (1986), Lancet 327(8476).
# - MAE, RMSE, Pearson r, share of recordings within +/-5 BPM.
# - "Constant-guess MAE": error of always answering the median
#   reference BPM. A method must beat this to be measuring anything.
# Per version: Friedman test on absolute error across the conditions,
# because the same participants appear in every condition.
#
# NOTE: each participant contributes several recordings, so the pooled
# limits of agreement treat repeated measures as independent. State this
# limitation in the report; the per-condition rows do not have it.

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONDITIONS = ['rest', 'talking', 'post_movement']
MARKERS = {'rest': 'o', 'talking': 's', 'post_movement': '^'}


def agreement(group, label):
    est = group['estimated_bpm'].to_numpy(float)
    ref = group['reference_bpm'].to_numpy(float)
    diff = est - ref
    n = len(diff)
    sd = float(np.std(diff, ddof=1)) if n > 1 else np.nan
    bias = float(np.mean(diff))
    r, p = (stats.pearsonr(est, ref) if n > 2 and np.std(est) > 0 and np.std(ref) > 0
            else (np.nan, np.nan))
    return {'condition': label, 'n': n, 'bias_bpm': bias,
            'loa_lower_bpm': bias - 1.96 * sd, 'loa_upper_bpm': bias + 1.96 * sd,
            'mae_bpm': float(np.mean(np.abs(diff))),
            'rmse_bpm': float(np.sqrt(np.mean(diff ** 2))),
            'pearson_r': float(r), 'pearson_p': float(p),
            'within_5bpm_fraction': float(np.mean(np.abs(diff) <= 5)),
            'constant_guess_mae_bpm': float(np.mean(np.abs(ref - np.median(ref))))}


def bland_altman(group, version, row, path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for condition in CONDITIONS:
        part = group[group['condition'] == condition]
        if part.empty:
            continue
        mean = (part['estimated_bpm'] + part['reference_bpm']) / 2
        ax.scatter(mean, part['estimated_bpm'] - part['reference_bpm'],
                   marker=MARKERS[condition], s=55, alpha=.8,
                   label=condition.replace('_', ' '))
    for value, style, name in [
            (row['bias_bpm'], '-', f"Bias {row['bias_bpm']:.1f}"),
            (row['loa_upper_bpm'], '--', f"+1.96 SD {row['loa_upper_bpm']:.1f}"),
            (row['loa_lower_bpm'], '--', f"-1.96 SD {row['loa_lower_bpm']:.1f}")]:
        ax.axhline(value, ls=style, color='gray', lw=1)
        ax.annotate(name, xy=(1, value), xycoords=('axes fraction', 'data'),
                    xytext=(-4, 4), textcoords='offset points', ha='right', fontsize=8)
    ax.axhline(0, color='black', lw=.6)
    ax.set(xlabel='Mean of rPPG and contact PPG (BPM)',
           ylabel='rPPG minus contact PPG (BPM)',
           title=f'{version.upper()}: Bland-Altman (n={row["n"]})')
    ax.grid(alpha=.2)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path,
                        default=Path('results/summary/evaluation/evaluated_recordings.csv'))
    parser.add_argument('--out', type=Path, default=Path('results/summary/statistics'))
    parser.add_argument('--exclude-doubtful', action='store_true',
                        help='Drop recordings whose waveform reference was flagged doubtful')
    parser.add_argument('--exclude-participants', nargs='*', default=[],
                        help='Participant names to leave out, e.g. Pablo Will')
    args = parser.parse_args()
    if not args.evaluation.is_file():
        parser.error(f'Missing evaluation file: {args.evaluation}')
    args.out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.evaluation)
    before = data[['participant', 'condition']].drop_duplicates().shape[0]
    if args.exclude_participants:
        data = data[~data['participant'].astype(str).isin(args.exclude_participants)]
    if args.exclude_doubtful:
        if 'reference_doubtful' not in data.columns:
            parser.error('--exclude-doubtful needs the file from reference_from_waveform.py')
        data = data[~data['reference_doubtful'].astype(str).str.lower().eq('true')]
    after = data[['participant', 'condition']].drop_duplicates().shape[0]
    print(f'Recordings included: {after} of {before}')
    excluded = data[data['evaluation_status'] != 'evaluated']
    data = data[data['evaluation_status'] == 'evaluated'].copy()
    for column in ('estimated_bpm', 'reference_bpm'):
        data[column] = pd.to_numeric(data[column], errors='coerce')
    data = data.dropna(subset=['estimated_bpm', 'reference_bpm'])
    if data.empty:
        parser.error('No evaluated recordings in the file')

    rows, tests = [], []
    for version, group in data.groupby('version'):
        overall = agreement(group, 'all')
        rows.append({'version': version, **overall})
        for condition in CONDITIONS:
            part = group[group['condition'] == condition]
            if len(part):
                rows.append({'version': version, **agreement(part, condition)})
        bland_altman(group, version, overall, args.out / f'bland_altman_{version}.png')

        # Friedman: does absolute error differ between conditions?
        # Only participants with all three conditions can be included.
        group = group.assign(abs_error=(group['estimated_bpm'] - group['reference_bpm']).abs())
        wide = group.pivot_table(index='participant', columns='condition',
                                 values='abs_error').reindex(columns=CONDITIONS).dropna()
        # Friedman uses only participants who still have all three conditions.
        if len(wide) >= 3:
            statistic, p = stats.friedmanchisquare(*[wide[c] for c in CONDITIONS])
            tests.append({'version': version, 'participants': len(wide),
                          'friedman_chi2': float(statistic), 'friedman_p': float(p),
                          **{f'median_abs_error_{c}': float(wide[c].median())
                             for c in CONDITIONS}})

    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'agreement_statistics.csv', index=False)
    pd.DataFrame(tests).to_csv(args.out / 'condition_tests.csv', index=False)

    pd.set_option('display.width', 200)
    print(table[table['condition'] == 'all'].drop(columns='condition')
          .to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    latest = sorted(table['version'].unique())[-1]
    print(f'\n{latest} by condition:')
    print(table[(table['version'] == latest) & (table['condition'] != 'all')]
          .drop(columns=['version', 'loa_lower_bpm', 'loa_upper_bpm', 'pearson_p'])
          .to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    if tests:
        print('\nFriedman test, absolute error across conditions:')
        print(pd.DataFrame(tests)[['version', 'participants', 'friedman_chi2', 'friedman_p']]
              .to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    if len(excluded):
        print(f'\n{len(excluded)} runs were not evaluated and are excluded; report them.')
    print(f'\nOutputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()