"""Evaluate batch rPPG BPM estimates against paired contact-PPG CSV measurements."""

# ------------------------------------------------------------
# REMOTE PPG BATCH EVALUATION
# ------------------------------------------------------------
# Read the existing results/summary/batch_results.csv file.
# For each recording, match its contact PPG CSV and use the BPM
# values reported by the device as the heart-rate reference.
#
# IMPORTANT:
# - No reference sampling rate is assumed here.
# - This compares recording-level BPM, NOT individual pulse peaks.
# - We cannot align waveforms without a reliable time axis.
# - Each recording is one observation (not each CSV row).
# - These are exploratory results, not independent test accuracy
#   if these recordings were used to tune the rPPG algorithms.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITIONS = ('rest', 'talking', 'post_movement')


def load_reference_bpm(path):
    """Return robust central BPM plus statistics from the contact CSV."""
    # sep=None detects the semicolon format in our contact recordings;
    # decimal=',' correctly reads European decimal commas.
    df = pd.read_csv(path, sep=None, engine='python', decimal=',')
    if 'BPM' not in df.columns:
        raise ValueError('Reference file does not contain a BPM column')

    bpm = pd.to_numeric(df['BPM'], errors='coerce').to_numpy(dtype=float)
    # Implausible, blank, and non-finite heart-rate entries are ignored.
    # This is a basic sanity range, not a medical definition.
    good = bpm[np.isfinite(bpm) & (bpm >= 35) & (bpm <= 220)]
    if len(good) < 10:
        raise ValueError('Too few valid reference BPM samples')

    # The median is less sensitive than a mean to a few incorrect
    # readings and is suitable for a single short recording.
    return {
        'reference_bpm': float(np.median(good)),
        'reference_bpm_mean': float(np.mean(good)),
        'reference_bpm_std': float(np.std(good)),
        'reference_bpm_min': float(np.min(good)),
        'reference_bpm_max': float(np.max(good)),
        'reference_samples': int(len(bpm)),
        'reference_valid_fraction': float(len(good) / len(bpm)),
    }


def evaluate_batch(batch_path):
    """Create one evaluated row per participant/condition/version."""
    batch = pd.read_csv(batch_path, keep_default_na=False)
    required = {'participant', 'condition', 'version', 'status', 'ppg', 'estimated_bpm'}
    missing = required - set(batch.columns)
    if missing:
        raise ValueError(f'Missing batch columns: {sorted(missing)}')

    # Cache parsed reference measurements: different algorithm versions
    # use the same physical contact PPG file for a given recording.
    cache = {}
    records = []
    for record in batch.to_dict('records'):
        row = dict(record)
        row['reference_bpm'] = np.nan
        row['absolute_error_bpm'] = np.nan
        row['signed_error_bpm'] = np.nan
        row['evaluation_status'] = ''
        path = Path(str(row['ppg']))
        if not path.is_absolute():
            # Support a manually created batch CSV with relative paths.
            path = (batch_path.resolve().parents[2] / path).resolve()
        try:
            if path not in cache:
                cache[path] = load_reference_bpm(path)
            row.update(cache[path])
        except Exception as exc:
            row['evaluation_status'] = f'reference_error: {exc}'
            records.append(row)
            continue

        if str(row['status']).lower() not in ('success', 'cached'):
            row['evaluation_status'] = 'rppg_failed'
            records.append(row)
            continue

        estimate = pd.to_numeric(pd.Series([row['estimated_bpm']]), errors='coerce').iloc[0]
        if not np.isfinite(estimate) or not 35 <= estimate <= 220:
            row['evaluation_status'] = 'invalid_rppg_bpm'
        else:
            row['estimated_bpm'] = float(estimate)
            row['signed_error_bpm'] = float(estimate - row['reference_bpm'])
            row['absolute_error_bpm'] = abs(row['signed_error_bpm'])
            row['evaluation_status'] = 'evaluated'
        records.append(row)

    return pd.DataFrame(records)


def create_summary(results):
    """Compute equal-weight-per-recording accuracy by version and condition."""
    summaries = []
    # Include failures in the denominator to avoid optimistic reporting.
    for (version, condition), group in results.groupby(['version', 'condition'], dropna=False):
        valid = group[group['evaluation_status'] == 'evaluated']
        errors = valid['absolute_error_bpm'].astype(float)
        signed = valid['signed_error_bpm'].astype(float)
        summaries.append({
            'version': version,
            'condition': condition,
            'recordings_total': len(group),
            'recordings_evaluated': len(valid),
            'success_fraction': len(valid) / len(group) if len(group) else np.nan,
            'mae_bpm': errors.mean() if len(errors) else np.nan,
            'median_absolute_error_bpm': errors.median() if len(errors) else np.nan,
            'rmse_bpm': float(np.sqrt(np.mean(signed ** 2))) if len(signed) else np.nan,
            'bias_bpm': signed.mean() if len(signed) else np.nan,
        })
    return pd.DataFrame(summaries)


def save_plots(results, summary, out):
    """Create cohort-level charts without requiring synchronized timestamps."""
    good = results[results['evaluation_status'] == 'evaluated'].copy()
    if good.empty:
        return

    versions = sorted(good['version'].unique())
    styles = {'rest': 'o', 'talking': 's', 'post_movement': '^'}

    # Scatter: each point is one paired recording and processing version.
    for version in versions:
        subset = good[good['version'] == version]
        fig, ax = plt.subplots(figsize=(7, 6))
        for condition in CONDITIONS:
            part = subset[subset['condition'] == condition]
            if not part.empty:
                ax.scatter(part['reference_bpm'], part['estimated_bpm'],
                           label=condition.replace('_', ' '), marker=styles[condition], s=55, alpha=.8)
        lo = float(min(subset['reference_bpm'].min(), subset['estimated_bpm'].min()) - 5)
        hi = float(max(subset['reference_bpm'].max(), subset['estimated_bpm'].max()) + 5)
        ax.plot([lo, hi], [lo, hi], '--', color='gray', label='Perfect agreement')
        ax.set(xlabel='Contact PPG reference BPM (median)',
               ylabel='Video rPPG estimated BPM', title=f'{version.upper()}: Actual vs estimated BPM',
               xlim=(lo, hi), ylim=(lo, hi))
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'actual_vs_estimated_{version}.png', dpi=170)
        plt.close(fig)

    # MAE by recording condition, with versions side by side.
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(CONDITIONS))
    width = .8 / max(len(versions), 1)
    for i, version in enumerate(versions):
        means = []
        for condition in CONDITIONS:
            rows = summary[(summary['version'] == version) & (summary['condition'] == condition)]
            means.append(float(rows.iloc[0]['mae_bpm']) if not rows.empty else np.nan)
        ax.bar(x - .4 + width * (i + .5), means, width, label=version.upper())
    ax.set_xticks(x, ['Rest', 'Talking', 'After movement'])
    ax.set(ylabel='Mean absolute error (BPM)', title='rPPG heart-rate error by condition')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'mae_by_condition.png', dpi=170)
    plt.close(fig)

    # Error across recordings: group participant/condition pairs visually.
    fig, ax = plt.subplots(figsize=(max(10, len(good) * .24), 5))
    good = good.sort_values(['participant', 'condition', 'version'])
    labels = good['participant'].astype(str) + ' / ' + good['condition'].astype(str) + ' / ' + good['version'].astype(str)
    ax.bar(np.arange(len(good)), good['signed_error_bpm'])
    ax.axhline(0, color='gray', lw=1)
    ax.set_xticks(np.arange(len(good)), labels, rotation=90, fontsize=7)
    ax.set(ylabel='rPPG minus contact BPM', title='Signed heart-rate error per recording')
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'errors_by_recording.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', default='results/summary/batch_results.csv')
    parser.add_argument('--out', default='results/summary/evaluation')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    batch_path = (root / args.batch).resolve()
    out = (root / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    results = evaluate_batch(batch_path)
    summary = create_summary(results)
    results.to_csv(out / 'evaluated_recordings.csv', index=False)
    summary.to_csv(out / 'accuracy_by_condition.csv', index=False)
    save_plots(results, summary, out)

    print(f'Evaluated {sum(results.evaluation_status == "evaluated")} / {len(results)} runs')
    if len(summary):
        print(summary[['version', 'condition', 'recordings_evaluated', 'recordings_total', 'mae_bpm']].to_string(index=False))
    print(f'\nEvaluation files saved to: {out}')
    print('These are BPM comparisons only: waveform alignment still needs a verified PPG timebase.')


if __name__ == '__main__':
    main()
