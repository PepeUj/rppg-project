"""Evaluate batch rPPG BPM estimates against paired contact-PPG CSV measurements."""

# ------------------------------------------------------------
# REMOTE PPG BATCH EVALUATION
# ------------------------------------------------------------
# Read the existing results/summary/batch_results.csv file.
# For each recording, match its contact PPG CSV and use the BPM
# values reported by the device as the heart-rate reference.
#
# IMPORTANT:
# - This compares recording-level BPM, NOT individual pulse peaks.
# - Each recording is one observation (not each CSV row).
# - These are exploratory results, not independent test accuracy
#   if these recordings were used to tune the rPPG algorithms.
#
# TIME-WINDOW MATCHING (new):
# - The contact PPG sampling rate (--ppg-fs, default 100 Hz) gives
#   every reference row a time: t = row_index / fs.
# - The video only covers ~11 s. If the PPG file is longer, its whole-
#   file median describes a DIFFERENT period than the video.
# - If the PPG time at which the video starts is known (offsets CSV,
#   column start_offset_s), the reference BPM is taken ONLY from the
#   matching window [start_offset_s, start_offset_s + video duration].
# - If it is NOT known, the whole-file median is still used (as before),
#   and a SENSITIVITY range is reported: the lowest and highest
#   reference BPM over every possible video-length window in the file.
#   The "oracle" error (best possible window) is a diagnostic only:
#   it uses the answer to pick the window and is NOT a valid accuracy.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITIONS = ('rest', 'talking', 'post_movement')
BPM_RANGE = (35, 220)


def _valid(bpm):
    return np.isfinite(bpm) & (bpm >= BPM_RANGE[0]) & (bpm <= BPM_RANGE[1])


def _stats(good, prefix='reference_bpm'):
    return {
        prefix: float(np.median(good)),
        f'{prefix}_mean': float(np.mean(good)),
        f'{prefix}_std': float(np.std(good)),
        f'{prefix}_min': float(np.min(good)),
        f'{prefix}_max': float(np.max(good)),
    }


def load_reference_bpm(path, fs, video_duration_s=None, start_offset_s=None, step_s=0.5):
    """Return reference BPM for the matching time window plus diagnostics.

    fs: contact PPG sampling rate in Hz (rows per second).
    video_duration_s: length of the video; needed for window matching.
    start_offset_s: PPG time (s) at which the first video frame was recorded.
    """
    # sep=None detects the semicolon format in our contact recordings;
    # decimal=',' correctly reads European decimal commas.
    df = pd.read_csv(path, sep=None, engine='python', decimal=',')
    if 'BPM' not in df.columns:
        raise ValueError('Reference file does not contain a BPM column')
    bpm = pd.to_numeric(df['BPM'], errors='coerce').to_numpy(dtype=float)
    t = np.arange(len(bpm)) / fs
    valid = _valid(bpm)
    good_all = bpm[valid]
    if len(good_all) < 10:
        raise ValueError('Too few valid reference BPM samples')

    info = {
        'reference_samples': int(len(bpm)),
        'reference_valid_fraction': float(len(good_all) / len(bpm)),
        'reference_duration_s': float(len(bpm) / fs),
        'reference_fs_hz': float(fs),
    }
    info.update(_stats(good_all, 'reference_bpm_fullfile'))

    window_medians = np.array([])
    if video_duration_s and np.isfinite(video_duration_s):
        info['video_duration_s'] = float(video_duration_s)
        info['reference_minus_video_s'] = float(len(bpm) / fs - video_duration_s)
        # Every possible placement of the video inside the PPG recording.
        last_start = max(0., t[-1] - video_duration_s)
        meds = []
        for s in np.arange(0., last_start + 1e-9, step_s):
            sel = valid & (t >= s) & (t <= s + video_duration_s)
            if sel.sum() >= 10:
                meds.append(np.median(bpm[sel]))
        window_medians = np.asarray(meds)
        if len(window_medians):
            info['reference_bpm_possible_min'] = float(window_medians.min())
            info['reference_bpm_possible_max'] = float(window_medians.max())

    if start_offset_s is not None and np.isfinite(start_offset_s) and video_duration_s:
        stop = start_offset_s + video_duration_s
        sel = valid & (t >= start_offset_s) & (t <= stop)
        if sel.sum() < 10:
            raise ValueError(f'Video window {start_offset_s:.1f}-{stop:.1f} s has too few '
                             f'valid PPG samples (PPG lasts {t[-1]:.1f} s)')
        info.update(_stats(bpm[sel]))
        info['reference_window'] = 'aligned'
        info['reference_window_coverage'] = float(
            (min(stop, t[-1]) - max(start_offset_s, 0.)) / video_duration_s)
    else:
        # Unknown alignment: previous behaviour (whole-file median).
        info.update(_stats(good_all))
        info['reference_window'] = 'full_file_unaligned'
    return info, window_medians


def read_video_duration(batch_path, row, default):
    """Video duration from the run's metrics.json (path rebuilt locally)."""
    results_root = batch_path.resolve().parents[1]
    candidates = [results_root / 'individual' / str(row['participant']) /
                  str(row['condition']) / str(row['version']) / 'metrics.json']
    if row.get('output_dir'):
        candidates.append(Path(str(row['output_dir'])) / 'metrics.json')
    for path in candidates:
        try:
            value = json.loads(path.read_text(encoding='utf-8')).get('video_duration_s')
            if value is not None:
                return float(value)
        except (OSError, ValueError):
            continue
    return default


def load_offsets(path):
    """participant,condition -> (start_offset_s, ppg_sampling_hz); blanks allowed."""
    if path is None or not Path(path).is_file():
        return {}
    table = pd.read_csv(path, keep_default_na=False)
    offsets = {}
    for r in table.to_dict('records'):
        key = (str(r['participant']), str(r['condition']))
        off = pd.to_numeric(pd.Series([r.get('start_offset_s', '')]), errors='coerce').iloc[0]
        fs = pd.to_numeric(pd.Series([r.get('ppg_sampling_hz', '')]), errors='coerce').iloc[0]
        offsets[key] = (off if np.isfinite(off) else None, fs if np.isfinite(fs) else None)
    return offsets


def evaluate_batch(batch_path, ppg_fs, offsets, default_video_s):
    """Create one evaluated row per participant/condition/version."""
    batch = pd.read_csv(batch_path, keep_default_na=False)
    required = {'participant', 'condition', 'version', 'status', 'ppg', 'estimated_bpm'}
    missing = required - set(batch.columns)
    if missing:
        raise ValueError(f'Missing batch columns: {sorted(missing)}')

    # Cache per (file, window): different versions share the same contact file.
    cache = {}
    records = []
    for record in batch.to_dict('records'):
        row = dict(record)
        row['reference_bpm'] = np.nan
        row['absolute_error_bpm'] = np.nan
        row['signed_error_bpm'] = np.nan
        row['oracle_best_window_error_bpm'] = np.nan
        row['evaluation_status'] = ''
        path = Path(str(row['ppg']))
        if not path.is_absolute():
            path = (batch_path.resolve().parents[2] / path).resolve()
        # Absolute paths from another machine: rebuild from the dataset folder.
        if not path.is_file():
            local = (batch_path.resolve().parents[2] / 'dataset' /
                     str(row['participant']) / Path(str(row['ppg']).replace('\\', '/')).name)
            if local.is_file():
                path = local
        offset, fs_override = offsets.get((str(row['participant']), str(row['condition'])),
                                          (None, None))
        fs = fs_override or ppg_fs
        video_s = read_video_duration(batch_path, row, default_video_s)
        key = (path, fs, offset, round(video_s or 0, 2))
        try:
            if key not in cache:
                cache[key] = load_reference_bpm(path, fs, video_s, offset)
            info, window_medians = cache[key]
            row.update(info)
        except Exception as exc:
            row['evaluation_status'] = f'reference_error: {exc}'
            records.append(row)
            continue

        if str(row['status']).lower() not in ('success', 'cached'):
            row['evaluation_status'] = 'rppg_failed'
            records.append(row)
            continue

        estimate = pd.to_numeric(pd.Series([row['estimated_bpm']]), errors='coerce').iloc[0]
        if not np.isfinite(estimate) or not BPM_RANGE[0] <= estimate <= BPM_RANGE[1]:
            row['evaluation_status'] = 'invalid_rppg_bpm'
        else:
            row['estimated_bpm'] = float(estimate)
            row['signed_error_bpm'] = float(estimate - row['reference_bpm'])
            row['absolute_error_bpm'] = abs(row['signed_error_bpm'])
            if len(window_medians):
                # DIAGNOSTIC ONLY: uses the answer to pick the window.
                row['oracle_best_window_error_bpm'] = float(np.min(np.abs(window_medians - estimate)))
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
        oracle = valid['oracle_best_window_error_bpm'].astype(float).dropna()
        summaries.append({
            'version': version,
            'condition': condition,
            'recordings_total': len(group),
            'recordings_evaluated': len(valid),
            'recordings_time_aligned': int((valid.get('reference_window') == 'aligned').sum()),
            'success_fraction': len(valid) / len(group) if len(group) else np.nan,
            'mae_bpm': errors.mean() if len(errors) else np.nan,
            'median_absolute_error_bpm': errors.median() if len(errors) else np.nan,
            'rmse_bpm': float(np.sqrt(np.mean(signed ** 2))) if len(signed) else np.nan,
            'bias_bpm': signed.mean() if len(signed) else np.nan,
            'within_5bpm_fraction': float((errors <= 5).mean()) if len(errors) else np.nan,
            # Diagnostic lower bound: how much error alignment could POSSIBLY explain.
            'oracle_best_window_mae_bpm': oracle.mean() if len(oracle) else np.nan,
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
                # Vertical bar: reference BPM range over all possible video placements.
                if {'reference_bpm_possible_min', 'reference_bpm_possible_max'} <= set(part.columns):
                    ax.hlines(part['estimated_bpm'], part['reference_bpm_possible_min'],
                              part['reference_bpm_possible_max'], color='gray', alpha=.35, lw=1)
        lo = float(min(subset['reference_bpm'].min(), subset['estimated_bpm'].min()) - 5)
        hi = float(max(subset['reference_bpm'].max(), subset['estimated_bpm'].max()) + 5)
        ax.plot([lo, hi], [lo, hi], '--', color='gray', label='Perfect agreement')
        ax.set(xlabel='Contact PPG reference BPM (median; gray = possible range if unaligned)',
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
    parser.add_argument('--ppg-fs', type=float, default=100.0,
                        help='Contact PPG sampling rate in Hz (rows per second)')
    parser.add_argument('--offsets', default='results/summary/recordings_manifest.csv',
                        help='CSV with participant,condition,start_offset_s[,ppg_sampling_hz]; '
                             'start_offset_s = PPG time (s) when the video started. Blank = unknown.')
    parser.add_argument('--video-seconds', type=float, default=None,
                        help='Fallback video duration if metrics.json cannot be found')
    args = parser.parse_args()
    if args.ppg_fs <= 0:
        parser.error('--ppg-fs must be positive')
    root = Path(__file__).resolve().parent
    batch_path = (root / args.batch).resolve()
    out = (root / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    offsets = load_offsets(root / args.offsets)

    results = evaluate_batch(batch_path, args.ppg_fs, offsets, args.video_seconds)
    summary = create_summary(results)
    results.to_csv(out / 'evaluated_recordings.csv', index=False)
    summary.to_csv(out / 'accuracy_by_condition.csv', index=False)
    save_plots(results, summary, out)

    print(f'Evaluated {sum(results.evaluation_status == "evaluated")} / {len(results)} runs')
    if len(summary):
        print(summary[['version', 'condition', 'recordings_evaluated', 'recordings_time_aligned',
                       'mae_bpm', 'within_5bpm_fraction', 'oracle_best_window_mae_bpm']]
              .to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    # Duration check: shows whether the PPG file covers much more than the video.
    per_file = results.drop_duplicates(['participant', 'condition'])
    if 'reference_minus_video_s' in per_file:
        long = per_file[per_file['reference_minus_video_s'] > 3]
        print(f'\nPPG files more than 3 s longer than their video: {len(long)} / {len(per_file)}')
        print(f'Unaligned recordings (whole-file median used): '
              f'{int((per_file["reference_window"] != "aligned").sum())}')
    print(f'\nEvaluation files saved to: {out}')
    print('oracle_best_window_* uses the reference to choose a window: diagnostic ONLY, not accuracy.')


if __name__ == '__main__':
    main()
