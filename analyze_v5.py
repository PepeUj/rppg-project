"""Analyze existing V5 rPPG results against contact-PPG BPM labels.

No videos are processed. The contact reference is used ONLY to evaluate
previously produced estimates, never to select a deployable BPM prediction.
"""


import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch


# ------------------------------------------------------------
# INPUT DATA AND REPRODUCIBILITY
# ------------------------------------------------------------
# V5 saves all processed POS/CHROM waveforms in rppg_signal.csv.
# evaluate.py saves the independent contact-PPG-derived reference BPM.
# This program only reads those existing files, so MediaPipe and the
# original MP4 recordings are not required for diagnostic analysis.
#
# We reconstruct result locations using participant + condition rather
# than trusting Windows absolute paths stored in the evaluation CSV.
SIGNAL_RE = re.compile(r'^(pos|chrom)_(combined|forehead|left_cheek|right_cheek)_rppg$')
CONDITIONS = ['rest', 'talking', 'post_movement']
METHODS = ['POS', 'CHROM']


def number(value):
    """Convert optional CSV fields to finite floats, otherwise NaN."""
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def is_accepted(value):
    """Support booleans and text representations from older result files."""
    return str(value).strip().lower() in ('true', '1', 'yes')


def choose_clean_interval(time, flags, min_seconds=4.0):
    """Identify the longest continuous unflagged portion of the recording.

    Do not concatenate clean regions: joining disjoint samples changes the
    timebase and creates spurious spectral components. Shorter than four
    seconds is considered insufficient for this exploratory analysis.
    """
    good = ~np.asarray(flags, dtype=bool)
    boundaries = np.diff(np.r_[False, good, False].astype(int))
    starts = np.flatnonzero(boundaries == 1)
    stops = np.flatnonzero(boundaries == -1)
    if len(time) < 3:
        return None
    dt = float(np.median(np.diff(time)))
    runs = [(int(s), int(e)) for s, e in zip(starts, stops)
            if (e - s) * dt >= min_seconds]
    return max(runs, key=lambda p: p[1] - p[0]) if runs else None


# ------------------------------------------------------------
# SPECTRAL CANDIDATE EXTRACTION
# ------------------------------------------------------------
# Analyze the same pulse band as V5 (0.7–3.0 Hz, or 42–180 BPM).
# Select the strongest spectral candidate from each method and ROI
# INDEPENDENTLY of the contact PPG.
#
# We also retain the top three candidate frequencies for diagnostics.
# If one is close to the reference, this means the frequency is present
# in the signal, NOT that a video-only algorithm could identify it.
# Zero-padding smooths frequency visualization, but does not create
# additional independent information in these short recordings.
def spectrum_candidates(values, fs, top_n=3):
    values = np.asarray(values, dtype=float)
    if len(values) < max(30, round(4 * fs)):
        return []
    if not np.isfinite(values).all() or np.std(values) < 1e-10:
        return []
    length = min(len(values), max(8, round(8 * fs)))
    f, p = welch(values, fs=fs, nperseg=length,
                 nfft=max(4096, length))
    mask = (f >= .7) & (f <= 3.)
    f, p = f[mask], p[mask]
    if len(p) < 3 or p.sum() <= 0:
        return []
    peaks, _ = find_peaks(p)
    peaks = np.unique(np.r_[peaks, 0, len(p) - 1])
    floor = float(np.median(p)) + 1e-15
    rows = []
    for idx in peaks:
        idx = int(idx)
        prominence = max(0., float((p[idx] - floor) / (p[idx] + floor)))
        local = np.abs(f - f[idx]) <= .15
        # These metrics are heuristics, not calibrated probabilities.
        concentration = float(np.trapz(p[local], f[local]) /
                              (np.trapz(p, f) + 1e-15))
        score = .55 * prominence + .45 * min(1., concentration)
        rows.append({'bpm': float(f[idx] * 60), 'score': float(score),
                     'prominence': prominence,
                     'concentration': concentration})
    return sorted(rows, key=lambda d: d['score'], reverse=True)[:top_n]


def collect_candidates(evaluation, results_root, near_tolerance=5.0):
    rows, missing = [], []
    versions = evaluation[evaluation['version'].astype(str).str.lower() == 'v5']
    for _, item in versions.iterrows():
        participant = str(item['participant'])
        condition = str(item['condition'])
        directory = results_root / 'individual' / participant / condition / 'v5'
        csv_path = directory / 'rppg_signal.csv'
        if not csv_path.is_file():
            missing.append(f'{participant}/{condition}: missing {csv_path}')
            continue
        try:
            data = pd.read_csv(csv_path)
            time = pd.to_numeric(data['time_s'], errors='coerce').to_numpy()
            if len(time) < 3 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                raise ValueError('Invalid time axis')
            fs = 1 / np.median(np.diff(time))
            flags = data.get('artifact_flag', pd.Series(False, index=data.index))
            flags = pd.to_numeric(flags, errors='coerce').fillna(1).to_numpy().astype(bool)
            clean = choose_clean_interval(time, flags)
            reference = number(item.get('reference_bpm'))
            for column in data.columns:
                match = SIGNAL_RE.match(column)
                if not match:
                    continue
                method, roi = match.group(1).upper(), match.group(2)
                values = pd.to_numeric(data[column], errors='coerce').to_numpy(dtype=float)
                for segment, window in [('full', (0, len(time))), ('clean', clean)]:
                    if window is None:
                        continue
                    s, e = window
                    peaks = spectrum_candidates(values[s:e], fs)
                    if not peaks:
                        continue
                    first = peaks[0]
                    # Diagnostic oracle: the contact PPG is used only to
                    # test whether ANY top-three candidate is near truth.
                    nearest = (min(peaks, key=lambda p: abs(p['bpm'] - reference))
                               if np.isfinite(reference) else None)
                    rows.append({
                        'participant': participant, 'condition': condition,
                        'method': method, 'roi': roi, 'segment': segment,
                        'segment_start_s': float(time[s]),
                        'segment_duration_s': float((e - s) / fs),
                        'reference_bpm': reference,
                        'peak1_bpm': first['bpm'], 'peak1_score': first['score'],
                        'peak1_prominence': first['prominence'],
                        'peak1_concentration': first['concentration'],
                        'peak1_abs_error_bpm': (abs(first['bpm'] - reference)
                                                if np.isfinite(reference) else np.nan),
                        'top3_bpm': ';'.join(f"{p['bpm']:.2f}" for p in peaks),
                        'oracle_top3_nearest_bpm': (nearest['bpm'] if nearest else np.nan),
                        'oracle_top3_min_error_bpm': (abs(nearest['bpm'] - reference)
                                                      if nearest else np.nan),
                        'oracle_top3_within_tolerance':
                            (bool(abs(nearest['bpm'] - reference) <= near_tolerance)
                             if nearest else False),
                    })
        except (KeyError, ValueError, OSError, pd.errors.ParserError) as exc:
            missing.append(f'{participant}/{condition}: {exc}')
    return pd.DataFrame(rows), missing


# ------------------------------------------------------------
# AGGREGATE PERFORMANCE / RELIABILITY
# ------------------------------------------------------------
# Compare accepted vs rejected estimates and evaluate confidence.
# The original candidate_bpm is retained even for rejected runs.
# The script never changes the original V5 results or thresholds.
def reliability_analysis(evaluation):
    d = evaluation[evaluation['version'].astype(str).str.lower() == 'v5'].copy()
    d['accepted'] = d['bpm_reliable'].map(is_accepted)
    d['reference_bpm'] = pd.to_numeric(d['reference_bpm'], errors='coerce')
    d['candidate'] = pd.to_numeric(d['candidate_bpm'], errors='coerce')
    d['confidence'] = pd.to_numeric(d['bpm_confidence'], errors='coerce')
    d['abs_error'] = (d['candidate'] - d['reference_bpm']).abs()
    d['error_gt_20bpm'] = d['abs_error'] > 20
    return d


def save_summary_plots(reliability, candidates, out):
    if not reliability.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for accepted, name in [(True, 'Accepted'), (False, 'Rejected')]:
            part = reliability[reliability['accepted'] == accepted]
            part = part.dropna(subset=['confidence', 'abs_error'])
            if not part.empty:
                ax.scatter(part['confidence'], part['abs_error'], label=f'{name} (n={len(part)})', alpha=.8)
        ax.axhline(10, linestyle='--', linewidth=1, color='gray', label='10 BPM error')
        ax.set(xlabel='V5 heuristic confidence (not a probability)',
               ylabel='Absolute BPM error',
               title='V5 confidence versus actual error')
        ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out / 'confidence_vs_error.png', dpi=170)
        plt.close(fig)

    if not candidates.empty:
        full = candidates[candidates['segment'] == 'full'].copy()
        summary = full.groupby(['method', 'roi'], as_index=False).agg(
            recordings=('peak1_bpm', 'size'),
            mae_bpm=('peak1_abs_error_bpm', 'mean'),
            oracle_top3_within_5bpm=('oracle_top3_within_tolerance', 'mean'))
        summary.to_csv(out / 'method_roi_summary.csv', index=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [f"{r.method}/{r.roi}" for r in summary.itertuples()]
        ax.bar(labels, summary['mae_bpm'])
        ax.tick_params(axis='x', rotation=35)
        ax.set(ylabel='MAE of independently chosen strongest peak (BPM)',
               title='POS vs CHROM by region — full recording')
        ax.grid(axis='y', alpha=.2)
        fig.tight_layout(); fig.savefig(out / 'method_roi_mae.png', dpi=170)
        plt.close(fig)

        paired = candidates.pivot_table(
            index=['participant', 'condition', 'method', 'roi'],
            columns='segment', values='peak1_abs_error_bpm', aggfunc='first')
        paired = paired.dropna(subset=['full', 'clean'], how='any')
        if not paired.empty:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(paired['full'], paired['clean'], alpha=.65)
            upper = max(5, float(np.nanmax(paired[['full', 'clean']].to_numpy())))
            ax.plot([0, upper], [0, upper], linestyle='--', color='gray')
            ax.set(xlabel='Full recording peak error (BPM)',
                   ylabel='Longest clean interval peak error (BPM)',
                   title=f'Artifact-free interval comparison (n={len(paired)})')
            ax.grid(alpha=.2)
            fig.tight_layout(); fig.savefig(out / 'full_vs_clean.png', dpi=170)
            plt.close(fig)
        return summary
    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path,
                        default=Path('results/summary/evaluation/evaluated_recordings.csv'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path, default=Path('results/summary/v5_analysis'))
    parser.add_argument('--near-bpm', type=float, default=5.0,
                        help='Diagnostic only: peak proximity to reference BPM')
    args = parser.parse_args()
    if not args.evaluation.is_file():
        parser.error(f'Missing evaluation file: {args.evaluation}')
    if args.near_bpm <= 0:
        parser.error('--near-bpm must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    evaluation = pd.read_csv(args.evaluation)
    necessary = {'participant','condition','version','reference_bpm',
                 'candidate_bpm','bpm_confidence','bpm_reliable'}
    if not necessary.issubset(evaluation.columns):
        parser.error(f'Evaluation CSV missing columns: {sorted(necessary - set(evaluation.columns))}')
    reliability = reliability_analysis(evaluation)
    reliability.to_csv(args.out / 'v5_reliability.csv', index=False)
    candidates, missing = collect_candidates(evaluation, args.results_root, args.near_bpm)
    if not candidates.empty:
        candidates.to_csv(args.out / 'v5_spectral_candidates.csv', index=False)
    summary = save_summary_plots(reliability, candidates, args.out)

    valid = reliability.dropna(subset=['reference_bpm', 'candidate'])
    accepted = valid[valid['accepted']]
    rejected = valid[~valid['accepted']]
    info = {
        'v5_recordings': int(len(reliability)),
        'candidate_coverage': int(len(valid)),
        'reliable_count': int(len(accepted)),
        'reliable_fraction_of_all': float(len(accepted)/len(reliability)) if len(reliability) else None,
        'all_candidate_mae_bpm': float(valid['abs_error'].mean()) if len(valid) else None,
        'accepted_mae_bpm': float(accepted['abs_error'].mean()) if len(accepted) else None,
        'rejected_candidate_mae_bpm': float(rejected['abs_error'].mean()) if len(rejected) else None,
        'accepted_error_over_20_bpm': int(accepted['error_gt_20bpm'].sum()),
        'recordings_with_saved_waveform': int(candidates[['participant','condition']].drop_duplicates().shape[0]) if not candidates.empty else 0,
        'full_method_roi_rows': int((candidates['segment']=='full').sum()) if not candidates.empty else 0,
        'missing_or_invalid_waveforms': missing,
        'warning': ('Oracle candidate proximity uses reference BPM for retrospective diagnosis ONLY. '
                    'It is not an unbiased prediction or deployable selection rule.'),
    }
    (args.out / 'analysis_summary.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))
    if not candidates.empty:
        print('\nFull-recording independent spectral estimates:')
        print(summary.to_string(index=False, float_format=lambda x:f'{x:.2f}'))
    if missing:
        print('\nMissing data:')
        for problem in missing[:8]:
            print(' -', problem)
        if len(missing)>8:
            print(f' ... and {len(missing)-8} more')
    print(f'\nOutputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()
