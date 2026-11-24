"""V5 remote PPG: POS/CHROM comparison, motion-aware confidence and BPM export.

Requires rppg_v4.py in the same folder. Uses V4's *unchanged* MediaPipe
facial ROIs, RGB extraction, face-mask visualizations and artifact detector.
Research-only algorithm: neither confidence nor BPM is clinically validated.
"""

# ------------------------------------------------------------
# VERSION 5 - PURPOSE AND DESIGN
# ------------------------------------------------------------
# Our 36-recording evaluation showed a substantial negative BPM bias.
# Selecting the largest spectral peak can select motion or illumination
# fluctuations instead of the cardiac component.
#
# New in V5:
# 1. Compare POS and CHROM on exactly the same V4 RGB measurements.
# 2. Inspect spectral peaks, not just the largest single frequency bin.
# 3. Search for agreement across facial regions and extraction methods.
# 4. Penalize periods of suspicious motion or brightness changes.
# 5. Export an exploratory confidence score and a reliability decision.
# 6. Save a recording-level candidate BPM plus a cautious, window-based BPM
#    timeline; a rejected result is NaN rather than an invented estimate.
#
# IMPORTANT: The candidate BPM is still saved even if unreliable. This
# prevents the evaluation from quietly ignoring difficult recordings.
# The contact PPG is NEVER used to choose method, ROI or spectral peak.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch

# Import V4 functionality rather than copying several hundred lines.
# Put this file next to the existing, unchanged rppg_v4.py.
import rppg_v4 as v4


# ------------------------------------------------------------
# CHROM - CHROMINANCE-BASED rPPG EXTRACTION
# ------------------------------------------------------------
# POS and CHROM project normalized RGB into different chrominance axes.
# Both reduce some common brightness changes, but neither can fully
# eliminate motion, auto-exposure or skin-mask contamination.
#
# CHROM (de Haan & Jeanne style):
#   X = 3 R - 2 G
#   Y = 1.5 R + G - 1.5 B
#   H = X - std(X)/std(Y) * Y
#
# The RGB channels are mean-normalized inside every overlapping window.
# The windowed signals are mean-centered and overlap-added. We use the
# same window duration as POS to keep comparison reasonably controlled.
def chrom(rgb, fs, window_sec=1.6):
    rgb = np.asarray(rgb, dtype=float)
    length = max(8, round(fs * window_sec))
    if len(rgb) < length:
        raise ValueError('Video shorter than CHROM window')
    output = np.zeros(len(rgb), dtype=float)
    weights = np.zeros(len(rgb), dtype=float)
    for start in range(len(rgb) - length + 1):
        window = rgb[start:start + length].T
        normalized = window / np.maximum(window.mean(axis=1, keepdims=True), 1e-8)
        red, green, blue = normalized
        x = 3.0 * red - 2.0 * green
        y = 1.5 * red + green - 1.5 * blue
        h = x - np.std(x) / (np.std(y) + 1e-8) * y
        h -= h.mean()
        output[start:start + length] += h
        weights[start:start + length] += 1
    return output / np.maximum(weights, 1)


# ------------------------------------------------------------
# SPECTRAL PEAK CANDIDATES AND QUALITY
# ------------------------------------------------------------
# Use Welch's power spectral density within 0.7-3 Hz (42-180 BPM).
# Zero-padding refines the displayed peak's frequency interpolation,
# but does NOT add information or improve true frequency resolution.
#
# Candidate score combines:
# - Local peak prominence, relative to the in-band spectrum.
# - Power around the peak, relative to total cardiac-band power.
# - Agreement with candidates in other methods and facial regions.
#
# A narrow peak can still be a periodic artifact. Thus these are
# research heuristics, NOT probabilities of a correct heart rate.
def spectral_candidates(signal, fs, low=0.7, high=3.0, top_n=3):
    signal = np.asarray(signal, dtype=float)
    if len(signal) < max(30, round(4 * fs)) or np.std(signal) < 1e-10:
        return []
    segment = min(len(signal), round(8 * fs))
    frequencies, power = welch(signal, fs=fs, nperseg=segment,
                               nfft=max(4096, segment))
    band = (frequencies >= low) & (frequencies <= high)
    f, p = frequencies[band], power[band]
    if len(p) < 3 or p.sum() <= 0:
        return []
    peaks, _ = find_peaks(p, prominence=0)
    # Boundary bins may be relevant; allow them for diagnosis, but
    # avoid giving them special treatment just because of the cut-off.
    peaks = np.unique(np.r_[peaks, 0, len(p)-1]).astype(int)
    band_total = np.trapz(p, f) + 1e-15
    floor = float(np.median(p) + 1e-15)
    candidates = []
    for index in peaks:
        local = np.abs(f-f[index]) <= 0.15
        concentration = float(np.trapz(p[local], f[local]) / band_total)
        # Compare peak against median background in the same passband.
        prominence = float(max(0., (p[index] - floor)) / (p[index] + floor))
        score = .55 * prominence + .45 * min(1., concentration)
        candidates.append({'bpm': float(f[index]*60), 'score': float(score),
                           'prominence': prominence,
                           'concentration': concentration})
    return sorted(candidates, key=lambda c: c['score'], reverse=True)[:top_n]


# ------------------------------------------------------------
# ARTIFACT-AWARE ANALYSIS WINDOWS
# ------------------------------------------------------------
# Do NOT delete flagged samples and concatenate the remaining signal;
# that would distort time and create artificial frequency components.
#
# Instead, evaluate complete ~8 s windows and record how much of each
# window was flagged by V4. Only the least-contaminated windows are
# used for the recording-level estimate, subject to a minimum duration.
#
# On short ~10 s recordings, consecutive windows overlap heavily.
# Their agreement is useful as a heuristic, NOT independent evidence.
def window_bounds(n, fs, seconds=8, step_seconds=1):
    length = min(n, max(round(4*fs), round(seconds*fs)))
    step = max(1, round(step_seconds*fs))
    if n < round(4*fs):
        return []
    starts = list(range(0, n-length+1, step))
    last = n-length
    if last not in starts:
        starts.append(last)
    return [(s, s+length) for s in sorted(set(starts))]


def candidate_consensus(candidates, max_difference_bpm=12):
    """Choose a candidate supported by other ROIs / methods, video only."""
    if not candidates:
        return None
    scored = []
    for c in candidates:
        # Reward distinct method/ROI sources rather than many nearby
        # peaks from one source.
        agreement_sources = {
            (other['method'], other['roi'])
            for other in candidates
            if other is not c and abs(other['bpm']-c['bpm']) <= max_difference_bpm
        }
        cross_method = any(m != c['method'] for m, _ in agreement_sources)
        cross_roi = any(r != c['roi'] for _, r in agreement_sources)
        consensus = min(1., len(agreement_sources)/3.)
        # Agreement supplements, rather than replaces, peak quality.
        total = .60*c['score'] + .25*consensus + .075*cross_method + .075*cross_roi
        scored.append((total, consensus, c))
    score, agreement, chosen = max(scored, key=lambda item: item[0])
    return dict(chosen, combined_score=float(min(1., score)),
                agreement=float(agreement))


def analyze_windows(signals, fs, artifact, max_flag_fraction=.30):
    """Score all windows, retaining poor-quality candidates for diagnosis.

    A flagged window still has a candidate, but is not eligible for a
    reliability-qualified estimate. This prevents a completely flagged
    video from producing no useful diagnostic information at all.
    """
    windows = []
    for start, stop in window_bounds(len(artifact), fs):
        flagged_fraction = float(np.mean(artifact[start:stop]))
        candidates = []
        for (method, roi), signal in signals.items():
            for peak in spectral_candidates(signal[start:stop], fs):
                candidates.append(dict(peak, method=method, roi=roi))
        chosen = candidate_consensus(candidates)
        windows.append({
            'start': start, 'stop': stop,
            'artifact_fraction': flagged_fraction,
            'accepted': bool(chosen is not None and
                             flagged_fraction <= max_flag_fraction),
            'candidate': chosen,
        })
    return windows


# ------------------------------------------------------------
# EXPERIMENTAL BPM CONFIDENCE - NEW IN V5
# ------------------------------------------------------------
# A 0-1 score is convenient for ranking, but is NOT a calibrated
# probability that the estimated BPM is correct. The cutoffs below
# are deliberately conservative starting points. Tune them only on
# development participants, not on the final evaluation participants.
#
# Reliability requires enough clean windows and a reasonably strong,
# repeatable peak. The script records both the unconstrained candidate
# and the reliability-qualified BPM. A failed/rejected case must be
# counted in the final evaluation's coverage statistics.
def summarize_windows(windows, fs, threshold=.60):
    # Only windows passing the artifact criterion may support reliability.
    accepted = [w for w in windows if w['accepted']]
    candidates = [w for w in windows if w['candidate'] is not None]
    eligible = accepted if accepted else candidates

    if not eligible:
        return {'candidate_bpm': None, 'rppg_estimated_bpm': None,
                'reliable_bpm': None, 'bpm_confidence': 0.,
                'bpm_reliable': False, 'selected_method': None,
                'selected_roi': None, 'valid_window_fraction': 0.,
                'bpm_window_spread': None, 'estimate_source': 'none'}

    # In fallback mode, prefer lower-artifact windows; always disclose
    # that these are diagnostic estimates, NOT reliable measurements.
    values = np.array([w['candidate']['bpm'] for w in eligible])
    weights = np.array([
        max(.01, w['candidate']['combined_score']) *
        max(.01, 1. - w['artifact_fraction'])
        for w in eligible
    ])
    # Use weighted median rather than average to resist one outlier.
    ordering = np.argsort(values)
    ordered_values, ordered_weights = values[ordering], weights[ordering]
    index = np.searchsorted(np.cumsum(ordered_weights), ordered_weights.sum()/2.)
    central = float(ordered_values[min(index, len(ordered_values)-1)])
    spread = float(np.median(np.abs(values-central)))
    peak_strength = float(np.average(
        [w['candidate']['combined_score'] for w in eligible], weights=weights))
    clean_fraction = len(accepted) / max(1, len(windows))
    confidence = float(np.clip(.55*peak_strength +
                               .25*max(0., 1.-spread/20.) +
                               .20*clean_fraction, 0., 1.))
    reliable = bool(len(accepted) >= 2 and clean_fraction >= .5 and
                    spread <= 12. and confidence >= threshold)
    chosen_window = min(eligible, key=lambda w: (
        abs(w['candidate']['bpm'] - central), w['artifact_fraction']))
    chosen = chosen_window['candidate']
    return {'candidate_bpm': central,
            'rppg_estimated_bpm': central,  # diagnostic value for full-coverage MAE
            'reliable_bpm': central if reliable else None,
            'bpm_confidence': confidence,
            'bpm_reliable': reliable,
            'selected_method': chosen['method'],
            'selected_roi': chosen['roi'],
            'valid_window_fraction': float(clean_fraction),
            'bpm_window_spread': spread,
            'estimate_source': 'accepted_windows' if accepted else 'fallback_flagged_windows'}


# ------------------------------------------------------------
# PLOTS AND PER-FRAME OUTPUT
# ------------------------------------------------------------
# Export all POS/CHROM ROI waveforms for later diagnostics.
# Each row corresponds to a video frame, but the BPM estimate comes
# from multiple seconds of data, never a single video frame.
# The time-local BPM is held constant for the window ending at time t;
# if no complete acceptable window covers t, export NaN.
def save_comparison(times, signals, summary, artifact_flags, out):
    fig, ax = plt.subplots(figsize=(12, 4))
    for method in ('POS', 'CHROM'):
        key = (method, summary.get('selected_roi'))
        if key in signals:
            ax.plot(times, v4.zscore(signals[key]), lw=1.2,
                    label=f'{method} - {key[1]}')
    v4.mark_flagged_intervals(ax, times, artifact_flags)
    ax.set(xlabel='Video time (s)', ylabel='Normalized amplitude',
           title='V5: POS vs CHROM (shading = potential artifact)')
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    else:
        ax.text(.5, .5, 'No selectable waveform', ha='center', va='center',
                transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=170)
    plt.close(fig)


def save_method_spectra(signals, fs, out):
    fig, ax = plt.subplots(figsize=(12, 4))
    for (method, roi), signal in signals.items():
        f, p = welch(signal, fs=fs, nperseg=min(len(signal), round(8*fs)))
        mask = (f >= .7) & (f <= 3.)
        if np.any(mask) and np.sum(p[mask]) > 0:
            ax.plot(f[mask]*60, p[mask]/np.sum(p[mask]),
                    label=f'{method} / {roi}', alpha=.85)
    ax.set(xlabel='Frequency (BPM)', ylabel='Normalized spectral power per bin',
           title='V5: POS and CHROM pulse-band spectra', xlim=(42, 180))
    ax.grid(alpha=.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'method_spectra.png', dpi=170)
    plt.close(fig)


# ------------------------------------------------------------
# MAIN - DROP-IN COMMAND-LINE INTERFACE FOR BATCH_PROCESS.PY
# ------------------------------------------------------------
# All previous batch flags remain supported. Optional contact-PPG
# plots require a verified sampling frequency or a timestamp column.
# Without the real timebase, we deliberately avoid signal alignment.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--out', default='results')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--skin-tone', choices=['I','II','III','IV','V','VI','unknown'], default='unknown')
    parser.add_argument('--confidence-threshold', type=float, default=.60)
    parser.add_argument('--max-artifact-fraction', type=float, default=.30)
    parser.add_argument('--ppg', help='Optional reference contact PPG CSV; visualization only')
    parser.add_argument('--ppg-column', default='PPG_Signal')
    parser.add_argument('--ppg-fs', type=float)
    parser.add_argument('--ppg-time-column')
    parser.add_argument('--manual-offset', type=float)
    parser.add_argument('--max-shift', type=float, default=5.)
    args = parser.parse_args()
    if not (0 <= args.confidence_threshold <= 1 and 0 <= args.max_artifact_fraction <= 1):
        parser.error('Thresholds must be between 0 and 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Reuse V4 geometry, motion estimation and three reference plots.
    t, rgb, detected, fs, roi_rgb, diagnostic, motion = v4.extract_rgb(args.video, args.stride)
    artifact = v4.detect_artifacts(t, roi_rgb, motion, fs)

    # ------------------------------------------------------------
    # V5 ARTIFACT-FLAG FIX
    # ------------------------------------------------------------
    # V4 used OR over every ROI's missing-frame mask. Consequently,
    # a forehead patch that is too small to yield pixels could mark
    # EVERY frame as unusable even when cheek measurements are valid.
    # V5 rejects a frame for missing data only when the face is not
    # detected OR no eligible ROI is valid. Partial ROI failures are
    # retained separately as a diagnostic count.
    # Motion and brightness thresholds remain unchanged from V4.
    available_rois = [name for name, values in roi_rgb.items()
                      if values is not None]
    if not available_rois:
        raise ValueError('No facial region has enough valid samples')
    validity = np.column_stack([
        motion['region_valid'][name] for name in available_rois
    ])
    valid_roi_count = validity.sum(axis=1)
    missing = ~detected | (valid_roi_count == 0)
    artifact['legacy_v4_artifact_flag'] = artifact['artifact_flag'].copy()
    artifact['missing_landmarks_or_roi_flag'] = missing
    artifact['artifact_flag'] = (
        artifact['brightness_flag'] | artifact['motion_flag'] | missing
    )
    artifact['valid_roi_count'] = valid_roi_count

    v4.save_face_regions(diagnostic, out/'face_regions.png')
    v4.save_rgb_signals(t, rgb, roi_rgb, out/'rgb_signals.png', artifact)
    v4.save_artifact_diagnostics(t, artifact, out/'artifact_diagnostics.png')

    # Both algorithms process every usable ROI. The combined V4 RGB
    # is also included as a candidate, rather than assumed superior.
    traces = {'combined': rgb, **{k: v for k, v in roi_rgb.items() if v is not None}}
    signals = {}
    for roi, values in traces.items():
        for method, extractor in [('POS', v4.pos), ('CHROM', chrom)]:
            signals[(method, roi)] = v4.bandpass(extractor(values, fs), fs)

    windows = analyze_windows(signals, fs, artifact['artifact_flag'],
                              args.max_artifact_fraction)
    summary = summarize_windows(windows, fs, args.confidence_threshold)
    selected_method = summary['selected_method'] or 'POS'
    selected_roi = summary['selected_roi'] or 'combined'
    signal = signals[(selected_method, selected_roi)]
    save_comparison(t, signals, summary, artifact['artifact_flag'], out)
    save_method_spectra(signals, fs, out)

    # Record per-window estimates at the ending frame only, then keep
    # them available through the next window. First samples are NaN.
    candidate_timeline = np.full(len(t), np.nan)
    reliable_timeline = np.full(len(t), np.nan)
    confidence_timeline = np.full(len(t), np.nan)
    window_records = []
    for w in windows:
        candidate = w['candidate']
        row = {'start_s': float(t[w['start']]), 'end_s': float(t[w['stop']-1]),
               'artifact_fraction': w['artifact_fraction']}
        row['accepted'] = bool(w['accepted'])
        if candidate:
            row.update(candidate)
            end = w['stop']-1
            candidate_timeline[end] = candidate['bpm']
            confidence_timeline[end] = candidate['combined_score']
            # Window-level reliability is explicitly a provisional heuristic.
            if (w['accepted'] and summary['bpm_reliable'] and
                    candidate['combined_score'] >= args.confidence_threshold):
                reliable_timeline[end] = candidate['bpm']
        window_records.append(row)
    for arr in (candidate_timeline, reliable_timeline, confidence_timeline):
        good = np.flatnonzero(np.isfinite(arr))
        if len(good):
            for i in range(good[0]+1, len(arr)):
                if not np.isfinite(arr[i]):
                    arr[i] = arr[i-1]

    data = pd.DataFrame({'time_s': t, 'rppg': signal,
                         'rppg_normalized': v4.zscore(signal),
                         'face_detected': detected,
                         'selected_roi': selected_roi,
                         'selected_method': selected_method,
                         'candidate_bpm': candidate_timeline,
                         'estimated_bpm': reliable_timeline,
                         'bpm_confidence': confidence_timeline,
                         'bpm_reliable': np.isfinite(reliable_timeline)})
    for (method, roi), waveform in signals.items():
        data[f'{method.lower()}_{roi}_rppg'] = waveform
    for key in ('brightness_change', 'face_displacement', 'brightness_flag',
                'motion_flag', 'missing_landmarks_or_roi_flag', 'artifact_flag', 'legacy_v4_artifact_flag', 'valid_roi_count'):
        data[key] = artifact[key]

    metrics = {'version': 'v5', 'video_sampling_hz': float(fs),
               'video_duration_s': float(t[-1]-t[0]),
               'face_detection_fraction': float(np.mean(detected)),
               'skin_tone_self_reported': args.skin_tone,
               'artifact_flag_fraction': float(np.mean(artifact['artifact_flag'])),
               'legacy_v4_artifact_flag_fraction': float(np.mean(artifact['legacy_v4_artifact_flag'])),
               'available_rois': available_rois,
               'missing_all_rois_fraction': float(np.mean(missing)),
               **summary,
               'roi_method_note': 'Selected from video only; reference PPG not used.',
               'reliability_note': 'Experimental quality heuristic, not a calibrated probability.',
               'window_records': window_records}
    # Optional contact waveform overlay uses V4's offset convention.
    if args.ppg:
        tp, xp = v4.load_reference(args.ppg, args.ppg_column, args.ppg_fs,
                                   args.ppg_time_column)
        grid = np.arange(tp[0], tp[-1], 1/fs)
        if len(grid) < round(fs*5):
            raise ValueError('Reference PPG too short (<5s)')
        ref = v4.bandpass(np.interp(grid, tp, xp), fs)
        shift, corr = (v4.align_signals(t, signal, grid, ref, fs, args.max_shift)
                       if args.manual_offset is None else (args.manual_offset, None))
        aligned = np.interp(t-shift, grid, v4.zscore(ref), left=np.nan, right=np.nan)
        data['aligned_reference_ppg_normalized'] = aligned
        metrics.update({'estimated_offset_video_minus_ppg_s': float(shift),
                        'alignment_correlation': corr,
                        'alignment_note': 'Periodic signals may yield ambiguous alignment.'})
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(t, v4.zscore(signal), label='V5 rPPG')
        ax.plot(t, aligned, label='Reference contact PPG', alpha=.7)
        ax.legend(); ax.set(xlabel='Video time (s)', ylabel='Normalized amplitude')
        fig.tight_layout(); fig.savefig(out/'contact_comparison.png', dpi=170)
        plt.close(fig)
    data.to_csv(out/'rppg_signal.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                    encoding='utf-8')
    print(json.dumps({k: v for k, v in metrics.items() if k != 'window_records'}, indent=2))
    print(f'Outputs saved to {out}')


if __name__ == '__main__':
    main()
