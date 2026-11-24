"""V6 remote PPG: consensus frequency clusters and temporal analysis.

Requires rppg_v4.py in the same folder. Uses V4's *unchanged* MediaPipe
facial ROIs, RGB extraction, face-mask visualizations and artifact detector.
Research-only algorithm: neither confidence nor BPM is clinically validated.
"""

# ------------------------------------------------------------
# VERSION 6 - PURPOSE AND DESIGN
# ------------------------------------------------------------
# V5 evaluates several POS/CHROM signals but ultimately favors
# individual high-scoring peaks. That can select a periodic artifact
# even when other ROIs support a different cardiac frequency.
#
# New in V6:
# 1. Collect several spectral candidates from each usable ROI/method.
# 2. Form frequency clusters from peaks within a BPM tolerance.
# 3. Score each cluster by peak quality and diversity of ROI/method
#    sources, rather than adding multiple votes from one waveform.
# 4. Select a per-window BPM and compare its stability over time.
# 5. Export candidate clusters and an explanatory selection log.
# 6. For longer recordings, report an evolving 8-second BPM timeline.
#
# An estimate remains exploratory. Cross-method agreement is NOT
# independent physiological evidence because all signals originate
# from the same video. Contact PPG is never used for peak selection.
#
# A 10-second video may have only a few heavily overlapping windows.
# A 60-second video provides many more windows and more opportunities
# to recognize unstable estimates and measure changing heart rate.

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


# ------------------------------------------------------------
# CONSENSUS FREQUENCY CLUSTERING - NEW IN V6
# ------------------------------------------------------------
# Each source (POS or CHROM on one ROI) provides up to three candidate
# peaks. We cluster nearby candidates but allow each source at most
# ONE vote per cluster. A dense collection of peaks from one source
# must not overwhelm a cluster with support from several sources.
#
# Rather than counting every candidate indiscriminately, clusters
# are built around each observed frequency. Each proposed cluster
# retains the highest-scoring nearby candidate per source.
#
# Scoring rewards: average spectral peak quality, agreement between
# distinct ROIs, and agreement between POS and CHROM. Scores remain
# heuristic; they are NOT calibrated probabilities of correctness.
def consensus_clusters(candidates, tolerance_bpm=8.0):
    if not candidates:
        return []
    if tolerance_bpm <= 0:
        raise ValueError('Cluster tolerance must be positive')
    unique_sources = {(c['method'], c['roi']) for c in candidates}
    unique_rois = {c['roi'] for c in candidates}
    unique_methods = {c['method'] for c in candidates}
    clusters = []
    for anchor in candidates:
        nearby = [c for c in candidates
                  if abs(c['bpm'] - anchor['bpm']) <= tolerance_bpm]
        by_source = {}
        for c in nearby:
            key = (c['method'], c['roi'])
            if key not in by_source or c['score'] > by_source[key]['score']:
                by_source[key] = c
        group = list(by_source.values())
        weights = np.array([max(.001, c['score']) for c in group])
        freqs = np.array([c['bpm'] for c in group])
        centroid = float(np.average(freqs, weights=weights))
        quality = float(np.average(weights))
        sources = len(group)
        roi_support = len({c['roi'] for c in group})
        method_support = len({c['method'] for c in group})
        support_fraction = sources / max(1, len(unique_sources))
        roi_fraction = roi_support / max(1, len(unique_rois))
        method_fraction = method_support / max(1, len(unique_methods))
        dispersion = float(np.sqrt(np.average((freqs-centroid)**2, weights=weights)))
        tightness = max(0., 1. - dispersion / tolerance_bpm)
        # Equal opportunities for sources, with a useful penalty for
        # a frequency appearing in only one method / one facial ROI.
        score = float(np.clip(.40*quality + .25*support_fraction +
                              .15*roi_fraction + .10*method_fraction +
                              .10*tightness, 0., 1.))
        strongest = max(group, key=lambda c: c['score'])
        clusters.append({
            'bpm': centroid, 'score': score, 'peak_quality': quality,
            'support_sources': sources, 'support_rois': roi_support,
            'support_methods': method_support, 'dispersion_bpm': dispersion,
            'method': strongest['method'], 'roi': strongest['roi'],
            'members': [dict(c) for c in group]
        })

    # Different anchors frequently produce the same source cluster.
    # Retain the best-supported representative within 2 BPM.
    clusters.sort(key=lambda c: c['score'], reverse=True)
    distinct = []
    for c in clusters:
        if not any(abs(c['bpm']-d['bpm']) < 2.0 for d in distinct):
            distinct.append(c)
    return distinct


# ------------------------------------------------------------
# ARTIFACT-AWARE, WINDOWED CONSENSUS
# ------------------------------------------------------------
# A window is considered acceptable only if artifact coverage is
# below the requested threshold. We still save a diagnostic candidate
# if no window is acceptable; we never label that fallback reliable.
#
# The top two clusters and their score margin are saved to show
# whether the selected peak had a credible alternative.
def analyze_windows(signals, fs, artifact, max_flag_fraction=.30,
                    cluster_tolerance_bpm=8.0, window_seconds=8.0,
                    step_seconds=1.0):
    windows = []
    for start, stop in window_bounds(len(artifact), fs, window_seconds, step_seconds):
        flagged_fraction = float(np.mean(artifact[start:stop]))
        candidates = []
        for (method, roi), signal in signals.items():
            for peak in spectral_candidates(signal[start:stop], fs):
                candidates.append(dict(peak, method=method, roi=roi))
        ranked = consensus_clusters(candidates, cluster_tolerance_bpm)
        selected = ranked[0] if ranked else None
        margin = float(ranked[0]['score']-ranked[1]['score']) if len(ranked)>1 else None
        windows.append({
            'start': start, 'stop': stop, 'artifact_fraction': flagged_fraction,
            'accepted': bool(selected is not None and flagged_fraction <= max_flag_fraction),
            'candidate': selected, 'clusters': ranked[:5], 'cluster_margin': margin
        })
    return windows


# ------------------------------------------------------------
# RECORDING-LEVEL BPM AND RELIABILITY - NEW IN V6
# ------------------------------------------------------------
# For 10-second clips, a recording-level BPM is the most meaningful
# number. For longer clips, this is the MEDIAN heart rate over time,
# not a claim that the participant's BPM remained constant.
#
# Aggregate clusters over the accepted windows using a weighted
# median. Reject unreliable estimates if windows conflict, if most
# windows are flagged, or if cluster agreement is weak.
#
# Reliability is a conservative research heuristic. Report coverage
# and errors for accepted/rejected samples separately.
def weighted_median(values, weights):
    order = np.argsort(values)
    ordered_values = np.asarray(values)[order]
    ordered_weights = np.asarray(weights)[order]
    return float(ordered_values[np.searchsorted(
        np.cumsum(ordered_weights), ordered_weights.sum()/2., side='left')])


def summarize_windows(windows, fs, threshold=.68):
    accepted = [w for w in windows if w['accepted']]
    candidates = [w for w in windows if w['candidate'] is not None]
    eligible = accepted if accepted else candidates
    if not eligible:
        return {'candidate_bpm': None, 'rppg_estimated_bpm': None,
                'reliable_bpm': None, 'bpm_confidence': 0.,
                'bpm_reliable': False, 'selected_method': None,
                'selected_roi': None, 'valid_window_fraction': 0.,
                'bpm_window_spread': None, 'estimate_source': 'none',
                'median_cluster_sources': 0, 'median_cluster_rois': 0,
                'median_cluster_methods': 0}

    values = np.array([w['candidate']['bpm'] for w in eligible])
    weights = np.array([max(.01, w['candidate']['score']) *
                        max(.01, 1.-w['artifact_fraction']) for w in eligible])
    central = weighted_median(values, weights)
    spread = float(np.median(np.abs(values-central)))
    strength = float(np.average([w['candidate']['score'] for w in eligible], weights=weights))
    fraction = len(accepted)/max(1, len(windows))
    cross_roi = float(np.mean([w['candidate']['support_rois'] >= 2 for w in eligible]))
    cross_method = float(np.mean([w['candidate']['support_methods'] >= 2 for w in eligible]))
    # Favor stable, multi-source peaks without treating these as
    # independent measurements of cardiac activity.
    confidence = float(np.clip(.40*strength + .20*min(1., fraction) +
                               .20*max(0.,1.-spread/15.) +
                               .10*cross_roi + .10*cross_method, 0., 1.))
    # Long-term heart rates can genuinely change: use a smoothness
    # threshold for SHORT records, and do not require constant BPM
    # across an entire 60-second recording.
    reliable = bool(len(accepted) >= 2 and fraction >= .5 and
                    strength >= .48 and confidence >= threshold and
                    cross_roi >= .5 and cross_method >= .5 and
                    (spread <= 12. or len(windows) >= 20))
    representative = min(eligible, key=lambda w: (
        abs(w['candidate']['bpm']-central), w['artifact_fraction']))['candidate']
    return {
        'candidate_bpm': central, 'rppg_estimated_bpm': central,
        'reliable_bpm': central if reliable else None,
        'bpm_confidence': confidence, 'bpm_reliable': reliable,
        'selected_method': representative['method'],
        'selected_roi': representative['roi'],
        'valid_window_fraction': float(fraction),
        'bpm_window_spread': spread,
        'estimate_source': 'accepted_windows' if accepted else 'fallback_flagged_windows',
        'median_cluster_sources': float(np.median([w['candidate']['support_sources'] for w in eligible])),
        'median_cluster_rois': float(np.median([w['candidate']['support_rois'] for w in eligible])),
        'median_cluster_methods': float(np.median([w['candidate']['support_methods'] for w in eligible])),
    }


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
           title='V6: POS vs CHROM (shading = potential artifact)')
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
           title='V6: POS and CHROM pulse-band spectra', xlim=(42, 180))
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
    parser.add_argument('--confidence-threshold', type=float, default=.68)
    parser.add_argument('--cluster-tolerance-bpm', type=float, default=8., help='Max BPM separation between cluster anchor and peak')
    parser.add_argument('--window-seconds', type=float, default=8., help='Window duration; 8s recommended for short recordings')
    parser.add_argument('--step-seconds', type=float, default=1., help='BPM timeline update interval')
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
    if args.cluster_tolerance_bpm <= 0 or args.window_seconds < 4 or args.step_seconds <= 0:
        parser.error('Cluster tolerance and step must be positive; window >= 4 seconds')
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
                              args.max_artifact_fraction, args.cluster_tolerance_bpm,
                              args.window_seconds, args.step_seconds)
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
        row['cluster_margin'] = w['cluster_margin']
        row['top_clusters'] = [{k: v for k, v in cluster.items() if k != 'members'}
                               for cluster in w['clusters']]
        if candidate:
            row.update({k: v for k, v in candidate.items() if k != 'members'})
            end = w['stop']-1
            candidate_timeline[end] = candidate['bpm']
            confidence_timeline[end] = candidate['score']
            # Window-level reliability is explicitly a provisional heuristic.
            if (w['accepted'] and summary['bpm_reliable'] and
                    candidate['score'] >= .48):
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
    # Preserve a per-window trace for long videos and retrospective audits.
    pd.DataFrame([{k: v for k, v in row.items() if k != 'top_clusters'}
                  for row in window_records]).to_csv(out/'window_estimates.csv', index=False)
    for (method, roi), waveform in signals.items():
        data[f'{method.lower()}_{roi}_rppg'] = waveform
    for key in ('brightness_change', 'face_displacement', 'brightness_flag',
                'motion_flag', 'missing_landmarks_or_roi_flag', 'artifact_flag', 'legacy_v4_artifact_flag', 'valid_roi_count'):
        data[key] = artifact[key]

    metrics = {'version': 'v6', 'video_sampling_hz': float(fs),
               'video_duration_s': float(t[-1]-t[0]),
               'face_detection_fraction': float(np.mean(detected)),
               'skin_tone_self_reported': args.skin_tone,
               'artifact_flag_fraction': float(np.mean(artifact['artifact_flag'])),
               'legacy_v4_artifact_flag_fraction': float(np.mean(artifact['legacy_v4_artifact_flag'])),
               'available_rois': available_rois,
               'missing_all_rois_fraction': float(np.mean(missing)),
               **summary,
               'roi_method_note': 'Consensus clusters selected from video only; reference PPG not used.',
               'cluster_tolerance_bpm': args.cluster_tolerance_bpm,
               'window_seconds': args.window_seconds, 'step_seconds': args.step_seconds,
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
        ax.plot(t, v4.zscore(signal), label='V6 rPPG')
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
