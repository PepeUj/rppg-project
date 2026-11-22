"""Offline face-video remote PPG research baseline (POS method)."""

# ------------------------------------------------------------
# REMOTE PHOTOPLETHYSMOGRAPHY (rPPG) - VERSION 2
# ------------------------------------------------------------
# Estimate pulse-related changes in skin color from a facial video.
#
# Processing pipeline:
# 1. Use MediaPipe Face Mesh to detect facial landmarks.
# 2. Extract RGB measurements separately from forehead and cheeks.
# 3. Apply the POS algorithm and a band-pass filter to each region.
# 4. Estimate the spectral concentration of each region's waveform.
# 5. Select the region with the strongest pulse-like periodicity.
# 6. Retain the combined-region V1 signal for comparison.
# 7. Optionally synchronize with an independently recorded contact PPG.
#
# V2 improvement: regions are evaluated independently, rather than
# mixing all three facial regions before estimating rPPG.
# IMPORTANT: A concentrated spectral peak is not proof of a real pulse.
# Skin tone is currently metadata, not an algorithm correction factor.
# Research software only; not for clinical or diagnostic use.
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
# Render plots to files even when running without a graphical desktop.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, welch, correlate, correlation_lags, detrend

# MediaPipe Face Mesh provides landmark indices that move with the face.
# Each list defines a polygon around a skin region (region of interest, ROI).
# Using facial landmarks keeps masks attached to the same approximate
# facial areas even when the participant moves slightly.
REGIONS = {
    'forehead': [10, 67, 109, 108, 151, 337, 338, 297],
    'left_cheek': [50, 101, 118, 119, 100, 126, 209, 49],
    'right_cheek': [280, 330, 347, 348, 329, 355, 429, 279],
}

# ------------------------------------------------------------
# FACIAL DETECTION AND RGB EXTRACTION - V2
# ------------------------------------------------------------
# Read video frames and detect the face using MediaPipe Face Mesh.
#
# Instead of producing only one combined RGB signal (V1), V2 keeps:
# - One RGB time series for the forehead
# - One RGB time series for the left cheek
# - One RGB time series for the right cheek
# - The original combined RGB series for baseline comparison
#
# For every frame and ROI:
# 1. Convert the frame from BGR (OpenCV) to RGB (MediaPipe).
# 2. Find the ROI polygon using facial landmark coordinates.
# 3. Mask its interior and shrink the boundary to avoid hair/edges.
# 4. Reject nearly black and saturated pixels.
# 5. Take the median R, G and B intensities across valid pixels.
#
# If an ROI is absent in some frames, valid values are interpolated.
# An ROI missing in >=30% of frames is excluded from V2 selection.
# stride=1 processes every frame; higher strides reduce processing
# effort and the effective signal sampling frequency.
def extract_rgb(video, stride=1):
    """Return combined RGB and separate ROI RGB traces (with detection masks)."""
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Video FPS unavailable')
    if stride < 1:
        raise ValueError('stride must be >= 1')

    # Store the V1-style combined trace and the V2 ROI traces separately.
    # region_valid tracks whether each region had enough usable pixels.
    times, combined, valid = [], [], []
    region_rgb = {name: [] for name in REGIONS}
    region_valid = {name: [] for name in REGIONS}

    try:
        with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1,
                refine_landmarks=False, min_detection_confidence=.5,
                min_tracking_confidence=.5) as mesh:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride:
                    idx += 1
                    continue
                times.append(idx / fps)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb_frame)
                pts = (result.multi_face_landmarks[0].landmark
                       if result.multi_face_landmarks else None)
                h, w = rgb_frame.shape[:2]
                # ``available`` collects usable ROI observations for the
                # legacy V1 combination; V2 also retains each ROI separately.
                available = []
                for name, indices in REGIONS.items():
                    value = np.full(3, np.nan)
                    # A missing face yields NaNs rather than fake RGB samples.
                    if pts is not None:
                        polygon = np.array([
                            [round(pts[i].x * w), round(pts[i].y * h)]
                            for i in indices], dtype=np.int32)
                        mask = np.zeros((h, w), dtype=np.uint8)
                        # Fill the facial polygon, then erode the border so
                        # skin near hair/background edges contributes less.
                        cv2.fillPoly(mask, [polygon], 255)
                        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
                        pixels = rgb_frame[mask > 0].astype(float)
                        # Basic intensity bounds remove unusably dark or
                        # clipped pixels. They are NOT a skin-tone detector.
                        if len(pixels):
                            pixels = pixels[(pixels.min(axis=1) > 12) &
                                            (pixels.max(axis=1) < 245)]
                        if len(pixels) >= 30:
                            # Median is less sensitive than mean to a few
                            # extreme pixels (specular highlights/shadows).
                            value = np.median(pixels, axis=0)
                            available.append(value)
                    region_rgb[name].append(value)
                    region_valid[name].append(bool(np.isfinite(value).all()))

                # Keep the same median-over-available-regions V1 baseline.
                combined.append(np.median(available, axis=0)
                                if available else [np.nan] * 3)
                valid.append(bool(available))
                idx += 1
    finally:
        cap.release()

    times = np.asarray(times, dtype=float)
    combined = np.asarray(combined, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if len(times) < 30:
        raise ValueError('Too few sampled video frames')
    if valid.mean() < .7:
        raise ValueError(f'Face detected in only {valid.mean():.0%} of frames')

    # Interpolate missing values to obtain a regular RGB time series.
    # Long missing intervals may still damage signal quality; the 70%
    # threshold is a simple guardrail, not a motion-quality test.
    def interpolate_rgb(values, detected):
        values = np.asarray(values, dtype=float)
        detected = np.asarray(detected, dtype=bool)
        if detected.mean() < .7:
            return None  # Do not treat a mostly missing ROI as a real signal.
        for channel in range(3):
            values[:, channel] = np.interp(
                times, times[detected], values[detected, channel])
        return values

    combined = interpolate_rgb(combined, valid)
    roi_traces = {}
    for name in REGIONS:
        roi_traces[name] = interpolate_rgb(region_rgb[name], region_valid[name])
    return times, combined, valid, fps / stride, roi_traces

# ------------------------------------------------------------
# POS ALGORITHM - PLANE ORTHOGONAL TO SKIN
# ------------------------------------------------------------
# POS extracts a pulse-related waveform from changing RGB values.
# Absolute RGB brightness depends on lighting, skin reflectance,
# exposure and motion; small relative changes are more informative.
#
# For each overlapping window (default: 1.6 seconds):
# 1. Normalize each R/G/B channel by its own local mean.
# 2. Project normalized colors onto two chrominance directions.
# 3. Balance the projections using their standard deviations.
# 4. Add the window estimate to the output trace.
#
# Overlapping-window accumulation reduces discontinuities between
# consecutive estimates. POS suppresses some lighting variation but
# cannot remove all motion and illumination artifacts.
def pos(rgb, fs, window_sec=1.6):
    """Wang et al. plane-orthogonal-to-skin, overlap-add, per-window normalized RGB."""
    n = len(rgb); L = max(8, round(window_sec*fs))
    if n < L: raise ValueError('Video shorter than POS window')
    output = np.zeros(n); counts = np.zeros(n)
    for start in range(n-L+1):
        c = rgb[start:start+L].T
        # Remove each channel's local mean scale: changes matter more than
        # absolute brightness, which can differ with lighting and skin tone.
        c = c / np.maximum(c.mean(axis=1, keepdims=True), 1e-8) - 1
        # Project normalized R/G/B onto two chrominance directions.
        s1 = c[1]-c[2]
        s2 = -2*c[0]+c[1]+c[2]
        # Adaptively balance the two components by their window variability.
        h = s1 + (np.std(s1)/(np.std(s2)+1e-8))*s2
        h -= h.mean()
        # Overlap-add windows so each time sample benefits from neighboring
        # windows; 'counts' later normalizes their contributions.
        output[start:start+L] += h
        counts[start:start+L] += 1
    return output / np.maximum(counts,1)

# ------------------------------------------------------------
# BAND-PASS FILTERING
# ------------------------------------------------------------
# Retain frequencies from 0.7 to 3.0 Hz (approximately 42–180 BPM).
# This rejects slow baseline drift and high-frequency fluctuations.
#
# A third-order Butterworth band-pass filter is used. Applying it
# forwards and backwards avoids systematic phase delay in the signal.
# This fixed interval is a research default, not a physiological limit.
# Short recordings can exhibit filtering edge artifacts.
def bandpass(x, fs, low=.7, high=3.0):
    if fs <= 2*high: raise ValueError('Video sample rate too low for requested filter')
    sos = butter(3, [low,high], btype='bandpass', fs=fs, output='sos')
    # Zero-phase forward/backward filtering avoids systematic phase lag.
    return sosfiltfilt(sos, detrend(x))

# ------------------------------------------------------------
# SIGNAL NORMALIZATION
# ------------------------------------------------------------
# Express the waveform as deviations from its mean in units of SD.
# This allows plotting different traces on comparable amplitude axes,
# but normalized amplitudes do not represent absolute blood volume.
def zscore(x):
    return (x-np.mean(x))/(np.std(x)+1e-12)

# ------------------------------------------------------------
# HEART-RATE ESTIMATION
# ------------------------------------------------------------
# Welch's method estimates power at different waveform frequencies.
# We select the strongest peak in the plausible pulse band and convert:
#
# Estimated BPM = dominant frequency in Hz * 60
#
# A frequency peak can also result from movement or lighting changes.
# An 11-second recording is particularly sensitive to such errors.
def bpm_estimate(x, fs):
    f,p = welch(x, fs=fs, nperseg=min(len(x),round(fs*12)))
    # Convert the strongest in-band frequency (Hz) to beats/min by ×60.
    use=(f>=.7)&(f<=3.0)
    return float(f[use][np.argmax(p[use])]*60)

# ------------------------------------------------------------
# ROI SIGNAL-QUALITY SCORING - NEW IN V2
# ------------------------------------------------------------
# Each face region produces a different rPPG candidate. We need a
# video-only way to choose one without consulting the contact PPG.
#
# Use Welch's power spectrum to find the largest in-band peak.
# Then compute:
#
# score = power near dominant peak / total power in pulse band
#
# A larger score indicates that more of the in-band power is near a
# single frequency. This is only a heuristic spectral-concentration
# metric, NOT a validated signal-quality measure. Periodic camera
# movement or flickering illumination may receive a high score too.
# With very short signals, spectral frequency resolution is limited.
def pulse_quality(x, fs, low=.7, high=3.0):
    freqs, power = welch(x, fs=fs, nperseg=min(len(x), round(fs * 8)))
    inside = (freqs >= low) & (freqs <= high)
    candidates = np.flatnonzero(inside)
    peak_index = candidates[np.argmax(power[inside])]
    peak_hz = float(freqs[peak_index])
    # Compare power close to the dominant frequency with power elsewhere.
    near = inside & (np.abs(freqs - peak_hz) <= .15)
    score = float(power[near].sum() / (power[inside].sum() + 1e-12))
    return score, peak_hz * 60

# ------------------------------------------------------------
# REFERENCE CONTACT PPG DATA
# ------------------------------------------------------------
# Read the independently measured contact PPG waveform from a CSV.
# Either the real device sampling frequency or a timestamp column
# is needed to reconstruct time; do NOT guess its sample rate.
#
# European CSV formatting is supported (semicolon delimiter,
# decimal commas). This reference is used for validation only,
# not for choosing the best facial ROI.
def load_reference(path, column, fs, time_column=None):
    if fs is None and time_column is None:
        raise ValueError('Provide --ppg-fs or --ppg-time-column: CSV has no timebase')
    # sep=None detects semicolon CSV; decimal=',' handles European notation.
    df = pd.read_csv(path, sep=None, engine='python', decimal=',')
    if column not in df: raise ValueError(f'Column {column!r} not found. Available: {list(df.columns)}')
    x = pd.to_numeric(df[column], errors='coerce').to_numpy(dtype=float)
    if time_column:
        t = pd.to_numeric(df[time_column], errors='coerce').to_numpy(dtype=float)
        t -= t[0]
    else:
        if fs<=0: raise ValueError('PPG sampling frequency must be positive')
        # Uniform acquisition is assumed if the CSV has no time column.
        t = np.arange(len(x))/fs
    good=np.isfinite(t)&np.isfinite(x)
    t,x=t[good],x[good]
    if len(t)<20 or np.any(np.diff(t)<=0): raise ValueError('PPG timebase invalid')
    return t,x

# ------------------------------------------------------------
# SIGNAL SYNCHRONIZATION
# ------------------------------------------------------------
# Video and contact PPG may start recording at different moments.
# Try candidate time offsets and calculate waveform correlation over
# each overlapping interval (at least four seconds are required).
#
# The offset convention is: video time = PPG time + offset.
# The strongest absolute correlation is selected; polarity can differ.
# IMPORTANT: pulse waveforms repeat, so multiple offsets may appear
# equally good. A shared marker or manual offset is more reliable.
def align_signals(tv, xv, tp, xp, fs, max_shift):
    """Search lag using bandpassed signals; may be ambiguous for periodic pulses."""
    # Offset convention: video time = PPG time + offset.
    shifts = np.arange(-max_shift, max_shift+1/fs/2, 1/fs)
    best=(-np.inf, 0., 0.)
    for shift in shifts:
        target = tv-shift
        # Only correlate samples for which both signals have a time value.
        overlap=(target>=tp[0])&(target<=tp[-1])
        if overlap.sum()<max(round(fs*4),20): continue
        a=zscore(xv[overlap]); b=zscore(np.interp(target[overlap],tp,xp))
        r=float(np.mean(a*b))
        # polarity may differ; choose absolute correlation.
        if abs(r)>best[0]: best=(abs(r),float(shift),r)
    if not np.isfinite(best[0]): raise ValueError('No sufficient PPG/video overlap for lag search')
    return best[1],best[2]

# ------------------------------------------------------------
# MAIN PROCESSING PIPELINE - VERSION 2
# ------------------------------------------------------------
# Command-line inputs:
# - Face video and optional reference PPG CSV
# - Optional PPG timebase, skin-tone metadata and alignment settings
# - Optional frame stride and output directory
#
# New V2 operations:
# 1. Build the V1 combined-region rPPG waveform for comparison.
# 2. Build a separate POS + band-pass waveform for each usable ROI.
# 3. Measure spectral concentration for each region.
# 4. Select the highest-scoring region WITHOUT contact PPG feedback.
#
# Output files in --out (default: results/):
# - rppg_signal.csv: selected V2 signal, V1 baseline and each ROI
# - comparison.png: overlaid V1 and V2 signals (plus PPG if given)
# - metrics.json: region scores, heart rates and optional time offset
#
# Fitzpatrick skin-tone input is recorded as metadata only; V2 does
# not yet change processing parameters according to skin tone.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--ppg', help='Optional contact PPG CSV')
    p.add_argument('--ppg-column', default='PPG_Signal')
    p.add_argument('--ppg-fs', type=float, help='Reference sampling frequency in Hz (required if no time column)')
    p.add_argument('--ppg-time-column', help='CSV time column in seconds')
    # Self-reported Fitzpatrick category is recorded as metadata only.
    # Baseline V1 does NOT apply a numerical skin-tone correction.
    p.add_argument('--skin-tone', choices=['I','II','III','IV','V','VI','unknown'], default='unknown')
    p.add_argument('--max-shift', type=float, default=5., help='Maximum synchronization offset in seconds')
    p.add_argument('--manual-offset', type=float, help='Video time minus PPG time, seconds; skips automatic alignment')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--out', default='results')
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True, exist_ok=True)
    t,rgb,valid,fs,roi_rgb=extract_rgb(args.video,args.stride)
    # Preserve V1 combined-ROI output as a reference for V2 comparisons.
    baseline_signal=bandpass(pos(rgb,fs),fs)
    # Process forehead and cheeks independently, preserving a waveform
    # from every ROI meeting the minimum valid-frame requirement.
    region_signals={}
    region_scores={}
    for name, values in roi_rgb.items():
        if values is None:
            continue
        candidate=bandpass(pos(values,fs),fs)
        score, bpm=pulse_quality(candidate,fs)
        region_signals[name]=candidate
        region_scores[name]={'spectral_concentration':score,'estimated_bpm':bpm}
    if not region_signals:
        raise ValueError('No individual region has enough valid frames')
    # Choose an ROI based only on video, without consulting reference PPG.
    # Select a single region with the most concentrated spectrum.
    # The reference contact PPG is deliberately not used for selection.
    selected=max(region_scores, key=lambda name: region_scores[name]['spectral_concentration'])
    signal=region_signals[selected]
    data=pd.DataFrame({'time_s':t,'rppg':signal,'rppg_normalized':zscore(signal),
        'red':rgb[:,0], 'green':rgb[:,1], 'blue':rgb[:,2], 'face_detected':valid})
    # Save all normalized traces so differences can be evaluated later.
    data['baseline_rppg_normalized']=zscore(baseline_signal)
    for name in REGIONS:
        data[f'{name}_rppg_normalized']=(zscore(region_signals[name])
                                          if name in region_signals else np.full(len(t),np.nan))
    data.to_csv(out/'rppg_signal.csv',index=False)
    metrics={'skin_tone_self_reported':args.skin_tone,'video_sampling_hz':fs,
             'video_duration_s':float(t[-1]-t[0]),'face_detection_fraction':float(valid.mean()),
             'rppg_estimated_bpm':bpm_estimate(signal,fs),
             'baseline_v1_bpm':bpm_estimate(baseline_signal,fs),
             'selected_roi':selected, 'roi_quality':region_scores}
    # Overlay the selected ROI signal with the V1 combined baseline.
    # Both are normalized for visual comparison (not amplitude fidelity).
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(t,zscore(signal),label=f'V2 selected ROI: {selected}',lw=1)
    ax.plot(t,zscore(baseline_signal),label='V1 combined baseline',lw=1,alpha=.5)
    # If a contact PPG is provided, overlay a time-aligned comparison.
    if args.ppg:
        tp,xp=load_reference(args.ppg,args.ppg_column,args.ppg_fs,args.ppg_time_column)
        # Resample contact PPG to video sampling rate before filtering.
        grid=np.arange(tp[0],tp[-1],1/fs)
        if len(grid)<round(fs*5): raise ValueError('PPG reference too short (<5 s)')
        ref=bandpass(np.interp(grid,tp,xp),fs)
        # An explicit manual offset overrides cross-correlation alignment.
        shift,corr=align_signals(t,signal,grid,ref,fs,args.max_shift) if args.manual_offset is None else (args.manual_offset,None)
        metrics.update({'ppg_estimated_bpm':bpm_estimate(ref,fs),
                        'estimated_offset_video_minus_ppg_s':shift,
                        'alignment_correlation':corr,
                        'note':'Correlation can be ambiguous due to periodicity, waveform differences and motion.'})
        # The aligned reference is sampled at video timestamps for plotting.
        contact=np.interp(t-shift,grid,ref,left=np.nan,right=np.nan)
        # NaN outside overlap: never fabricate reference samples past its ends.
        data['aligned_reference_ppg_normalized']=zscore(ref)[np.clip(np.searchsorted(grid,t-shift),0,len(grid)-1)]
        data.loc[~((t-shift>=grid[0])&(t-shift<=grid[-1])),'aligned_reference_ppg_normalized']=np.nan
        data.to_csv(out/'rppg_signal.csv',index=False)
        ax.plot(t,data['aligned_reference_ppg_normalized'],label='Contact PPG (aligned, normalized)',alpha=.65,lw=1)
    ax.set(xlabel='Video time (s)',ylabel='Normalized amplitude',title='Remote PPG research baseline')
    ax.legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    import json
    # Save machine-readable summary to compare future algorithm revisions.
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2));print(f'Outputs saved to {out}')
if __name__=='__main__': main()