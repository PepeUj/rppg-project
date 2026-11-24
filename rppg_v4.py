"""Offline face-video remote PPG research baseline (POS method)."""

# ------------------------------------------------------------
# REMOTE PHOTOPLETHYSMOGRAPHY (rPPG) - VERSION 4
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
# 7. Save ROI masks, RGB-trace plots, and frequency-spectrum plots.
# 8. Optionally synchronize with an independently recorded contact PPG.
#
# V2 improvement: regions are evaluated independently instead of
# mixing all three facial regions before estimating rPPG.
# V3 improvement: diagnostic visualizations reveal where noise may enter.
# V3 preserves the V2 ROI selection and signal-processing algorithms.
# V4 fixes polygon geometry, moves the forehead patch downward, and
# flags abrupt brightness/face-motion changes for later investigation.
# The V2 POS/filter/ROI-selection math remains unchanged for comparison.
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
from scipy.stats import trim_mean
# ------------------------------------------------------------
# FACIAL REGION GEOMETRY - NEW IN V4
# ------------------------------------------------------------
# V3 filled raw landmark lists as polygons, but the lists were not
# consistently ordered around their perimeter. This produced the
# zigzag cheek masks seen in our diagnostic image.
#
# V4 uses convex hulls for cheeks. A convex hull turns unordered
# points into one non-self-intersecting boundary. Its exact coverage
# MUST still be visually checked because the hull can include non-skin.
#
# The original forehead polygon reached toward the hairline. V4 uses
# a narrower forehead quadrilateral positioned between the eyebrow
# landmarks and the face-top landmark. This reduces the chance of
# sampling hair, but cannot guarantee hair-free skin for every subject.
# The forehead boundaries are heuristic, not a skin classifier.
REGIONS = {
    'forehead': [10, 105, 334, 151],   # Forehead uses derived geometry below.
    'left_cheek': [50, 101, 118, 119, 100, 126, 209, 49],
    'right_cheek': [280, 330, 347, 348, 329, 355, 429, 279],
}


def region_polygon(name, landmarks, width, height):
    """Construct an ordered skin-ROI polygon from tracked landmarks."""
    if name != 'forehead':
        # Convex hull avoids the self-intersections in the V3 cheek masks.
        points = np.array([
            [landmarks[i].x * width, landmarks[i].y * height]
            for i in REGIONS[name]
        ], dtype=np.float32)
        return cv2.convexHull(np.rint(points).astype(np.int32)).reshape(-1, 2)

    # The eyebrow line and face top determine a proportional vertical
    # interval. Placing it near the brows helps avoid upper hair overlap.
    brow_l = np.array([landmarks[105].x * width,
                       landmarks[105].y * height])
    brow_r = np.array([landmarks[334].x * width,
                       landmarks[334].y * height])
    face_top_y = landmarks[10].y * height
    brow_y = (brow_l[1] + brow_r[1]) / 2
    forehead_height = max(8., brow_y - face_top_y)
    upper_y = brow_y - .28 * forehead_height
    lower_y = brow_y - .10 * forehead_height
    # Use the midpoint of the brows; limit width so it does not extend
    # into the temples or hair near the edges of the forehead.
    center_x = (brow_l[0] + brow_r[0]) / 2
    face_width = abs(landmarks[454].x - landmarks[234].x) * width
    half_width = .17 * face_width
    points = np.array([
        [center_x - half_width, upper_y],
        [center_x + half_width, upper_y],
        [center_x + half_width, lower_y],
        [center_x - half_width, lower_y],
    ], dtype=np.float32)
    return np.rint(points).astype(np.int32)


# ------------------------------------------------------------
# FACIAL DETECTION AND RGB EXTRACTION - UPDATED IN V4
# ------------------------------------------------------------
# Keep one RGB trace per facial region and the original combined
# observation for comparison, exactly as in V2/V3.
#
# New in V4:
# 1. Generate ordered/non-self-intersecting skin masks.
# 2. Track the image position of the nose and inter-eye distance.
# 3. Save representative face outlines for manual inspection.
#
# A face can be detected while its mask contains hair or shadows.
# Face detection success therefore does not imply good rPPG quality.
# Tracking reference points provide a simple movement proxy, but
# they do not measure camera rotation, expression, or 3D motion fully.
def extract_rgb(video, stride=1):
    """Return RGB traces, a diagnostic frame, and landmark-motion metadata."""
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Video FPS unavailable')
    if stride < 1:
        raise ValueError('stride must be >= 1')

    times, combined, valid = [], [], []
    region_rgb = {name: [] for name in REGIONS}
    region_valid = {name: [] for name in REGIONS}
    nose_positions, face_scales = [], []
    diagnostic = None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    diagnostic_target = total_frames // 2 if total_frames > 0 else 0
    best_diagnostic_distance = float('inf')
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
                t = idx / fps
                times.append(t)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb_frame)
                pts = (result.multi_face_landmarks[0].landmark
                       if result.multi_face_landmarks else None)
                h, w = rgb_frame.shape[:2]

                # Nose displacement normalized by inter-eye distance is
                # comparable across small changes in subject-camera distance.
                if pts is None:
                    nose_positions.append([np.nan, np.nan])
                    face_scales.append(np.nan)
                else:
                    nose_positions.append([pts[1].x * w, pts[1].y * h])
                    eye_left = np.array([pts[33].x * w, pts[33].y * h])
                    eye_right = np.array([pts[263].x * w, pts[263].y * h])
                    face_scales.append(max(float(np.linalg.norm(
                        eye_right - eye_left)), 1.))

                available = []
                diagnostic_polygons = {}
                for name in REGIONS:
                    value = np.full(3, np.nan)
                    if pts is not None:
                        polygon = region_polygon(name, pts, w, h)
                        mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(mask, [polygon], 255)
                        # Inset avoids pixel contamination along the border.
                        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
                        pixels = rgb_frame[mask > 0].astype(float)
                        # Exclude clipped/near-black pixels; this is NOT
                        # a skin-tone classification step.
                        if len(pixels):
                            pixels = pixels[(pixels.min(axis=1) > 12) &
                                            (pixels.max(axis=1) < 245)]
                        if len(pixels) >= 30:
                            value = trim_mean(pixels, 0.1, axis=0)   # drops top/bottom 10%, keeps sub-integer precision
                            available.append(value)
                            diagnostic_polygons[name] = polygon
                    region_rgb[name].append(value)
                    region_valid[name].append(bool(np.isfinite(value).all()))
                combined.append(np.median(available, axis=0)
                                if available else [np.nan] * 3)
                valid.append(bool(available))

                distance = abs(idx - diagnostic_target)
                if diagnostic_polygons and distance < best_diagnostic_distance:
                    diagnostic = (frame.copy(), {
                        key: polygon.copy()
                        for key, polygon in diagnostic_polygons.items()
                    }, t)
                    best_diagnostic_distance = distance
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

    # Interpolated samples remain marked as missing in region_valid.
    # Interpolation is necessary for POS's regular input time grid,
    # but it should not be confused with a real camera observation.
    def interpolate_rgb(values, detected):
        values = np.asarray(values, dtype=float)
        detected = np.asarray(detected, dtype=bool)
        if detected.mean() < .7:
            return None
        for channel in range(3):
            values[:, channel] = np.interp(
                times, times[detected], values[detected, channel])
        return values

    combined = interpolate_rgb(combined, valid)
    roi_traces = {
        name: interpolate_rgb(region_rgb[name], region_valid[name])
        for name in REGIONS
    }
    motion_data = {
        'nose_xy_px': np.asarray(nose_positions, dtype=float),
        'inter_eye_px': np.asarray(face_scales, dtype=float),
        'region_valid': {name: np.asarray(region_valid[name], dtype=bool)
                         for name in REGIONS},
    }
    return times, combined, valid, fps / stride, roi_traces, diagnostic, motion_data


# ------------------------------------------------------------
# LIGHTING AND MOVEMENT ARTIFACT FLAGS - NEW IN V4
# ------------------------------------------------------------
# The V3 graphs revealed large RGB intensity shifts near 2.5-3.5 s.
# Some changes could arise from exposure, lighting, or motion rather
# than blood circulation. We flag them but do NOT automatically cut
# or replace them, since that would alter V1-V4 comparison results.
#
# Lighting proxy: change in mean brightness across a ~0.35-s lag.
# Motion proxy: displacement of the nose across the same interval,
# normalized by inter-eye distance (reduces distance dependence).
#
# Thresholds are exploratory heuristics, not validated clinical
# cutoffs. A red interval is "inspect this segment", NOT proof of
# any specific artifact. Slowly varying illumination may go unflagged.
def detect_artifacts(times, roi_rgb, motion_data, fs,
                     brightness_threshold=.035, motion_threshold=.055,
                     lag_sec=.35):
    n = len(times)
    lag = max(1, round(lag_sec * fs))
    # Median intensity across usable regions is more resistant to one
    # local shadow than a single forehead or cheek brightness value.
    region_brightness = [np.mean(values, axis=1)
                         for values in roi_rgb.values() if values is not None]
    if not region_brightness:
        raise ValueError('No ROI brightness signals available')
    brightness = np.median(np.vstack(region_brightness), axis=0)
    brightness_change = np.zeros(n, dtype=float)
    brightness_change[lag:] = (np.abs(brightness[lag:] - brightness[:-lag]) /
                               np.maximum(brightness[:-lag], 1.))

    nose = motion_data['nose_xy_px']
    scale = motion_data['inter_eye_px']
    displacement = np.full(n, np.nan)
    displacement[lag:] = (np.linalg.norm(nose[lag:] - nose[:-lag], axis=1) /
                          np.maximum(scale[lag:], 1.))
    # Missing landmarks are not interpreted as zero motion.
    motion_flags = np.isfinite(displacement) & (displacement > motion_threshold)
    brightness_flags = brightness_change > brightness_threshold
    # The first lag samples have no earlier position for comparison;
    # do not label them as missing solely because motion is undefined.
    missing_flags = ~np.isfinite(scale)
    missing_flags[lag:] |= ~np.isfinite(displacement[lag:])
    for present in motion_data['region_valid'].values():
        missing_flags |= ~present
    combined_flags = brightness_flags | motion_flags | missing_flags
    return {
        'brightness_change': brightness_change,
        'face_displacement': displacement,
        'brightness_flag': brightness_flags,
        'motion_flag': motion_flags,
        'missing_landmarks_or_roi_flag': missing_flags,
        'artifact_flag': combined_flags,
        'brightness_threshold': float(brightness_threshold),
        'motion_threshold': float(motion_threshold),
        'lag_sec': lag / fs,
    }


# ------------------------------------------------------------
# ARTIFACT-FLAG DIAGNOSTIC GRAPH - NEW IN V4
# ------------------------------------------------------------
# Show the two sources of suspicious measurements separately.
# The flagged regions are *not* rejected from the POS waveform.
# They help us decide whether future V5 processing should handle
# particular intervals differently or improve acquisition conditions.
def save_artifact_diagnostics(times, artifact, output_path):
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(times, artifact['brightness_change'] * 100,
                 label='Relative RGB brightness change (%)')
    axes[0].axhline(artifact['brightness_threshold'] * 100,
                    ls='--', color='tab:red', label='Brightness threshold')
    axes[0].set_ylabel('Brightness change (%)')
    axes[0].legend(loc='upper right')
    axes[1].plot(times, artifact['face_displacement'],
                 label='Nose displacement / eye distance')
    axes[1].axhline(artifact['motion_threshold'], ls='--',
                    color='tab:red', label='Motion threshold')
    axes[1].set_ylabel('Normalized motion')
    axes[1].legend(loc='upper right')
    axes[2].step(times, artifact['brightness_flag'].astype(int), where='mid',
                 label='Brightness', alpha=.8)
    axes[2].step(times, artifact['motion_flag'].astype(int) * 1.5,
                 where='mid', label='Motion', alpha=.8)
    axes[2].step(times, artifact['missing_landmarks_or_roi_flag'].astype(int) * 2,
                 where='mid', label='Missing detection', alpha=.8)
    axes[2].set_ylabel('Flag indicators')
    axes[2].set_xlabel('Video time (s)')
    axes[2].legend(loc='upper right')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('V4: exploratory illumination and movement diagnostics')
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def mark_flagged_intervals(ax, times, flagged):
    """Shade consecutive flagged samples without changing the signal."""
    if not np.any(flagged):
        return
    edges = np.diff(np.r_[False, flagged, False].astype(int))
    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0]
    half_step = float(np.median(np.diff(times))) / 2
    for start, stop in zip(starts, stops):
        ax.axvspan(times[start] - half_step, times[stop-1] + half_step,
                   color='tab:red', alpha=.10, linewidth=0)

# ------------------------------------------------------------
# FACE-REGION DIAGNOSTIC IMAGE - NEW IN V3
# ------------------------------------------------------------
# The numerical RGB traces alone cannot tell us whether a selected
# facial polygon overlaps hair, glasses, eyes or a strong shadow.
# Draw each *usable* polygon from one real frame, keeping the original
# image under a semi-transparent colored overlay.
# IMPORTANT: This is a visual inspection aid, not proof that every
# frame was correctly tracked or that each pixel represents skin.
def save_face_regions(diagnostic, output_path):
    if diagnostic is None:
        print('Warning: no valid face frame available for face_regions.png')
        return
    frame, polygons, time_s = diagnostic
    colors = {
        'forehead': (70, 210, 70),      # OpenCV uses BGR order.
        'left_cheek': (235, 150, 50),
        'right_cheek': (70, 70, 245),
    }
    overlay = frame.copy()
    for name, polygon in polygons.items():
        cv2.fillPoly(overlay, [polygon], colors[name])
    # Keep skin details visible below translucent masks.
    cv2.addWeighted(overlay, .30, frame, .70, 0, dst=frame)
    for name, polygon in polygons.items():
        cv2.polylines(frame, [polygon], True, colors[name], 2)
        left, top, width, height = cv2.boundingRect(polygon)
        x = max(left, 3)
        y = max(top - 8, 20)
        cv2.putText(frame, name.replace('_', ' '), (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, colors[name], 2,
                    cv2.LINE_AA)
    cv2.putText(frame, f'Selected frame: {time_s:.2f} s', (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2,
                cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f'Could not write {output_path}')

# ------------------------------------------------------------
# RAW RGB SIGNAL DIAGNOSTICS - NEW IN V3
# ------------------------------------------------------------
# Inspect R/G/B intensities before POS or band-pass filtering.
# Sudden jumps can indicate movement, changes in camera exposure,
# occlusion, or tracking errors. The intensity values are in camera
# units (roughly 0-255), NOT measured blood volume.
# V1 combined RGB is plotted next to each usable V2 region to show
# whether one ROI contains unusual brightness shifts.
def save_rgb_signals(times, combined_rgb, roi_rgb, output_path, artifact=None):
    rows = [('V1 combined', combined_rgb)] + [
        (name.replace('_', ' '), roi_rgb[name]) for name in REGIONS
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(13, 10), sharex=True)
    for ax, (name, values) in zip(axes, rows):
        if values is None:
            ax.text(.5, .5, 'ROI rejected: insufficient valid frames',
                    transform=ax.transAxes, ha='center', va='center')
        else:
            for channel, color in enumerate(['red', 'green', 'blue']):
                ax.plot(times, values[:, channel], color=color,
                        label=color.upper(), linewidth=1, alpha=.8)
        ax.set_ylabel(f'{name}\nIntensity')
        ax.grid(alpha=.2)
        if artifact is not None:
            mark_flagged_intervals(ax, times, artifact['artifact_flag'])
    axes[0].legend(loc='upper right', ncol=3)
    axes[-1].set_xlabel('Video time (s)')
    fig.suptitle('V4 diagnostics: raw RGB (red shading = flagged intervals)')
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)

# ------------------------------------------------------------
# FREQUENCY SPECTRA DIAGNOSTICS - NEW IN V3
# ------------------------------------------------------------
# Compare the pulse-band power spectra for V1 and every usable ROI.
# Welch's method estimates how signal power is distributed over
# frequencies. Frequencies in Hz are converted to beats/min by *60.
# Mark each region's strongest peak inside 0.7-3.0 Hz (42-180 BPM).
# This peak may reflect lighting or motion: it is NOT validated HR.
# Normalizing each spectrum by its in-band total power highlights
# SHAPE rather than raw amplitude, permitting ROI comparisons.
def save_frequency_spectra(baseline_signal, region_signals, fs,
                           selected, output_path, low=.7, high=3.0):
    traces = [('V1 combined', baseline_signal)] + [
        (name.replace('_', ' '), region_signals[name])
        for name in REGIONS if name in region_signals
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, values in traces:
        freq, power = welch(values, fs=fs,
                            nperseg=min(len(values), round(fs * 8)))
        inside = (freq >= low) & (freq <= high)
        if not inside.any():
            continue
        scale = max(float(np.sum(power[inside])), 1e-12)
        relative_power = power / scale
        peak = np.flatnonzero(inside)[np.argmax(power[inside])]
        is_selected = label == selected.replace('_', ' ')
        line, = ax.plot(freq[inside] * 60, relative_power[inside],
                        lw=2.4 if is_selected else 1.5,
                        label=f'{label} (peak {freq[peak]*60:.1f} BPM)')
        ax.scatter([freq[peak] * 60], [relative_power[peak]],
                   color=line.get_color(), s=45, zorder=3)
    ax.set(xlabel='Frequency expressed as BPM',
           ylabel='Fraction of in-band spectral power per bin',
           title='V4 diagnostics: Welch power spectra (42-180 BPM)')
    ax.set_xlim(low*60, high*60)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)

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
# MAIN PROCESSING PIPELINE - VERSION 4
# ------------------------------------------------------------
# Command-line inputs:
# - Face video and optional reference PPG CSV
# - Optional PPG timebase, skin-tone metadata and alignment settings
# - Optional frame stride and output directory
#
# New V2 operations:
# 1. Build a V1-STYLE combined-region waveform from the new V4 masks.
#    This is NOT numerically identical to original V1 due to ROI changes.
# 2. Build a separate POS + band-pass waveform for each usable ROI.
# 3. Measure spectral concentration for each region.
# 4. Select the highest-scoring region WITHOUT contact PPG feedback.
#
# Output files in --out (default: results/):
# - rppg_signal.csv: selected ROI, V4 combined-region comparison and each ROI
# - comparison.png: overlaid V1 and V2 signals (plus PPG if given)
# - face_regions.png: annotated example frame showing skin ROIs (V3)
# - rgb_signals.png: pre-POS RGB traces for every region (V3)
# - frequency_spectra.png: Welch spectra and dominant peaks (V3)
# - artifact_diagnostics.png: brightness and movement quality flags (V4)
# - metrics.json: ROI scores, heart rates and optional time offset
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
    t,rgb,valid,fs,roi_rgb,diagnostic,motion_data=extract_rgb(args.video,args.stride)
    # Flag suspect intervals without suppressing or modifying their data.
    artifact=detect_artifacts(t, roi_rgb, motion_data, fs)
    save_artifact_diagnostics(t, artifact, out/'artifact_diagnostics.png')
    # Diagnostics use the same extracted ROIs as V2. They do not alter
    # the signal-processing pipeline or ROI-selection scores.
    save_face_regions(diagnostic, out/'face_regions.png')
    save_rgb_signals(t, rgb, roi_rgb, out/'rgb_signals.png', artifact)
    # Compute the original COMBINATION METHOD with the corrected V4 masks.
    # This trace is not the original V1 waveform because pixels changed.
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
    # V3: compare all candidate spectra, including the combined V1 signal.
    save_frequency_spectra(baseline_signal, region_signals, fs, selected,
                           out/'frequency_spectra.png')
    data=pd.DataFrame({'time_s':t,'rppg':signal,'rppg_normalized':zscore(signal),
        'red':rgb[:,0], 'green':rgb[:,1], 'blue':rgb[:,2], 'face_detected':valid})
    # Save all normalized traces so differences can be evaluated later.
    data['baseline_rppg_normalized']=zscore(baseline_signal)
    for name in REGIONS:
        data[f'{name}_rppg_normalized']=(zscore(region_signals[name])
                                          if name in region_signals else np.full(len(t),np.nan))
        # V3: export raw camera RGB values for later diagnosis or plots.
        for channel_index, channel_name in enumerate(['red', 'green', 'blue']):
            data[f'{name}_{channel_name}'] = (roi_rgb[name][:, channel_index]
                                               if roi_rgb[name] is not None
                                               else np.full(len(t), np.nan))
    # Export quality measurements so the flags can be investigated later.
    for key in ['brightness_change', 'face_displacement',
                'brightness_flag', 'motion_flag',
                'missing_landmarks_or_roi_flag', 'artifact_flag']:
        data[key] = artifact[key]
    data.to_csv(out/'rppg_signal.csv',index=False)
    metrics={'skin_tone_self_reported':args.skin_tone,'video_sampling_hz':fs,
             'video_duration_s':float(t[-1]-t[0]),'face_detection_fraction':float(valid.mean()),
             'rppg_estimated_bpm':bpm_estimate(signal,fs),
             'baseline_v1_bpm':bpm_estimate(baseline_signal,fs),
             'baseline_note':'V1-style combination recalculated with V4 masks; not exact V1.',
             'selected_roi':selected, 'roi_quality':region_scores,
             'artifact_flag_fraction':float(artifact['artifact_flag'].mean()),
             'brightness_flag_fraction':float(artifact['brightness_flag'].mean()),
             'motion_flag_fraction':float(artifact['motion_flag'].mean()),
             'artifact_thresholds':{'brightness':artifact['brightness_threshold'],
                                    'motion':artifact['motion_threshold'],
                                    'lag_s':artifact['lag_sec']},
             'artifact_note':'Flags are exploratory and do not modify POS or ROI selection.'}
    # Overlay selected ROI and V1-style combination using corrected masks.
    # Both are normalized for visual comparison (not amplitude fidelity).
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(t,zscore(signal),label=f'V2 selected ROI: {selected}',lw=1)
    ax.plot(t,zscore(baseline_signal),label='V1-style combined (V4 masks)',lw=1,alpha=.5)
    # Red shading highlights potentially unreliable intervals; the
    # selected waveform is displayed without modifications.
    mark_flagged_intervals(ax, t, artifact['artifact_flag'])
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
    ax.set(xlabel='Video time (s)',ylabel='Normalized amplitude',title='Remote PPG: V4 geometry + artifact diagnostics')
    ax.legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    import json
    # Save machine-readable summary to compare future algorithm revisions.
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2));print(f'Outputs saved to {out}')
if __name__=='__main__': main()
