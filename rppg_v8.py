"""V8 remote PPG: V7 pipeline + upright video orientation + glasses-safe ROIs.

Requires rppg_v4.py in the same folder (face-region geometry and plots only).
Research software only; not for clinical or diagnostic use.
"""

# ------------------------------------------------------------
# VERSION 7 - WHAT CHANGED AND WHY
# ------------------------------------------------------------
# FIX 1 - spatial MEAN instead of MEDIAN.
#   V1-V6 took np.median over the 8-bit pixels of each region. A median
#   of integers is always a whole or half grey level, while the pulse
#   changes skin colour by only ~0.1-0.5 grey levels. The median therefore
#   quantised the pulse away. Averaging thousands of pixels keeps it.
#
# FIX 2 - real frame timestamps.
#   V1-V6 trusted the nominal FPS in the file header. Phone videos are
#   often variable-frame-rate; a wrong FPS scales every BPM by the same
#   factor. V7 reads each frame's timestamp, measures the true average
#   rate, and resamples the RGB traces onto a uniform time grid.
#
# FIX 3 - no data-driven selection.
#   The reported BPM always comes from ONE pre-specified signal:
#   POS on the combined face regions. Nothing is tuned on our recordings
#   and the contact PPG is never used. CHROM and per-region estimates are
#   saved for comparison only.
#
# NEW IN V8
# FIX 4 - upright frames.
#   Phone videos store portrait footage sideways plus a rotation tag.
#   Some OpenCV builds ignore the tag, so V1-V7 analysed sideways faces:
#   the forehead geometry (which assumes an upright head) failed in every
#   frame and landmark accuracy dropped. V8 tests the four orientations on
#   the first frames and rotates every frame so the face is upright.
#
# FIX 5 - cheek regions below the glasses.
#   The V1-V7 cheek polygons sit directly under the eye, i.e. inside the
#   lens and frame of anyone wearing glasses. V8 uses a round patch on the
#   lower cheek (Face Mesh landmarks 205 / 425) and a taller forehead band.
#   ALWAYS inspect face_regions.png: hair, glasses or beard in a patch
#   means that recording's region is not valid skin.
#
# References:
#   POS:   Wang, den Brinker, Stuijk, de Haan (2017), IEEE TBME 64(7).
#   CHROM: de Haan & Jeanne (2013), IEEE TBME 60(10).
#   SNR:   de Haan & Jeanne (2013), same paper.

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rppg_v4 as v4

LOW_HZ, HIGH_HZ = 0.7, 3.0          # 42-180 BPM, same band as V1-V6
PRIMARY = ('POS', 'combined')       # fixed in advance; do not tune
REGION_NAMES = ['forehead', 'left_cheek', 'right_cheek']
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate(frame, degrees):
    code = ROTATIONS[degrees]
    return frame if code is None else cv2.rotate(frame, code)


# ------------------------------------------------------------
# ORIENTATION DETECTION
# ------------------------------------------------------------
# For each of the first few frames, run Face Mesh on all four rotations
# and score how upright the face is: the chin (landmark 152) must be
# below the top of the forehead (landmark 10) and the face axis must be
# mostly vertical. The rotation with the highest total score is used for
# the whole video. This does not depend on rotation metadata.
def detect_rotation(video, frames_to_test=5):
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    scores = dict.fromkeys(ROTATIONS, 0.)
    try:
        with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=False, min_detection_confidence=.5) as mesh:
            for _ in range(frames_to_test):
                ok, frame = cap.read()
                if not ok:
                    break
                for degrees in ROTATIONS:
                    image = cv2.cvtColor(rotate(frame, degrees), cv2.COLOR_BGR2RGB)
                    result = mesh.process(image)
                    if not result.multi_face_landmarks:
                        continue
                    pts = result.multi_face_landmarks[0].landmark
                    h, w = image.shape[:2]
                    down = (pts[152].y - pts[10].y) * h
                    sideways = abs(pts[152].x - pts[10].x) * w
                    if down > 0 and down > sideways:
                        scores[degrees] += down - sideways
    finally:
        cap.release()
    best = max(scores, key=scores.get)
    return (best if scores[best] > 0 else 0), scores


# ------------------------------------------------------------
# FACE REGIONS
# ------------------------------------------------------------
def region_polygon(name, pts, w, h):
    def xy(i):
        return np.array([pts[i].x * w, pts[i].y * h])
    eye_distance = max(float(np.linalg.norm(xy(263) - xy(33))), 1.)
    if name == 'forehead':
        brow_l, brow_r = xy(105), xy(334)
        brow_y = (brow_l[1] + brow_r[1]) / 2
        height = max(8., brow_y - xy(10)[1])
        centre_x = (brow_l[0] + brow_r[0]) / 2
        half = .30 * eye_distance
        top, bottom = brow_y - .45 * height, brow_y - .12 * height
        points = [[centre_x - half, top], [centre_x + half, top],
                  [centre_x + half, bottom], [centre_x - half, bottom]]
    else:
        centre = xy(205 if name == 'left_cheek' else 425)
        radius = .16 * eye_distance
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        points = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.rint(np.asarray(points)).astype(np.int32)


# ------------------------------------------------------------
# RGB EXTRACTION (mean pooling + frame timestamps)
# ------------------------------------------------------------
def extract_rgb(video, stride=1, rotation='auto'):
    import mediapipe as mp
    if rotation == 'auto':
        rotation, rotation_scores = detect_rotation(video)
    else:
        rotation, rotation_scores = int(rotation), None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    nominal_fps = cap.get(cv2.CAP_PROP_FPS)
    if stride < 1:
        raise ValueError('stride must be >= 1')

    stamps, frame_index = [], []
    names = list(REGION_NAMES)
    sums = {n: [] for n in names}      # per-frame sum of usable pixels
    counts = {n: [] for n in names}    # per-frame number of usable pixels
    diagnostic, best_distance = None, float('inf')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = total // 2 if total > 0 else 0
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
                frame = rotate(frame, rotation)
                # Timestamp of the frame just decoded, in seconds.
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
                if idx % stride:
                    idx += 1
                    continue
                stamps.append(stamp)
                frame_index.append(idx)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb)
                pts = (result.multi_face_landmarks[0].landmark
                       if result.multi_face_landmarks else None)
                h, w = rgb.shape[:2]
                polygons = {}
                for name in names:
                    total_rgb, n_pixels = np.zeros(3), 0
                    if pts is not None:
                        polygon = region_polygon(name, pts, w, h)
                        mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(mask, [polygon], 255)
                        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
                        pixels = rgb[mask > 0].astype(float)
                        if len(pixels):
                            pixels = pixels[(pixels.min(axis=1) > 12) &
                                            (pixels.max(axis=1) < 245)]
                        if len(pixels) >= 30:
                            total_rgb, n_pixels = pixels.sum(axis=0), len(pixels)
                            polygons[name] = polygon
                    sums[name].append(total_rgb)
                    counts[name].append(n_pixels)
                distance = abs(idx - target)
                if polygons and distance < best_distance:
                    diagnostic = (frame.copy(), polygons, stamp)
                    best_distance = distance
                idx += 1
    finally:
        cap.release()

    n = len(stamps)
    if n < 30:
        raise ValueError('Too few sampled video frames')
    frame_index = np.asarray(frame_index, dtype=float)
    stamps = np.asarray(stamps, dtype=float)

    # Use container timestamps when they are sane; otherwise nominal FPS.
    usable = (np.all(np.isfinite(stamps)) and np.all(np.diff(stamps) > 0)
              and stamps[-1] - stamps[0] > 1.)
    if usable:
        times = stamps - stamps[0]
        timebase = 'frame_timestamps'
    elif nominal_fps > 0:
        times = (frame_index - frame_index[0]) / nominal_fps
        timebase = 'nominal_fps'
    else:
        raise ValueError('Video has neither timestamps nor a frame rate')
    fs = (n - 1) / (times[-1] - times[0])
    grid = np.arange(n) / fs
    jitter = float(np.std(np.diff(times)) / np.mean(np.diff(times)))

    sums = {k: np.asarray(v, dtype=float) for k, v in sums.items()}
    counts = {k: np.asarray(v, dtype=float) for k, v in counts.items()}

    def to_grid(values, present):
        """Fill gaps, then resample onto the uniform grid."""
        if present.mean() < .7:
            return None
        out = np.empty((n, 3))
        for c in range(3):
            out[:, c] = np.interp(grid, times[present], values[present, c])
        return out

    traces, valid = {}, {}
    for name in names:
        present = counts[name] > 0
        mean_rgb = sums[name] / np.maximum(counts[name], 1)[:, None]
        traces[name] = to_grid(mean_rgb, present)
        valid[name] = present

    # Combined trace: one spatial mean over every usable pixel of the
    # regions that are usable in the whole recording (>=70% of frames).
    # Regions that drop in and out are excluded so the average does not
    # jump when its composition changes.
    stable = [k for k in names if traces[k] is not None]
    if not stable:
        raise ValueError('No facial region has enough valid frames')
    all_present = np.all([valid[k] for k in stable], axis=0)
    if all_present.mean() < .7:
        raise ValueError(f'Face usable in only {all_present.mean():.0%} of frames')
    pooled_sum = sum(sums[k] for k in stable)
    pooled_n = sum(counts[k] for k in stable)
    traces['combined'] = to_grid(pooled_sum / np.maximum(pooled_n, 1)[:, None],
                                 all_present)

    info = {'timebase': timebase, 'video_sampling_hz': float(fs),
            'nominal_fps': float(nominal_fps),
            'nominal_sampling_hz': float(nominal_fps / stride) if nominal_fps > 0 else None,
            'frame_interval_jitter': jitter,
            'face_detection_fraction': float(all_present.mean()),
            'combined_regions': stable,
            'rotation_applied_deg': rotation,
            'rotation_scores': rotation_scores}
    return grid, fs, traces, all_present, diagnostic, info


# ------------------------------------------------------------
# CHROM (de Haan & Jeanne 2013), same 1.6 s windows as POS
# ------------------------------------------------------------
def chrom(rgb, fs, window_sec=1.6):
    rgb = np.asarray(rgb, dtype=float)
    length = max(8, round(fs * window_sec))
    if len(rgb) < length:
        raise ValueError('Video shorter than CHROM window')
    output, weights = np.zeros(len(rgb)), np.zeros(len(rgb))
    for start in range(len(rgb) - length + 1):
        window = rgb[start:start + length].T
        red, green, blue = window / np.maximum(window.mean(axis=1, keepdims=True), 1e-8)
        x = 3. * red - 2. * green
        y = 1.5 * red + green - 1.5 * blue
        h = x - np.std(x) / (np.std(y) + 1e-8) * y
        output[start:start + length] += h - h.mean()
        weights[start:start + length] += 1
    return output / np.maximum(weights, 1)


# ------------------------------------------------------------
# HEART RATE FROM THE SPECTRUM
# ------------------------------------------------------------
# One Hann-windowed periodogram over the whole recording gives the best
# frequency resolution a short clip allows (about 1/duration Hz, i.e.
# ~6 BPM for 10 s). Zero-padding only interpolates the peak location.
def spectrum(x, fs):
    x = np.asarray(x, dtype=float)
    x = (x - x.mean()) * np.hanning(len(x))
    nfft = max(8192, int(2 ** np.ceil(np.log2(len(x)))))
    power = np.abs(np.fft.rfft(x, nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / fs), power


def estimate_bpm(x, fs):
    """Return (BPM of strongest in-band peak, SNR in dB).

    SNR compares power within +/-0.1 Hz of the peak and of its first
    harmonic with the remaining power in the pulse band. It is reported
    as a descriptive quality measure only; no threshold is applied.
    """
    f, p = spectrum(x, fs)
    band = (f >= LOW_HZ) & (f <= HIGH_HZ)
    if not band.any() or p[band].sum() <= 0:
        return None, None
    peak = f[band][np.argmax(p[band])]
    wide = (f >= LOW_HZ) & (f <= min(2 * HIGH_HZ, fs / 2))
    signal = wide & ((np.abs(f - peak) <= .1) | (np.abs(f - 2 * peak) <= .1))
    noise = wide & ~signal
    snr = 10 * np.log10(p[signal].sum() / (p[noise].sum() + 1e-20))
    return float(peak * 60), float(snr)


def save_spectra(signals, fs, out):
    fig, ax = plt.subplots(figsize=(12, 4))
    for key, x in signals.items():
        f, p = spectrum(x, fs)
        band = (f >= LOW_HZ) & (f <= HIGH_HZ)
        primary = key == PRIMARY
        ax.plot(f[band] * 60, p[band] / p[band].max(),
                lw=2.4 if primary else 1, alpha=1 if primary else .55,
                label=f'{key[0]} / {key[1]}' + (' (reported)' if primary else ''))
    ax.set(xlabel='Frequency (BPM)', ylabel='Power (each curve scaled to 1)',
           title='V8: pulse-band spectra', xlim=(LOW_HZ * 60, HIGH_HZ * 60))
    ax.grid(alpha=.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'method_spectra.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--out', default='results')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--skin-tone', default='unknown',
                        choices=['I', 'II', 'III', 'IV', 'V', 'VI', 'unknown'])
    parser.add_argument('--rotate', default='auto',
                        choices=['auto', '0', '90', '180', '270'],
                        help='Clockwise rotation applied to every frame')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t, fs, traces, detected, diagnostic, info = extract_rgb(args.video, args.stride, args.rotate)
    v4.save_face_regions(diagnostic, out / 'face_regions.png')

    signals, estimates = {}, {}
    for roi, values in traces.items():
        if values is None:
            continue
        for method, extractor in (('POS', v4.pos), ('CHROM', chrom)):
            x = v4.bandpass(extractor(values, fs), fs)
            bpm, snr = estimate_bpm(x, fs)
            signals[(method, roi)] = x
            estimates[f'{method}_{roi}'] = {'bpm': bpm, 'snr_db': snr}
    save_spectra(signals, fs, out)

    primary = signals[PRIMARY]
    bpm, snr = estimate_bpm(primary, fs)

    data = pd.DataFrame({'time_s': t, 'rppg': primary,
                         'rppg_normalized': v4.zscore(primary),
                         'face_detected': detected})
    for roi, values in traces.items():
        for c, channel in enumerate(('red', 'green', 'blue')):
            data[f'{roi}_{channel}'] = values[:, c] if values is not None else np.nan
    for (method, roi), x in signals.items():
        data[f'{method.lower()}_{roi}_rppg'] = x
    data.to_csv(out / 'rppg_signal.csv', index=False)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, v4.zscore(primary), lw=1.2, label='POS / combined (reported)')
    ax.plot(t, v4.zscore(signals[('CHROM', 'combined')]), lw=1, alpha=.6,
            label='CHROM / combined')
    ax.set(xlabel='Video time (s)', ylabel='Normalized amplitude',
           title='V8: extracted pulse signal')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'comparison.png', dpi=170)
    plt.close(fig)

    mismatch = None
    if info['nominal_sampling_hz']:
        mismatch = abs(fs - info['nominal_sampling_hz']) / info['nominal_sampling_hz']
    metrics = {'version': 'v8', **info,
               'video_duration_s': float(t[-1] - t[0]),
               'frequency_resolution_bpm': float(60 / (t[-1] - t[0])),
               'skin_tone_self_reported': args.skin_tone,
               'rppg_estimated_bpm': bpm, 'candidate_bpm': bpm,
               'snr_db': snr,
               'selected_method': PRIMARY[0], 'selected_roi': PRIMARY[1],
               'all_estimates': estimates,
               'fps_mismatch_fraction': mismatch,
               'fps_warning': bool(mismatch is not None and mismatch > .02),
               'note': 'Reported BPM is pre-specified POS/combined; other '
                       'estimates are for comparison. Reference PPG not used.'}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    if metrics['fps_warning']:
        print(f'WARNING: measured {fs:.2f} Hz vs nominal '
              f'{info["nominal_sampling_hz"]:.2f} Hz - earlier versions '
              f'mis-scaled BPM for this video.')
    print(f'Outputs saved to {out}')


if __name__ == '__main__':
    main()