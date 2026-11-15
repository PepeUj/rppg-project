"""Offline face-video remote PPG research baseline (POS method)."""
# Remote Photoplethysmography (rPPG) - Baseline V1
#
# This program estimates a pulse-related signal from facial video.
#
# Processing pipeline:
# 1. Detect facial landmarks using MediaPipe.
# 2. Extract RGB values from forehead and cheek regions.
# 3. Apply the POS algorithm to isolate pulse-related color changes.
# 4. Band-pass filter the resulting signal.
# 5. Estimate heart rate from the signal's frequency spectrum.
# 6. Optionally synchronize and compare with a contact PPG recording.
#
# Research implementation - not intended for clinical use.
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, welch, correlate, correlation_lags, detrend

# MediaPipe FaceMesh landmark regions: central forehead and left/right cheeks.
REGIONS = {
    'forehead': [10, 67, 109, 108, 151, 337, 338, 297],
    'left_cheek': [50, 101, 118, 119, 100, 126, 209, 49],
    'right_cheek': [280, 330, 347, 348, 329, 355, 429, 279],
}


# ------------------------------------------------------------
# FACIAL DETECTION AND RGB EXTRACTION
# ------------------------------------------------------------
# Process the input video frame by frame using MediaPipe Face Mesh.
#
# Three regions of interest (ROIs) are used:
# - Forehead
# - Left cheek
# - Right cheek
#
# These regions contain visible skin where subtle color changes
# caused by blood circulation may be detected.
#
# For each frame:
# 1. Detect facial landmarks.
# 2. Generate masks for the selected facial regions.
# 3. Exclude very dark or saturated pixels.
# 4. Calculate representative RGB values.
#
# The resulting RGB time series is used for rPPG estimation.
# The stride parameter allows frames to be skipped to reduce
# processing time.
def extract_rgb(video, stride=1):
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: raise ValueError('Video FPS unavailable')
    if stride < 1: raise ValueError('stride must be >=1')
    times, rgbs, valid = [], [], []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
            refine_landmarks=False, min_detection_confidence=.5,
            min_tracking_confidence=.5) as mesh:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            if idx % stride:
                idx += 1; continue
            t = idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = mesh.process(rgb)
            means = []
            if result.multi_face_landmarks:
                pts = result.multi_face_landmarks[0].landmark
                h, w = rgb.shape[:2]
                for indices in REGIONS.values():
                    polygon = np.array([[round(pts[i].x*w), round(pts[i].y*h)] for i in indices], dtype=np.int32)
                    mask = np.zeros((h,w), dtype=np.uint8)
                    # Create a polygon mask corresponding to the selected skin region.
                    # Erosion reduces contamination from ROI boundaries, such as hair.
                    cv2.fillPoly(mask, [polygon], 255)
                    # Shrink to avoid boundaries/hair/background.
                    mask = cv2.erode(mask, np.ones((7,7), np.uint8), iterations=1)
                    pixels = rgb[mask > 0].astype(float)
                    # Remove very dark / saturated pixels (not a skin-tone classifier).
                    good = (pixels.min(axis=1)>12) & (pixels.max(axis=1)<245) if len(pixels) else []
                    pixels = pixels[good]
                    if len(pixels) >= 30: means.append(np.median(pixels, axis=0))
            times.append(t)
            # Combine valid facial regions into a single RGB observation.
            # Baseline V1 does not yet evaluate each region independently.
            rgbs.append(np.median(means, axis=0) if means else [np.nan]*3)
            valid.append(bool(means))
            idx += 1
    cap.release()
    if len(times)<30: raise ValueError('Too few video frames')
    times, rgbs, valid = np.asarray(times), np.asarray(rgbs), np.asarray(valid)
    if valid.mean()<.7: raise ValueError(f'Face detected in only {valid.mean():.0%} of frames')
    # Interpolate short missed detections; longer misses can reduce quality.
    for j in range(3): rgbs[:,j] = np.interp(times, times[valid], rgbs[valid,j])
    return times, rgbs, valid, fps/stride


# ------------------------------------------------------------
# POS ALGORITHM - PLANE ORTHOGONAL TO SKIN
# ------------------------------------------------------------
# The POS algorithm estimates pulse-related variations from
# the red, green, and blue channels of facial skin.
#
# Raw RGB measurements are affected by ambient lighting,
# skin reflectance, camera settings, and subject movement.
#
# POS processes short overlapping windows of RGB samples,
# normalizes the color channels, and combines two chrominance
# projections to suppress some common illumination variations.
#
# The output is a pulse-related waveform, not a direct
# measurement of blood volume or a clinical PPG signal.
def pos(rgb, fs, window_sec=1.6):
    """Wang et al. plane-orthogonal-to-skin, overlap-add, per-window normalized RGB."""
    n = len(rgb); L = max(8, round(window_sec*fs))
    if n < L: raise ValueError('Video shorter than POS window')
    output = np.zeros(n); counts = np.zeros(n)
    for start in range(n-L+1):
        c = rgb[start:start+L].T
        c = c / np.maximum(c.mean(axis=1, keepdims=True), 1e-8) - 1
        # Project normalized RGB values onto two chrominance directions.
        # These projections are used to separate pulse-related color
       # variations from common intensity changes.
        s1 = c[1]-c[2]
        s2 = -2*c[0]+c[1]+c[2]
        # Balance the two projected signals using their standard deviations.
        # The resulting combination forms the POS pulse estimate.
        h = s1 + (np.std(s1)/(np.std(s2)+1e-8))*s2
        h -= h.mean()
        output[start:start+L] += h
        counts[start:start+L] += 1
    return output / np.maximum(counts,1)


# ------------------------------------------------------------
# BAND-PASS FILTERING
# ------------------------------------------------------------
# Isolate frequencies within the expected heart-rate range.
#
# Default passband:
# 0.7 Hz = 42 BPM
# 3.0 Hz = 180 BPM
#
# Frequencies below this range may contain slow illumination
# drift or baseline changes.
#
# Higher frequencies may contain noise or other artifacts.
#
# A third-order Butterworth filter is applied using
# forward-backward filtering to avoid systematic phase delay.
def bandpass(x, fs, low=.7, high=3.0):
    if fs <= 2*high: raise ValueError('Video sample rate too low for requested filter')
    sos = butter(3, [low,high], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, detrend(x))

def zscore(x):
    return (x-np.mean(x))/(np.std(x)+1e-12)


# ------------------------------------------------------------
# HEART-RATE ESTIMATION
# ------------------------------------------------------------
# Welch's method estimates the power spectral density (PSD)
# of the extracted rPPG signal.
#
# The strongest frequency peak within the allowed heart-rate
# range is selected as the estimated pulse frequency.
#
# Heart rate is calculated as:
#
# BPM = frequency (Hz) * 60
#
# IMPORTANT:
# The strongest spectral peak does not always represent the
# actual heart rate, particularly in short or noisy recordings.
def bpm_estimate(x, fs):
    f,p = welch(x, fs=fs, nperseg=min(len(x),round(fs*12)))
    use=(f>=.7)&(f<=3.0)
    return float(f[use][np.argmax(p[use])]*60)


# ------------------------------------------------------------
# REFERENCE PPG DATA
# ------------------------------------------------------------
# Load the contact PPG recording from a CSV file.
#
# The reference signal is used to evaluate the performance
# of the video-based rPPG estimation.
#
# A sampling frequency or an explicit time column is required
# to reconstruct the reference recording's time axis.
#
# Without this information, accurate temporal comparison
# and synchronization are not possible.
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
        t = np.arange(len(x))/fs
    good=np.isfinite(t)&np.isfinite(x)
    t,x=t[good],x[good]
    if len(t)<20 or np.any(np.diff(t)<=0): raise ValueError('PPG timebase invalid')
    return t,x



# ------------------------------------------------------------
# SIGNAL SYNCHRONIZATION
# ------------------------------------------------------------
# The video and contact PPG may have been recorded with
# different starting times.
#
# This function estimates their relative time offset by
# testing candidate shifts and measuring correlation.
#
# The selected offset corresponds to the shift producing
# the strongest absolute correlation over valid overlapping
# sections.
#
# IMPORTANT:
# Periodic signals can produce multiple correlation peaks.
# Therefore, automatic synchronization may be ambiguous.
#
# A known synchronization event or manually specified offset
# can provide more reliable alignment.
def align_signals(tv, xv, tp, xp, fs, max_shift):
    """Search lag using bandpassed signals; may be ambiguous for periodic pulses."""
    # Offset convention: video time = PPG time + offset.
    shifts = np.arange(-max_shift, max_shift+1/fs/2, 1/fs)
    best=(-np.inf, 0., 0.)
    for shift in shifts:
        target = tv-shift
        overlap=(target>=tp[0])&(target<=tp[-1])
        if overlap.sum()<max(round(fs*4),20): continue
        a=zscore(xv[overlap]); b=zscore(np.interp(target[overlap],tp,xp))
        r=float(np.mean(a*b))
        # polarity may differ; choose absolute correlation.
        if abs(r)>best[0]: best=(abs(r),float(shift),r)
    if not np.isfinite(best[0]): raise ValueError('No sufficient PPG/video overlap for lag search')
    return best[1],best[2]


# ------------------------------------------------------------
# MAIN PROCESSING PIPELINE
# ------------------------------------------------------------
# Parse command-line arguments and execute the rPPG pipeline.
#
# Inputs:
# - Facial video
# - Optional contact PPG CSV
# - Optional skin-tone category
# - Optional synchronization parameters
#
# Outputs:
# - rppg_signal.csv: extracted signal and RGB measurements
# - comparison.png: visualization of estimated rPPG and
#   optionally the aligned contact PPG
# - metrics.json: heart-rate estimates and alignment metrics
#
# The Fitzpatrick skin-tone category is currently stored
# as metadata. Baseline V1 does not apply a numerical
# skin-tone-specific correction.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--ppg', help='Optional contact PPG CSV')
    p.add_argument('--ppg-column', default='PPG_Signal')
    p.add_argument('--ppg-fs', type=float, help='Reference sampling frequency in Hz (required if no time column)')
    p.add_argument('--ppg-time-column', help='CSV time column in seconds')
    p.add_argument('--skin-tone', choices=['I','II','III','IV','V','VI','unknown'], default='unknown')
    p.add_argument('--max-shift', type=float, default=5., help='Maximum synchronization offset in seconds')
    p.add_argument('--manual-offset', type=float, help='Video time minus PPG time, seconds; skips automatic alignment')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--out', default='results')
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True, exist_ok=True)
    t,rgb,valid,fs=extract_rgb(args.video,args.stride)
    # Apply POS to the extracted RGB measurements and filter
    # the resulting waveform to retain plausible pulse frequencies.
    signal=bandpass(pos(rgb,fs),fs)
    data=pd.DataFrame({'time_s':t,'rppg':signal,'rppg_normalized':zscore(signal),
        'red':rgb[:,0], 'green':rgb[:,1], 'blue':rgb[:,2], 'face_detected':valid})
    data.to_csv(out/'rppg_signal.csv',index=False)
    metrics={'skin_tone_self_reported':args.skin_tone,'video_sampling_hz':fs,
             'video_duration_s':float(t[-1]-t[0]),'face_detection_fraction':float(valid.mean()),
             'rppg_estimated_bpm':bpm_estimate(signal,fs)}
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(t,zscore(signal),label='Estimated rPPG (normalized)',lw=1)
    if args.ppg:
        tp,xp=load_reference(args.ppg,args.ppg_column,args.ppg_fs,args.ppg_time_column)
        # Resample contact PPG to video sampling rate before filtering.
        grid=np.arange(tp[0],tp[-1],1/fs)
        if len(grid)<round(fs*5): raise ValueError('PPG reference too short (<5 s)')
        ref=bandpass(np.interp(grid,tp,xp),fs)
        shift,corr=align_signals(t,signal,grid,ref,fs,args.max_shift) if args.manual_offset is None else (args.manual_offset,None)
        metrics.update({'ppg_estimated_bpm':bpm_estimate(ref,fs),
                        'estimated_offset_video_minus_ppg_s':shift,
                        'alignment_correlation':corr,
                        'note':'Correlation can be ambiguous due to periodicity, waveform differences and motion.'})
        contact=np.interp(t-shift,grid,ref,left=np.nan,right=np.nan)
        data['aligned_reference_ppg_normalized']=zscore(ref)[np.clip(np.searchsorted(grid,t-shift),0,len(grid)-1)]
        data.loc[~((t-shift>=grid[0])&(t-shift<=grid[-1])),'aligned_reference_ppg_normalized']=np.nan
        data.to_csv(out/'rppg_signal.csv',index=False)
        ax.plot(t,data['aligned_reference_ppg_normalized'],label='Contact PPG (aligned, normalized)',alpha=.65,lw=1)
    ax.set(xlabel='Video time (s)',ylabel='Normalized amplitude',title='Remote PPG research baseline')
    ax.legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    import json
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2));print(f'Outputs saved to {out}')
if __name__=='__main__': main()
