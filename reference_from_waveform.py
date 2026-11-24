"""Recompute the contact-PPG reference BPM from the waveform, then re-evaluate.

Run after evaluate.py. Reads evaluated_recordings.csv, replaces the
reference (median of the device's BPM column) with a heart rate measured
from the filtered PPG waveform, and writes a new evaluation file that
evaluate_stats.py can read. No videos are processed.
"""

# ------------------------------------------------------------
# WHY
# ------------------------------------------------------------
# The device's BPM column is a running value that lags behind the
# waveform. When heart rate changes during a recording, its median does
# not equal the heart rate in that recording. Beat-to-beat intervals
# measured from the waveform do not have this lag.
#
# ROW RATE
# The device samples at 100 Hz, but most of our CSV files contain about
# 1000 rows per second (each sample appears as a block of 10 rows; beat
# intervals only make physiological sense at 1000 rows/s). A few files
# contain 100 rows per second. The script decides per file from the row
# count (a ~10 s recording has ~10 000 or ~1 000 rows) and records the
# value it used. Override with --rows-per-second if needed.
#
# METHOD
# 1. Band-pass the waveform to 0.7-3.5 Hz (42-210 BPM).
# 2. Detect one peak per beat; reference BPM = 60 / median interval.
# 3. Also take the strongest spectral peak as an independent check.
# 4. Flag the reference as doubtful if the two disagree by > 8 BPM or
#    the beat intervals are very irregular. Flagged recordings are kept,
#    and the statistics are easy to repeat without them.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

WAVEFORM_COLUMNS = ('Signal_PPG', 'PPG_Signal')


def waveform_reference(path, rows_per_second=None):
    df = pd.read_csv(path, sep=None, engine='python', decimal=',')
    column = next((c for c in WAVEFORM_COLUMNS if c in df.columns), None)
    if column is None:
        raise ValueError(f'No waveform column; found {list(df.columns)}')
    x = pd.to_numeric(df[column], errors='coerce').to_numpy(float)
    x = x[np.isfinite(x)]
    if rows_per_second is None:
        rows_per_second = 1000. if len(x) > 4000 else 100.
    fs = float(rows_per_second)
    duration = len(x) / fs
    if duration < 5:
        raise ValueError(f'Waveform too short ({duration:.1f} s)')

    sos = butter(2, [0.7, 3.5], btype='bandpass', fs=fs, output='sos')
    y = sosfiltfilt(sos, x - x.mean())

    # Spectral estimate (independent of peak detection).
    nfft = int(2 ** np.ceil(np.log2(len(y) * 8)))
    power = np.abs(np.fft.rfft(y * np.hanning(len(y)), nfft)) ** 2
    freq = np.fft.rfftfreq(nfft, 1 / fs)
    band = (freq >= 0.7) & (freq <= 3.5)
    spectral_bpm = float(freq[band][np.argmax(power[band])] * 60)

    # One peak per beat: at least 0.6 of the spectral period apart.
    min_gap = max(1, int(0.6 * fs * 60 / spectral_bpm))
    peaks, _ = find_peaks(y, distance=min_gap, prominence=0.5 * np.std(y))
    if len(peaks) < 5:
        raise ValueError('Too few beats detected')
    intervals = np.diff(peaks) / fs
    instantaneous = 60 / intervals
    beat_bpm = float(60 / np.median(intervals))
    irregularity = float(np.std(intervals) / np.mean(intervals))
    doubtful = bool(abs(beat_bpm - spectral_bpm) > 8 or irregularity > 0.20)
    return {'reference_bpm': beat_bpm,
            'reference_spectral_bpm': spectral_bpm,
            'reference_bpm_start': float(np.median(instantaneous[:3])),
            'reference_bpm_end': float(np.median(instantaneous[-3:])),
            'reference_beats': int(len(peaks)),
            'reference_interval_cv': irregularity,
            'reference_rows_per_second': fs,
            'reference_duration_s': float(duration),
            'reference_doubtful': doubtful}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path,
                        default=Path('results/summary/evaluation/evaluated_recordings.csv'))
    parser.add_argument('--dataset', type=Path, default=Path('dataset'))
    parser.add_argument('--out', type=Path,
                        default=Path('results/summary/evaluation/evaluated_recordings_waveform.csv'))
    parser.add_argument('--rows-per-second', type=float,
                        help='Force one row rate for every file (default: decide per file)')
    args = parser.parse_args()
    if not args.evaluation.is_file():
        parser.error(f'Missing evaluation file: {args.evaluation}')

    data = pd.read_csv(args.evaluation)
    data = data.rename(columns={'reference_bpm': 'device_bpm_median'})
    cache, rows = {}, []
    for record in data.to_dict('records'):
        key = (str(record['participant']), str(record['measurement']))
        if key not in cache:
            path = args.dataset / key[0] / f'ppg_{key[0]}{key[1]}.csv'
            try:
                cache[key] = waveform_reference(path, args.rows_per_second)
            except Exception as exc:
                cache[key] = {'reference_error': str(exc)}
        ref = cache[key]
        record.update(ref)
        estimate = pd.to_numeric(pd.Series([record.get('estimated_bpm')]),
                                 errors='coerce').iloc[0]
        if 'reference_error' in ref:
            record['evaluation_status'] = 'reference_error: ' + ref['reference_error']
            record['signed_error_bpm'] = record['absolute_error_bpm'] = np.nan
        elif record.get('evaluation_status') == 'evaluated' and np.isfinite(estimate):
            record['signed_error_bpm'] = float(estimate - ref['reference_bpm'])
            record['absolute_error_bpm'] = abs(record['signed_error_bpm'])
        rows.append(record)

    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    per_recording = result.drop_duplicates(['participant', 'condition'])
    columns = ['participant', 'condition', 'device_bpm_median', 'reference_bpm',
               'reference_spectral_bpm', 'reference_bpm_start', 'reference_bpm_end',
               'reference_rows_per_second', 'reference_duration_s', 'reference_doubtful']
    columns = [c for c in columns if c in per_recording.columns]
    pd.set_option('display.width', 220)
    print(per_recording[columns].to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    if 'reference_doubtful' in per_recording:
        doubtful = int(per_recording['reference_doubtful'].fillna(False).astype(bool).sum())
        print(f'\nDoubtful references: {doubtful} of {len(per_recording)} recordings')
    failed = per_recording[per_recording['evaluation_status'].astype(str)
                           .str.startswith('reference_error')]
    for _, row in failed.iterrows():
        print(f"FAILED {row['participant']}/{row['condition']}: {row['evaluation_status']}")
    print(f'\nSaved: {args.out}')
    print(f'Next:  python evaluate_stats.py --evaluation "{args.out}" '
          f'--out results/summary/statistics_waveform')


if __name__ == '__main__':
    main()