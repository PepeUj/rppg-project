"""Waveform-level comparison of video rPPG and contact PPG.

No videos are processed: reads each recording's rppg_signal.csv (from the
chosen rPPG version) and its contact-PPG CSV, aligns the two waveforms and
saves one figure per recording plus a summary table.
"""

# ------------------------------------------------------------
# WHAT THIS DOES AND WHAT IT CANNOT SHOW
# ------------------------------------------------------------
# Camera and PPG device were started by hand, so their clocks are not
# synchronised. For each recording we therefore:
# 1. Band-pass both signals to the same 0.7-3.0 Hz pulse band and put
#    them on a common 50 Hz time grid.
# 2. Slide one against the other and keep the time lag with the highest
#    absolute correlation (the two sensors may have opposite polarity).
# 3. Compare, at that lag: the waveforms, their spectra, and the
#    beat-to-beat heart rate over time.
#
# IMPORTANT: choosing the lag that maximises correlation always produces
# a fairly high value, even for unrelated pulse-like signals. To judge
# whether a match is real, the same search is repeated between this rPPG
# and the contact PPG of EVERY OTHER recording. "match_rank" is the
# fraction of those mismatched pairs that correlate less than the true
# pair: about 0.5 means no better than chance, close to 1.0 means the
# video waveform really follows this person's pulse.
#
# Lag convention: video time = PPG time + lag.

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

GRID_HZ = 50.
LOW_HZ, HIGH_HZ = 0.7, 3.0
MEASUREMENT = {'rest': '1', 'talking': '2', 'post_movement': '3'}
WAVEFORM_COLUMNS = ('Signal_PPG', 'PPG_Signal')
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'


def bandpass(x, fs):
    sos = butter(2, [LOW_HZ, HIGH_HZ], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x - np.mean(x))


def to_grid(t, x):
    grid = np.arange(0, t[-1], 1 / GRID_HZ)
    y = np.interp(grid, t, x)
    return (y - y.mean()) / (y.std() + 1e-12)


def load_ppg(path, rows_per_second=None):
    df = pd.read_csv(path, sep=None, engine='python', decimal=',')
    column = next((c for c in WAVEFORM_COLUMNS if c in df.columns), None)
    if column is None:
        raise ValueError(f'No waveform column in {path.name}')
    x = pd.to_numeric(df[column], errors='coerce').to_numpy(float)
    x = x[np.isfinite(x)]
    fs = rows_per_second or (1000. if len(x) > 4000 else 100.)
    return to_grid(np.arange(len(x)) / fs, bandpass(x, fs))


def load_rppg(path, column):
    df = pd.read_csv(path)
    t = pd.to_numeric(df['time_s'], errors='coerce').to_numpy(float)
    x = pd.to_numeric(df[column], errors='coerce').to_numpy(float)
    fs = (len(t) - 1) / (t[-1] - t[0])
    return to_grid(t - t[0], bandpass(x, fs))


def best_lag(video, ppg, max_lag_s, min_overlap_s=6.):
    """Return (lag in s, signed correlation) at the highest |correlation|."""
    best = (0., 0.)
    for shift in range(-int(max_lag_s * GRID_HZ), int(max_lag_s * GRID_HZ) + 1):
        # video sample i corresponds to PPG sample i - shift
        start = max(0, shift)
        stop = min(len(video), len(ppg) + shift)
        if stop - start < min_overlap_s * GRID_HZ:
            continue
        a, b = video[start:stop], ppg[start - shift:stop - shift]
        r = float(np.corrcoef(a, b)[0, 1])
        if abs(r) > abs(best[1]):
            best = (shift / GRID_HZ, r)
    return best


def beat_rate(x):
    """Beat times (s) and instantaneous heart rate (BPM) from waveform peaks."""
    peaks, _ = find_peaks(x, distance=int(GRID_HZ * 60 / 180), prominence=.5)
    if len(peaks) < 3:
        return np.array([]), np.array([])
    times = peaks / GRID_HZ
    return (times[1:] + times[:-1]) / 2, 60 / np.diff(times)


def spectrum(x):
    nfft = 8192
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    freq = np.fft.rfftfreq(nfft, 1 / GRID_HZ)
    band = (freq >= LOW_HZ) & (freq <= HIGH_HZ)
    return freq[band] * 60, power[band] / power[band].max()


def plot_recording(name, video, ppg, lag, r, rank, path):
    sign = 1. if r >= 0 else -1.
    tv = np.arange(len(video)) / GRID_HZ
    tp = np.arange(len(ppg)) / GRID_HZ + lag          # PPG on the video clock
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    fig.patch.set_facecolor('#fcfcfb')

    axes[0].plot(tv, video, color=BLUE, lw=1.6, label='Video rPPG')
    axes[0].plot(tp, sign * ppg, color=ORANGE, lw=1.6,
                 label='Contact PPG' + (' (inverted)' if sign < 0 else ''))
    axes[0].set(xlabel='Video time (s)', ylabel='Normalised amplitude',
                xlim=(min(0, tp[0]), max(tv[-1], tp[-1])))
    axes[0].set_title(f'Aligned waveforms: lag {lag:+.2f} s, correlation {r:+.2f}, '
                      f'match rank {rank:.2f}', loc='left', fontsize=11, color=INK)
    axes[0].legend(frameon=False, loc='upper right', ncol=2)

    for x, color, label in ((video, BLUE, 'Video rPPG'), (ppg, ORANGE, 'Contact PPG')):
        bpm, power = spectrum(x)
        axes[1].plot(bpm, power, color=color, lw=1.8, label=label)
    axes[1].set(xlabel='Frequency (BPM)', ylabel='Power (peak = 1)',
                xlim=(LOW_HZ * 60, HIGH_HZ * 60))
    axes[1].set_title('Spectra over the whole recording', loc='left', fontsize=11, color=INK)

    for x, offset, color, marker, label in ((video, 0., BLUE, 'o', 'Video rPPG'),
                                            (sign * ppg, lag, ORANGE, 's', 'Contact PPG')):
        t, rate = beat_rate(x)
        axes[2].plot(t + offset, rate, color=color, marker=marker, ms=5, lw=1.2, label=label)
    axes[2].set(xlabel='Video time (s)', ylabel='Beat-to-beat heart rate (BPM)',
                xlim=axes[0].get_xlim(), ylim=(40, 180))
    axes[2].set_title('Heart rate from individual beats', loc='left', fontsize=11, color=INK)

    for ax in axes:
        ax.grid(color=GRID, lw=.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.suptitle(name, x=.01, ha='left', fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('dataset'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--version', default='v8')
    parser.add_argument('--signal-column', default='rppg',
                        help='Column of rppg_signal.csv to analyse')
    parser.add_argument('--max-lag', type=float, default=4.,
                        help='Largest start-time difference searched, in seconds')
    parser.add_argument('--out', type=Path, default=Path('results/summary/waveform_analysis'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recordings, problems = [], []
    for person_dir in sorted(p for p in args.dataset.iterdir() if p.is_dir()):
        for condition, number in MEASUREMENT.items():
            person = person_dir.name
            ppg_path = person_dir / f'ppg_{person}{number}.csv'
            rppg_path = (args.results / 'individual' / person / condition /
                         args.version / 'rppg_signal.csv')
            try:
                recordings.append({'participant': person, 'condition': condition,
                                   'video': load_rppg(rppg_path, args.signal_column),
                                   'ppg': load_ppg(ppg_path)})
            except Exception as exc:
                problems.append(f'{person}/{condition}: {exc}')
    if not recordings:
        parser.error('No recording has both an rPPG signal and a PPG file')

    rows = []
    for i, rec in enumerate(recordings):
        lag, r = best_lag(rec['video'], rec['ppg'], args.max_lag)
        # Chance level: same search against every other recording's PPG.
        others = [abs(best_lag(rec['video'], other['ppg'], args.max_lag)[1])
                  for j, other in enumerate(recordings) if j != i]
        rank = float(np.mean(np.array(others) < abs(r))) if others else np.nan
        video_bpm = spectrum(rec['video'])
        ppg_bpm = spectrum(rec['ppg'])
        name = f"{rec['participant']} / {rec['condition']}"
        plot_recording(f'{name} ({args.version.upper()})', rec['video'], rec['ppg'],
                       lag, r, rank,
                       args.out / f"{rec['participant']}_{rec['condition']}.png")
        rows.append({'participant': rec['participant'], 'condition': rec['condition'],
                     'lag_s': lag, 'correlation': r, 'abs_correlation': abs(r),
                     'chance_median_abs_correlation': float(np.median(others)) if others else np.nan,
                     'match_rank': rank,
                     'rppg_spectral_bpm': float(video_bpm[0][np.argmax(video_bpm[1])]),
                     'ppg_spectral_bpm': float(ppg_bpm[0][np.argmax(ppg_bpm[1])]),
                     'rppg_duration_s': len(rec['video']) / GRID_HZ,
                     'ppg_duration_s': len(rec['ppg']) / GRID_HZ})
        print(f'{name}: lag {lag:+.2f} s, r {r:+.2f}, rank {rank:.2f}', flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'waveform_summary.csv', index=False)
    print('\nBy condition (median):')
    print(table.groupby('condition')[['abs_correlation', 'chance_median_abs_correlation',
                                      'match_rank']].median()
          .to_string(float_format=lambda v: f'{v:.2f}'))
    if len(recordings) < 10:
        print('\nNOTE: few recordings, so match_rank is coarse.')
    for problem in problems:
        print('SKIPPED', problem)
    print(f'\nOutputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()