"""Batch-run rPPG versions on paired participant videos; no reference timing assumptions."""

# ------------------------------------------------------------
# BATCH PROCESSING - REMOTE PPG PROJECT
# ------------------------------------------------------------
# Discover NAME1.mp4 / ppg_NAME1.csv (rest), NAME2 (talking),
# and NAME3 (post movement) inside dataset/<NAME>/.
#
# Run each requested rPPG version as a SEPARATE Python process.
# Every version uses the same video but writes to a different
# output directory, so no results overwrite each other.
#
# The contact PPG CSV is checked for presence, but deliberately
# NOT passed to the extraction scripts: the true sampling rate
# and synchronization offsets are still unconfirmed.
#
# A summary CSV and per-run logs are saved. Failed runs are
# recorded, not silently dropped. Existing outputs are skipped
# unless --force is supplied.

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CONDITIONS = {'1': 'rest', '2': 'talking', '3': 'post_movement'}
VERSION_FILES = {
    'v1': 'rppg_v1.py',
    'v2': 'rppg_v2.py',
    'v3': 'rppg_v3.py',
    'v4': 'rppg_v4.py',
    'v5': 'rppg_v5.py',
    'v6': 'rppg_v6.py',
    'v7': 'rppg_v7.py',
    'v8': 'rppg_v8.py',
}
FIELDS = [
    'participant', 'condition', 'measurement', 'version', 'status',
    'video', 'ppg', 'output_dir', 'estimated_bpm', 'selected_roi',
    'face_detection_fraction', 'artifact_flag_fraction',
    'selected_method', 'candidate_bpm', 'bpm_confidence',
    'bpm_reliable', 'reliable_bpm', 'valid_window_fraction', 'error',
]


def discover_pairs(dataset):
    """Match files deterministically using folder name + measurement number."""
    pairs, problems = [], []
    if not dataset.is_dir():
        raise FileNotFoundError(f'Dataset folder not found: {dataset}')

    for person_dir in sorted(p for p in dataset.iterdir() if p.is_dir()):
        person = person_dir.name
        for number, condition in CONDITIONS.items():
            video = person_dir / f'{person}{number}.mp4'
            ppg = person_dir / f'ppg_{person}{number}.csv'
            if video.is_file() and ppg.is_file():
                pairs.append((person, number, condition, video, ppg))
            else:
                problems.append(f'{person}/{condition}: video={video.is_file()}, ppg={ppg.is_file()}')
    return pairs, problems


def save_summary(path, rows):
    """Rewrite the cumulative summary after each run to preserve progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(path):
    """Read only fields shared between different code versions."""
    metrics = json.loads(path.read_text(encoding='utf-8'))
    return {
        'estimated_bpm': metrics.get('rppg_estimated_bpm', ''),
        'selected_roi': metrics.get('selected_roi', 'combined'),
        'face_detection_fraction': metrics.get('face_detection_fraction', ''),
        'artifact_flag_fraction': metrics.get('artifact_flag_fraction', ''),
        'selected_method': metrics.get('selected_method', ''),
        'candidate_bpm': metrics.get('candidate_bpm', ''),
        'bpm_confidence': metrics.get('bpm_confidence', ''),
        'bpm_reliable': metrics.get('bpm_reliable', ''),
        'reliable_bpm': metrics.get('reliable_bpm', ''),
        'valid_window_fraction': metrics.get('valid_window_fraction', ''),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='dataset')
    parser.add_argument('--out', default='results')
    parser.add_argument('--versions', nargs='+', choices=VERSION_FILES, default=list(VERSION_FILES))
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--skin-tone', choices=['I', 'II', 'III', 'IV', 'V', 'VI', 'unknown'], default='unknown',
                        help='Shared metadata value; use unknown unless appropriate for every participant')
    parser.add_argument('--force', action='store_true', help='Reprocess even if a completed result already exists')
    parser.add_argument('--dry-run', action='store_true', help='List jobs without running videos')
    args = parser.parse_args()

    if args.stride < 1:
        parser.error('--stride must be >= 1')
    root = Path(__file__).resolve().parent
    dataset = (root / args.dataset).resolve()
    output = (root / args.out).resolve()

    # Fail early if a requested version's source file is missing.
    scripts = {v: root / VERSION_FILES[v] for v in args.versions}
    missing = [str(path.name) for path in scripts.values() if not path.is_file()]
    if missing:
        parser.error('Missing scripts in project folder: ' + ', '.join(missing))

    pairs, problems = discover_pairs(dataset)
    for problem in problems:
        print('WARNING:', problem)
    if not pairs:
        parser.error('No complete video/PPG pairs found')

    total_jobs = len(pairs) * len(args.versions)
    print(f'Found {len(pairs)} pairs; {len(args.versions)} versions; {total_jobs} jobs.')
    print('Contact CSV files are NOT used for alignment in this phase.')
    if args.dry_run:
        for person, number, condition, video, ppg in pairs:
            for version in args.versions:
                print(f'{version}: {person} / {condition} -> {video.name}')
        return

    summary = output / 'summary' / 'batch_results.csv'
    # Preserve earlier version rows: running --versions v5 must NOT erase
    # the V1-V4 rows from batch_results.csv. New jobs replace matching rows.
    previous = {}
    if summary.is_file():
        with summary.open(newline='', encoding='utf-8') as file:
            for existing in csv.DictReader(file):
                key = (existing['participant'], existing['condition'], existing['version'])
                previous[key] = {field: existing.get(field, '') for field in FIELDS}
    rows = []
    jobs = [(pair, version) for pair in pairs for version in args.versions]
    for job_index, ((person, number, condition, video, ppg), version) in enumerate(jobs, start=1):
        folder = output / 'individual' / person / condition / version
        metrics_file = folder / 'metrics.json'
        signal_file = folder / 'rppg_signal.csv'
        row = dict.fromkeys(FIELDS, '')
        row.update({
            'participant': person, 'condition': condition,
            'measurement': number, 'version': version,
            'video': str(video), 'ppg': str(ppg), 'output_dir': str(folder),
        })
        print(f'[{job_index}/{total_jobs}] {person} / {condition} / {version}', flush=True)

        if not args.force and metrics_file.is_file() and signal_file.is_file():
            try:
                row.update(read_metrics(metrics_file))
                row['status'] = 'cached'
            except Exception as exc:
                row['status'] = 'failed'
                row['error'] = f'Invalid cached metrics: {exc}'
        else:
            folder.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, str(scripts[version]), '--video', str(video),
                '--out', str(folder), '--stride', str(args.stride),
                '--skin-tone', args.skin_tone,
            ]
            # Capture stderr and stdout for reproducibility/debugging.
            result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            (folder / 'run.log').write_text(
                f'Run at {datetime.now(timezone.utc).isoformat()}\n'
                f'Command: {cmd!r}\nExit code: {result.returncode}\n\n'
                f'STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}',
                encoding='utf-8',
            )
            if result.returncode == 0 and metrics_file.is_file() and signal_file.is_file():
                try:
                    row.update(read_metrics(metrics_file))
                    row['status'] = 'success'
                except Exception as exc:
                    row['status'], row['error'] = 'failed', f'Cannot parse metrics: {exc}'
            else:
                row['status'] = 'failed'
                row['error'] = f'Exit code {result.returncode}; inspect {folder / "run.log"}'

        rows.append(row)
        key = (row['participant'], row['condition'], row['version'])
        previous[key] = row
        save_summary(summary, [previous[k] for k in sorted(previous)])
        print('    ', row['status'], row['estimated_bpm'], row['error'], flush=True)

    successful = sum(row['status'] in ('success', 'cached') for row in rows)
    print(f'\nCompleted: {successful}/{len(rows)} usable results.')
    print(f'Master summary: {summary} ({len(previous)} total rows across versions)')
    print('BPM numbers are UNVALIDATED camera estimates, not contact PPG comparisons.')


if __name__ == '__main__':
    main()