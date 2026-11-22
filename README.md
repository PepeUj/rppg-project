# Remote Photoplethysmography (rPPG) — Research Project

A Python research project for estimating pulse-related signals and heart rate from facial video, using **MediaPipe Face Mesh** for facial landmark tracking and the **Plane-Orthogonal-to-Skin (POS)** method for signal extraction.

The project compares camera-based rPPG estimates against simultaneous **contact PPG recordings** exported as CSV files. It supports separate recordings under three conditions: **rest**, **talking**, and **after movement**.

> **Research only.** This project is experimental, not a clinical or diagnostic heart-rate monitor. A plausible spectral peak does not necessarily represent the true pulse.

## Current status — V1–V4

| Version | Main functionality |
| --- | --- |
| V1 | Combined facial-region RGB extraction, POS, band-pass filtering, dominant-frequency BPM estimate |
| V2 | Separate forehead/cheek RGB traces and automatic region selection using spectral concentration |
| V3 | Additional diagnostics for face-region placement, raw RGB channels, and frequency spectra; same BPM algorithm as V2 |
| V4 | Revised facial ROI geometry and exploratory movement/illumination artifact flags; flags are diagnostic rather than automatic artifact removal |

The underlying HR estimates remain exploratory. V2 and V3 are expected to produce identical BPM results for matching settings.

## Dataset and naming convention

The current study has **12 participants**, with **three approximately 10-second recordings per participant** (**36 paired video/contact-PPG recordings**).

| Number | Condition | Video | Contact PPG |
| --- | --- | --- | --- |
| `1` | Rest | `NAME1.mp4` | `ppg_NAME1.csv` |
| `2` | Talking | `NAME2.mp4` | `ppg_NAME2.csv` |
| `3` | After movement | `NAME3.mp4` | `ppg_NAME3.csv` |

Place each participant's six files inside `dataset/NAME/`. The scripts use the participant folder's name to match pairs.

```text
remote-ppg/
├── rppg_v1.py
├── rppg_v2.py
├── rppg_v3.py
├── rppg_v4.py
├── validate_dataset.py
├── batch_process.py
├── evaluate.py
├── plot_contact_ppg.py           # Optional reference-PPG visualizer
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/                     # Private; not committed
│   └── NAME/
│       ├── NAME1.mp4
│       ├── ppg_NAME1.csv
│       ├── NAME2.mp4
│       ├── ppg_NAME2.csv
│       ├── NAME3.mp4
│       └── ppg_NAME3.csv
└── results/                     # Local generated outputs; not committed
```

The `dataset/` and `results/` directories are intentionally excluded from version control due to identifiable video footage, physiological measurements, participant labels, and local file paths. Data access and consent must be handled separately from code sharing.

## Setup

A Python **3.12** virtual environment is recommended for the currently used MediaPipe 0.10.21 installation. Check version and package availability against `requirements.txt` on your platform.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Workflow

Run the commands from the project root.

**1. Validate the paired recordings**

```powershell
python validate_dataset.py
```

With the complete current dataset, the expected result is 36 pairs from 12 participant directories. The validator writes `results/summary/recordings_manifest.csv`.

**2. Batch-process the videos**

```powershell
python batch_process.py --dry-run
python batch_process.py --versions v4
# Or compare all versions:
python batch_process.py --versions v1 v2 v3 v4
```

The batch runner invokes each version separately and saves output under `results/individual/<participant>/<condition>/<version>/`. Existing completed runs are reused unless `--force` is supplied. **Run all versions in a single batch command before evaluation:** the current batch runner rewrites `results/summary/batch_results.csv` on each invocation, although individual completed outputs remain cached.

**3. Evaluate the rPPG BPM estimates**

```powershell
python evaluate.py
```

The evaluator uses the **median of valid values in the contact PPG CSV's `BPM` column** as a recording-level reference. It produces:

```text
results/summary/evaluation/
├── evaluated_recordings.csv
├── accuracy_by_condition.csv
├── actual_vs_estimated_v1.png
├── actual_vs_estimated_v2.png
├── actual_vs_estimated_v3.png
├── actual_vs_estimated_v4.png
├── mae_by_condition.png
└── errors_by_recording.png
```

This is a **recording-level heart-rate comparison**, not a synchronized waveform comparison. The evaluator does not require an assumed contact-PPG sampling rate.

**4. Inspect one recording directly (optional)**

```powershell
python rppg_v4.py --video dataset/NAME/NAME1.mp4 --out results/manual_test --skin-tone unknown
```

The `--skin-tone` input is currently stored as metadata; it does not apply a numerical skin-tone correction. Replace `NAME` with a participant's local folder name.

## Results from the current 36 recordings

Mean absolute error (MAE, BPM; 12 recordings per condition):

| Version | Rest | Talking | After movement | Overall |
| --- | ---: | ---: | ---: | ---: |
| V1 | 26.61 | 30.75 | 24.29 | 27.22 |
| V2 | **17.62** | **25.33** | 22.38 | **21.78** |
| V3 | **17.62** | **25.33** | 22.38 | **21.78** |
| V4 | 18.89 | 26.19 | **21.96** | 22.35 |

All four versions produced recording-level estimates for all 36 recordings in this evaluation, but numerical accuracy is not yet adequate for dependable heart-rate measurement. Most versions show negative overall bias (underestimation). V2/V3 have the lowest overall MAE; V4 should **not** be assumed to be more accurate merely because it is newer.

These are **exploratory in-dataset results**: the recordings were inspected during algorithm development and do not constitute independent generalization performance.

## Signal processing and limitations

- Face tracking: MediaPipe Face Mesh provides facial landmarks used to define skin regions of interest.
- RGB extraction: Representative color values are computed for each region over time; the exact region geometry varies by version.
- rPPG: POS processes overlapping, locally normalized RGB windows; a Butterworth band-pass filter isolates approximately 0.7–3.0 Hz (42–180 BPM).
- BPM: A dominant spectral peak from Welch's power spectrum is treated as a **candidate** heart rate. Motion, exposure changes, and periodic environmental noise may produce misleading peaks.
- V4 artifact diagnostics highlight unusually large brightness or facial-position changes. The thresholds are exploratory, not validated clinical quality criteria.
- Contact PPG files contain a waveform column (`PPG_Signal`) and a reported `BPM` column, but the supplied exports have no explicit timestamp column. Estimating sampling frequency from an approximate 10-second recording duration is not sufficient for accurate waveform synchronization.
- The video and contact sensor may start at different times; waveform-level comparison requires a validated timebase and offset. Contact PPG and facial rPPG may also differ in waveform morphology and polarity.
- Recording distance (60–100 cm) is experimental setup guidance, not automatically measured by the code.

## Next steps

1. Verify reference sampling frequency, recording timing, and contact PPG quality for waveform-level evaluation.
2. Develop V5 with an alternative extraction method (e.g. CHROM), better spectral-candidate validation, and meaningful uncertainty reporting.
3. Compare variants with participant-level separation between tuning and evaluation where possible; document that the existing cohort already informed earlier development.

## Privacy and GitHub

Do **not** commit face videos, participant contact PPG CSVs, `.venv/`, or raw results/logs. Keep those local or in an approved restricted research-data store. Before publishing, check `git status` and review tracked files and Git history. `.gitignore` does **not** remove files already committed in the past.

## References

- Wang, W. et al. (2017). *Algorithmic Principles of Remote PPG*. IEEE Transactions on Biomedical Engineering.
- MediaPipe Face Landmarker documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
