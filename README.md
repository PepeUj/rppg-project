# Remote Photoplethysmography (rPPG) — Validation Against Fingertip PPG

A Python research project that estimates heart rate from facial video and validates it against simultaneous **contact (fingertip) PPG recordings**. Facial landmarks come from **MediaPipe Face Mesh**; the pulse signal is extracted with the **Plane-Orthogonal-to-Skin (POS)** method, with **CHROM** as a comparison.

Recordings are made under three conditions: **rest**, **talking**, and **after movement**.

> **Research only.** This project is experimental, not a clinical or diagnostic heart-rate monitor. A plausible spectral peak does not necessarily represent the true pulse.

## Current status

**V8 is the current and best version, and it is frozen.** No further tuning is done on this dataset.

Headline result (V8, scored against a heart rate measured from the contact-PPG waveform, 27 of 36 recordings with a usable reference):

| Condition | n | MAE (BPM) | Median abs. error | Bias | Pearson r | Within ±5 BPM | 95% limits of agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rest | 10 | 6.3 | 1.3 | −5.0 | 0.49 | 80% | −28.1 to +18.0 |
| After movement | 9 | 4.5 | 1.8 | −0.6 | 0.86 | 56% | −13.7 to +12.5 |
| Talking | 8 | 32.3 | 36.2 | −30.7 | −0.42 | 25% | −90.0 to +28.6 |
| Rest + after movement | 19 | 5.4 | 1.4 | −2.9 | 0.83 | 68% | −22.0 to +16.1 |

In short:

- **Rest and after movement agree with the contact sensor** in most recordings (median error below 2 BPM). A few individual recordings fail badly, which is why the mean error and the limits of agreement are much wider than the median.
- **Talking fails.** Five of eight estimates fall between 49 and 63 BPM regardless of the true heart rate, which indicates that facial motion from speech dominates the signal.
- Pooled over all three conditions, V8 does **not** beat a constant guess (MAE 13.4 vs 12.4 BPM), entirely because of the talking condition. For rest + after movement it does (5.4 vs 13.0 BPM).

## Versions

| Version | What changed | Reported BPM comes from |
| --- | --- | --- |
| V1 | Baseline: one combined RGB trace from forehead + cheeks, POS, band-pass, strongest spectral peak | Combined regions |
| V2 | Separate RGB trace per region; region chosen by spectral concentration | Selected region |
| V3 | Diagnostic plots (region placement, raw RGB, spectra); same estimate as V2 | Selected region |
| V4 | Convex-hull cheek masks, lower forehead patch, brightness/motion artifact flags (diagnostic only) | Selected region |
| V5 | Adds CHROM; several spectral candidates per region; cross-region agreement; heuristic confidence score | Windowed candidate consensus |
| V6 | Frequency clustering across regions and methods; per-window BPM timeline | Cluster consensus |
| V7 | **Fix:** spatial mean instead of median over pixels. **Fix:** real frame timestamps instead of nominal FPS. Removes all data-driven selection | Fixed in advance: POS on combined regions |
| V8 | **Fix:** frames rotated upright (OpenCV ignored the phone's rotation tag, so V1–V7 analysed sideways faces and never obtained a forehead region). **Fix:** cheek patches moved below glasses; taller forehead band | Fixed in advance: POS on combined regions |

V5 and V6 require `rppg_v4.py` in the same folder; V7 and V8 use it for plotting helpers.

### Three problems found during development

1. **Sideways frames.** Portrait phone video is stored rotated with a metadata tag. Our OpenCV build did not apply the tag, so V1–V7 processed sideways faces: the forehead region failed in every frame and the cheek regions landed inside glasses lenses. V8 detects the upright orientation itself.
2. **Lagging reference.** The contact device's `BPM` column is a running value that lags behind its own waveform. Heart rate usually fell during a recording, so the column read high. Measuring beat-to-beat intervals from the waveform removes this lag and roughly halves the apparent error at rest and after movement (V8: 12.4 → 6.3 and 9.8 → 4.5 BPM).
3. **Pixel median.** V1–V6 took the median over 8-bit pixels, which quantises a pulse signal that is smaller than one grey level. V7 uses the mean. On its own this had a modest effect.

## Results by version

**A. Original reference (median of the device's `BPM` column), all 36 recordings.** MAE in BPM.

| Version | Rest | Talking | After movement | Overall MAE | Overall bias | Pearson r | Within ±5 BPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 26.6 | 30.8 | 24.3 | 27.2 | −15.6 | 0.06 | 17% |
| V2 | 17.6 | 25.3 | 22.4 | 21.8 | −21.4 | 0.27 | 22% |
| V3 | 17.6 | 25.3 | 22.4 | 21.8 | −21.4 | 0.27 | 22% |
| V4 | 18.9 | 26.2 | 22.0 | 22.3 | −15.0 | 0.15 | 28% |
| V5 | 16.9 | 19.6 | 24.3 | 20.3 | −16.7 | 0.11 | 28% |
| V6 | 15.9 | 21.4 | 21.4 | 19.6 | −14.4 | 0.05 | 31% |
| V7 | 14.5 | 21.6 | 19.1 | 18.4 | −16.2 | 0.20 | 36% |
| V8 | **12.4** | 25.2 | **9.8** | **15.8** | −14.1 | **0.30** | **39%** |

**B. Waveform reference, 27 recordings with a usable reference.** MAE in BPM.

| Version | Rest (n=10) | Talking (n=8) | After movement (n=9) | Overall MAE | Overall median abs. error | Within ±5 BPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 21.6 | 31.2 | 23.4 | 25.0 | 24.3 | 22% |
| V2 | 9.0 | 27.6 | 18.6 | 17.7 | 7.5 | 41% |
| V3 | 9.0 | 27.6 | 18.6 | 17.7 | 7.5 | 41% |
| V4 | 13.7 | 28.9 | 21.5 | 20.8 | 11.9 | 26% |
| V5 | 12.9 | **19.8** | 17.7 | 16.5 | 6.6 | 44% |
| V6 | 12.4 | 21.3 | 18.6 | 17.1 | 7.5 | 37% |
| V7 | 9.3 | 21.0 | 17.4 | 15.5 | 5.6 | 48% |
| V8 | **6.3** | 32.3 | **4.5** | **13.4** | **1.9** | **56%** |

Notes on these tables:

- V8 is best overall and best at rest and after movement under both references. It is **not** best for talking, where no version works.
- V2 and V3 are identical by design (V3 only adds plots).
- The Friedman test for a difference in absolute error between conditions is not significant for V8 (χ² = 4.57, p = 0.10), but after exclusions only 7 participants have all three conditions, so the test is underpowered.

### Excluded references

Nine recordings are excluded from table B because their waveform reference is doubtful. The rule: the beat-based and spectral heart rates differ by more than 8 BPM, or the beat intervals are highly irregular (coefficient of variation above 0.20).

- **Six** are all recordings of two participants whose contact-PPG files were logged in a different format (about 100 rows per second instead of about 1000, much weaker signal).
- **Three** are single recordings (two talking, one after movement).

Statistics should be reported both with and without these recordings.

## Dataset and naming convention

The study has **12 participants**, with **three approximately 10-second recordings per participant** (**36 paired video/contact-PPG recordings**). Recording lengths vary from about 9 to 15 seconds because camera and sensor were started and stopped by hand.

| Number | Condition | Video | Contact PPG |
| --- | --- | --- | --- |
| `1` | Rest | `NAME1.mp4` | `ppg_NAME1.csv` |
| `2` | Talking | `NAME2.mp4` | `ppg_NAME2.csv` |
| `3` | After movement | `NAME3.mp4` | `ppg_NAME3.csv` |

Place each participant's six files inside `dataset/NAME/`. The scripts use the participant folder's name to match pairs.

Contact-PPG CSVs are semicolon-separated with decimal commas and no timestamp column. Most use the columns `Tension_Brute_V; BPM; Enveloppe_superieur; Signal_PPG`; two participants' files use `Raw_Voltage_V; BPM; Upper_Envelope; PPG_Signal`.

```text
remote-ppg/
├── rppg_v1.py ... rppg_v8.py     # rPPG pipeline versions (V8 is current)
├── validate_dataset.py           # Check that every video has a PPG file
├── batch_process.py              # Run chosen versions on every recording
├── evaluate.py                   # Recording-level BPM vs device BPM column
├── reference_from_waveform.py    # Recompute the reference from the PPG waveform
├── evaluate_stats.py             # Agreement statistics and Bland-Altman plots
├── results_figure.py             # Overview figure for one version
├── waveform_analysis.py          # Aligned waveform comparison per recording
├── analyze_v5.py                 # Retrospective diagnostics for V5
├── plot_contact_ppg.py           # Optional reference-PPG visualizer
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/                      # Private; not committed
└── results/                      # Local generated outputs; not committed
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

Expected: 36 pairs from 12 participant directories. Writes `results/summary/recordings_manifest.csv`.

**2. Batch-process the videos**

```powershell
python batch_process.py --dry-run
python batch_process.py --versions v8
```

Each version runs as a separate process and writes to `results/individual/<participant>/<condition>/<version>/`. Completed runs are reused unless `--force` is given. Rows from earlier versions are kept in `results/summary/batch_results.csv`, so versions can be run one at a time.

After a V8 run, open several `face_regions.png` files: the face must be upright with three patches on bare skin.

**3. Evaluate against the device's BPM column**

```powershell
python evaluate.py
```

Writes `results/summary/evaluation/evaluated_recordings.csv` and summary plots.

**4. Recompute the reference from the waveform**

```powershell
python reference_from_waveform.py
```

Writes `evaluated_recordings_waveform.csv` and prints, per recording, the device value, the waveform value, and whether the reference is flagged doubtful.

**5. Agreement statistics**

```powershell
python evaluate_stats.py --evaluation results/summary/evaluation/evaluated_recordings_waveform.csv --out results/summary/statistics_clean --exclude-doubtful
```

Reports bias, 95% limits of agreement, MAE, RMSE, Pearson r, the share within ±5 BPM, the error of a constant guess, and a Friedman test across conditions. Saves one Bland-Altman plot per version. Omit `--exclude-doubtful` for all 36 recordings, or use `--exclude-participants NAME NAME`.

**6. Figures**

```powershell
python results_figure.py
python waveform_analysis.py
```

`results_figure.py` saves `results/summary/results_overview.png` (estimated vs reference, and per-recording error by condition). `waveform_analysis.py` aligns each rPPG waveform with its contact-PPG waveform and saves one figure per recording plus `waveform_summary.csv`; its `match_rank` compares each true pair against mismatched pairs, because a best-lag correlation is always fairly high.

**7. Inspect one recording directly (optional)**

```powershell
python rppg_v8.py --video dataset/NAME/NAME1.mp4 --out results/manual_test
```

## Signal processing (V8)

- **Orientation:** the first frames are tested in four rotations; the one with an upright face is applied to the whole video.
- **Regions:** a forehead band above the eyebrows and a round patch on each lower cheek, defined from Face Mesh landmarks.
- **RGB extraction:** spatial mean of the usable pixels in each region per frame, resampled onto a uniform grid using the real frame timestamps.
- **Pulse signal:** POS on overlapping 1.6 s windows, then a third-order Butterworth band-pass at 0.7–3.0 Hz (42–180 BPM).
- **Heart rate:** strongest peak of a Hann-windowed periodogram over the whole recording. The reported value always comes from POS on the combined regions; CHROM and per-region estimates are saved for comparison only.
- **Reference:** contact-PPG waveform band-passed to 0.7–3.5 Hz, one peak per beat, heart rate = 60 / median beat interval.

## Limitations

- **No held-out data.** The same 36 recordings were inspected throughout development. The V7 and V8 changes are bug fixes rather than threshold tuning, but the results are still in-dataset.
- **Hand-held camera with auto-exposure.** In the inspected videos the whole frame drifts by tens of pixels and skin brightness wanders by several grey levels, about ten times the size of the pulse signal.
- **Short recordings.** About 10 s gives a spectral resolution of about 6 BPM, and heart rate often changes by 20–40 BPM within a recording, especially after movement.
- **No synchronisation.** Camera and sensor were started by hand, so waveform comparison relies on alignment after the fact.
- **Contact-PPG sampling rate not confirmed.** Most files contain about 1000 rows per second, inferred from row counts and beat intervals; this should be verified against the device firmware.
- **Small samples per condition** (8–10 after exclusions), so single failures strongly affect means and limits of agreement.
- **Region placement is not validated per recording.** A fringe can cover the forehead band, and cheek patches can touch the lower rim of glasses.
- **Skin tone** is recorded as metadata only.

## Privacy and GitHub

Do **not** commit face videos, participant contact PPG CSVs, `.venv/`, or raw results/logs. Result figures such as `face_regions.png` show participants' faces. Keep those local or in an approved restricted research-data store. Before publishing, check `git status` and review tracked files and Git history. `.gitignore` does **not** remove files already committed in the past.

## References

- Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017). Algorithmic Principles of Remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7).
- de Haan, G., & Jeanne, V. (2013). Robust Pulse Rate From Chrominance-Based rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10).
- Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476).
- MediaPipe Face Landmarker documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker

### Libraries

- **NumPy:** Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., ... & Oliphant, T. E. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362.
- **pandas:** McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference* (pp. 56–61).
- **SciPy:** Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., ... & van Mulbregt, P. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272.
- **Matplotlib:** Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
- **OpenCV:** Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*, 25(11), 120–123.
- **MediaPipe:** Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., ... & Grundmann, M. (2019). MediaPipe: A framework for building perception pipelines. *arXiv preprint arXiv:1906.08172*.