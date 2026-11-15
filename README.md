# Face-video remote PPG baseline

Research-only Python project to estimate pulse-related color variations from a face video (MediaPipe FaceMesh + POS) and optionally align to a measured contact PPG CSV.

## Setup

Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Video only:

```bash
python rppg.py --video examples/ppg_Will1.mp4 --skin-tone III --out results
```

Video + contact PPG (replace 100 with **actual** CSV sampling frequency):

```bash
python rppg.py --video examples/ppg_Will1.mp4 --ppg examples/ppg_Will1.csv --ppg-fs 100 --skin-tone III --max-shift 5 --out results
```

If reference timestamps are available, use `--ppg-time-column COLUMN` instead of `--ppg-fs`. If the start offset is known, use `--manual-offset SECONDS` (video time minus contact-PPG time).

**Do not assume 100 Hz**: it is an example only. The supplied CSV has no timestamp column; obtain the actual reference device export sampling frequency before aligning. The CSV uses semicolons and decimal commas, supported automatically.

Outputs: `rppg_signal.csv`, `comparison.png`, `metrics.json`.

## Method and caveats

- MediaPipe FaceMesh extracts cheek and forehead RGB samples. Median skin color across detected regions is computed per frame. Missed detections are interpolated; recordings with <70% face detections fail.
- POS algorithm (Wang et al., 2017) on normalized RGB using 1.6-second overlapping windows; Butterworth 0.7–3 Hz (42–180 BPM) bandpass; Welch peak heart rate estimate.
- Fitzpatrick skin tone is self-reported **metadata**, not an unjustified numerical correction. Evaluate results across skin-tone groups and lighting conditions; signal quality can vary substantially.
- Alignment maximizes absolute waveform correlation within ±5 seconds by default. Pulse periodicity makes several offsets plausible; inspect the plot and use manual offset or a synchronized event if available. Video and contact PPG may differ in polarity and morphology.
- The 60–100 cm distance is a recording recommendation, not a measurement automatically inferred from video. Use steady, diffuse lighting, stable camera, minimal head movement, and avoid auto exposure/white balance where possible.
- No medical/diagnostic use. Do not upload identifiable face recordings or physiological measurements to a public repository without explicit permission.

## GitHub

```bash
git init
git add .
git commit -m "Initial remote PPG baseline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

Keep face videos, raw PPG files and results private unless participant consent and data handling approvals permit sharing.

## References

Wang, W. et al. (2017), Algorithmic Principles of Remote PPG, IEEE Transactions on Biomedical Engineering. MediaPipe Face Mesh documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
