
# ------------------------------------------------------------
# DATASET VALIDATION - REMOTE PPG PROJECT
# ------------------------------------------------------------
# Find all participant recordings and check whether each video
# has a corresponding contact PPG CSV file.
#
# Filename convention:
# NAME1.mp4       <-> ppg_NAME1.csv   (Rest)
# NAME2.mp4       <-> ppg_NAME2.csv   (Talking)
# NAME3.mp4       <-> ppg_NAME3.csv   (After movement)
#
# The script creates a manifest containing all recording pairs.
# It does NOT modify any original files.

from pathlib import Path
import csv
import re

DATASET = Path("dataset")
OUTPUT = Path("results/summary/recordings_manifest.csv")

CONDITIONS = {
    "1": "rest",
    "2": "talking",
    "3": "post_movement"
}


def validate_dataset():
    if not DATASET.is_dir():
        raise FileNotFoundError("Dataset folder not found.")

    records = []
    errors = []

    # Each participant has their own subfolder.
    participants = sorted(
        p for p in DATASET.iterdir() if p.is_dir()
    )

    for participant in participants:
        print(f"\nChecking participant: {participant.name}")

        for number, condition in CONDITIONS.items():

            # Construct the expected filenames.
            video = participant / f"{participant.name}{number}.mp4"
            ppg = participant / f"ppg_{participant.name}{number}.csv"

            video_exists = video.is_file()
            ppg_exists = ppg.is_file()

            # Check whether both recordings exist.
            if not video_exists or not ppg_exists:
                errors.append(
                    f"{participant.name} / {condition}: "
                    f"video={video_exists}, ppg={ppg_exists}"
                )
                continue

            # Count actual CSV data rows.
            # Header is excluded. No sampling rate is assumed.
            with ppg.open("r", encoding="utf-8-sig") as f:
                reader = csv.reader(f, delimiter=";")
                next(reader, None)
                samples = sum(
                    1 for row in reader
                    if any(cell.strip() for cell in row)
                )

            records.append({
                "participant": participant.name,
                "condition": condition,
                "measurement": number,
                "video": video.as_posix(),
                "ppg": ppg.as_posix(),
                "ppg_samples": samples,
                "ppg_sampling_hz": "",
                "start_offset_s": "",
            })

            print(
                f"  OK: {condition} "
                f"({samples} PPG samples)"
            )

    # Write the manifest only after scanning the dataset.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "participant", "condition", "measurement",
                "video", "ppg", "ppg_samples",
                "ppg_sampling_hz", "start_offset_s"
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"\nValid recording pairs: {len(records)}")
    print(f"Participant folders: {len(participants)}")
    print(f"Problems found: {len(errors)}")

    for error in errors:
        print("WARNING:", error)

    print(f"\nManifest saved to: {OUTPUT}")


if __name__ == "__main__":
    validate_dataset()
