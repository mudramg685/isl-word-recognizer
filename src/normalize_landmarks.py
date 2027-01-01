from pathlib import Path

import numpy as np


RECORDINGS_DIR = Path("data/recordings")
LABELS_FILE = Path("config/labels.txt")
OUTPUT_FILE = Path("data/processed/landmarks_dataset.npz")


def normalize_sequence(sequence):
    normalized = np.zeros((sequence.shape[0], 2, 66), dtype=np.float32)

    for frame_index, frame in enumerate(sequence):
        for hand_index, hand in enumerate(frame):
            if not np.any(hand):
                continue

            wrist = hand[0].copy()
            scale = float(np.linalg.norm(hand[9, :2] - wrist[:2]))
            if scale < 1e-4:
                scale = float(np.linalg.norm(np.ptp(hand[:, :2], axis=0)))
            if scale < 1e-4:
                scale = 1.0

            local_shape = (hand - wrist) / scale
            normalized[frame_index, hand_index, :63] = local_shape.reshape(-1)
            normalized[frame_index, hand_index, 63:66] = wrist

    return normalized


def main():
    if not LABELS_FILE.exists():
        raise SystemExit(f"Labels file not found: {LABELS_FILE}")
    if not RECORDINGS_DIR.exists():
        raise SystemExit(f"Recordings folder not found: {RECORDINGS_DIR}")

    labels = [
        line.strip()
        for line in LABELS_FILE.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    label_set = set(labels)

    features = []
    sample_labels = []
    signers = []

    for sample_path in sorted(RECORDINGS_DIR.glob("*/*/sample_*.npz")):
        word = sample_path.parent.name
        signer = sample_path.parent.parent.name

        if word not in label_set:
            print(f"Skipping label not in config: {sample_path}")
            continue

        with np.load(sample_path, allow_pickle=False) as sample:
            sequence = sample["landmarks"].astype(np.float32)

        if sequence.shape != (30, 2, 21, 3):
            print(f"Skipping unexpected shape {sequence.shape}: {sample_path}")
            continue

        features.append(normalize_sequence(sequence))
        sample_labels.append(word)
        signers.append(signer)

    if not features:
        raise SystemExit("No valid landmark samples were found.")

    X = np.stack(features).astype(np.float32)
    y = np.asarray(sample_labels, dtype="U32")
    groups = np.asarray(signers, dtype="U64")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_FILE, X=X, y=y, groups=groups)

    print(f"Saved normalized dataset: {OUTPUT_FILE}")
    print(f"Feature shape: {X.shape}")
    print(f"Total samples: {len(y)}")
    print("Samples per label:")
    for word in labels:
        print(f"  {word}: {int(np.sum(y == word))}")
    print("Samples per signer:")
    for signer in sorted(set(groups.tolist())):
        print(f"  {signer}: {int(np.sum(groups == signer))}")


if __name__ == "__main__":
    main()
