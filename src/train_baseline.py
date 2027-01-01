from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATASET_FILE = Path("data/processed/landmarks_dataset.npz")
MODEL_FILE = Path("models/baseline.joblib")
MATRIX_FILE = Path("data/processed/baseline_confusion_matrix.png")


def summarize_sequences(X):
    mean = X.mean(axis=1)
    spread = X.std(axis=1)
    movement = X[:, -1] - X[:, 0]
    return np.concatenate(
        [
            mean.reshape(len(X), -1),
            spread.reshape(len(X), -1),
            movement.reshape(len(X), -1),
        ],
        axis=1,
    )


def main():
    if not DATASET_FILE.exists():
        raise SystemExit(
            "Normalized data not found. Run python src/normalize_landmarks.py first."
        )

    with np.load(DATASET_FILE, allow_pickle=False) as dataset:
        X = dataset["X"].astype(np.float32)
        y = dataset["y"].astype(str)
        groups = dataset["groups"].astype(str)

    labels = np.unique(y)
    if len(labels) < 2:
        raise SystemExit("Need at least two word labels to train.")

    features = summarize_sequences(X)

    train_X, test_X, train_y, test_y = train_test_split(
        features,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=2.0,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )
    model.fit(train_X, train_y)
    predictions = model.predict(test_X)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    MATRIX_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    display = ConfusionMatrixDisplay.from_predictions(
        test_y,
        predictions,
        labels=labels,
        xticks_rotation=90,
        colorbar=False,
    )
    display.figure_.set_size_inches(13, 11)
    display.figure_.tight_layout()
    display.figure_.savefig(MATRIX_FILE, dpi=160)
    plt.close(display.figure_)

    signer_count = len(np.unique(groups))
    print("Pilot baseline: RBF SVM on sequence summary features")
    print(f"Samples: {len(y)}")
    print(f"Words: {len(labels)}")
    print(f"Accuracy: {accuracy_score(test_y, predictions):.3f}")
    print(f"Model saved: {MODEL_FILE}")
    print(f"Confusion matrix saved: {MATRIX_FILE}")
    print()
    print(classification_report(test_y, predictions, labels=labels, zero_division=0))
    if signer_count < 2:
        print(
            "NOTE: This is a random sample split, not an unseen-signer test. "
            "Current samples are tagged with one signer ID."
        )


if __name__ == "__main__":
    main()
