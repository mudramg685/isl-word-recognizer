from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from torch import nn


DATASET_FILE = Path("data/processed/landmarks_dataset.npz")
MODEL_FILE = Path("models/gru_cpu.pt")
MATRIX_FILE = Path("data/processed/gru_confusion_matrix.png")


class GRUClassifier(nn.Module):
    def __init__(self, input_size, class_count):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=48,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(48, class_count)

    def forward(self, sequence):
        _, hidden = self.gru(sequence)
        return self.classifier(self.dropout(hidden[-1]))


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

    # Each frame becomes 132 values: two hands with 66 values each.
    X = X.reshape(len(X), X.shape[1], -1)

    train_indices, test_indices = train_test_split(
        np.arange(len(y)),
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    # Fit scaling values on training data only.
    training_frames = X[train_indices].reshape(-1, X.shape[-1])
    mean = training_frames.mean(axis=0)
    scale = training_frames.std(axis=0)
    scale[scale < 1e-6] = 1.0
    X = ((X - mean) / scale).astype(np.float32)

    label_to_id = {label: index for index, label in enumerate(labels)}
    y_ids = np.asarray([label_to_id[label] for label in y], dtype=np.int64)

    torch.manual_seed(42)
    torch.set_num_threads(2)
    train_X = torch.from_numpy(X[train_indices])
    train_y = torch.from_numpy(y_ids[train_indices])
    test_X = torch.from_numpy(X[test_indices])

    model = GRUClassifier(input_size=X.shape[-1], class_count=len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    loss_function = nn.CrossEntropyLoss()

    model.train()
    for _ in range(60):
        optimizer.zero_grad()
        logits = model(train_X)
        loss = loss_function(logits, train_y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(test_X).argmax(dim=1).cpu().numpy()

    true_labels = np.asarray(labels)[y_ids[test_indices]]
    predicted_labels = np.asarray(labels)[predictions]

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    MATRIX_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels.tolist(),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        },
        MODEL_FILE,
    )

    display = ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        labels=labels,
        xticks_rotation=90,
        colorbar=False,
    )
    display.figure_.set_size_inches(13, 11)
    display.figure_.tight_layout()
    display.figure_.savefig(MATRIX_FILE, dpi=160)
    plt.close(display.figure_)

    print("Pilot sequence model: CPU GRU")
    print(f"Samples: {len(y)}")
    print(f"Words: {len(labels)}")
    print(f"Accuracy: {accuracy_score(true_labels, predicted_labels):.3f}")
    print(f"Model saved: {MODEL_FILE}")
    print(f"Confusion matrix saved: {MATRIX_FILE}")
    print()
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=labels,
            zero_division=0,
        )
    )
    if len(np.unique(groups)) < 2:
        print(
            "NOTE: This is a random sample split, not an unseen-signer test. "
            "Current samples are tagged with one signer ID."
        )


if __name__ == "__main__":
    main()
