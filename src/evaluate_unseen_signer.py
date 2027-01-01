import json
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn


DATASET_FILE = Path("data/processed/landmarks_dataset.npz")
OUTPUT_DIR = Path("data/processed")
EXCLUDED_LABELS = {"agree", "bad"}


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


def save_confusion_matrix(y_true, y_pred, labels, path, title):
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        xticks_rotation=90,
        colorbar=False,
    )
    display.ax_.set_title(title)
    display.figure_.set_size_inches(8, 7)
    display.figure_.tight_layout()
    display.figure_.savefig(path, dpi=160)
    plt.close(display.figure_)


def main():
    if not DATASET_FILE.exists():
        raise SystemExit("Run src/normalize_landmarks.py first.")

    with np.load(DATASET_FILE, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)
        groups = data["groups"].astype(str)

    train_mask = groups == "person1"
    test_mask = groups == "person2"
    train_words = set(y[train_mask].tolist())
    test_words = set(y[test_mask].tolist())
    labels = sorted((train_words & test_words) - EXCLUDED_LABELS)

    if len(labels) < 2:
        raise SystemExit(
            "Need at least two labels recorded by both person1 and person2."
        )

    train_mask &= np.isin(y, labels)
    test_mask &= np.isin(y, labels)
    train_X, train_y = X[train_mask], y[train_mask]
    test_X, test_y = X[test_mask], y[test_mask]

    if any(np.sum(train_y == label) < 2 for label in labels):
        raise SystemExit("Each evaluated word needs at least two person1 samples.")

    print("Signer-held-out evaluation")
    print("Train signer: person1")
    print("Test signer: person2")
    print(f"Evaluated words ({len(labels)}): {', '.join(labels)}")
    print(f"Training clips: {len(train_y)}")
    print(f"Test clips: {len(test_y)}")
    print()

    baseline = make_pipeline(
        StandardScaler(),
        SVC(C=2.0, kernel="rbf", class_weight="balanced", random_state=42),
    )
    baseline.fit(summarize_sequences(train_X), train_y)
    baseline_pred = baseline.predict(summarize_sequences(test_X))
    baseline_accuracy = float(accuracy_score(test_y, baseline_pred))

    save_confusion_matrix(
        test_y,
        baseline_pred,
        labels,
        OUTPUT_DIR / "unseen_signer_baseline_confusion_matrix.png",
        "Baseline: person2 held out",
    )

    X_train = train_X.reshape(len(train_X), train_X.shape[1], -1)
    X_test = test_X.reshape(len(test_X), test_X.shape[1], -1)
    frame_values = X_train.reshape(-1, X_train.shape[-1])
    mean = frame_values.mean(axis=0)
    scale = frame_values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    X_train = ((X_train - mean) / scale).astype(np.float32)
    X_test = ((X_test - mean) / scale).astype(np.float32)

    label_to_id = {label: index for index, label in enumerate(labels)}
    train_ids = np.asarray([label_to_id[label] for label in train_y], dtype=np.int64)

    torch.manual_seed(42)
    torch.set_num_threads(2)
    gru = GRUClassifier(input_size=X_train.shape[-1], class_count=len(labels))
    optimizer = torch.optim.AdamW(gru.parameters(), lr=0.003, weight_decay=0.001)
    loss_function = nn.CrossEntropyLoss()
    train_tensor = torch.from_numpy(X_train)
    target_tensor = torch.from_numpy(train_ids)

    gru.train()
    for _ in range(60):
        optimizer.zero_grad()
        logits = gru(train_tensor)
        loss = loss_function(logits, target_tensor)
        loss.backward()
        optimizer.step()

    gru.eval()
    with torch.no_grad():
        pred_ids = (
            gru(torch.from_numpy(X_test)).argmax(dim=1).cpu().numpy()
        )
    gru_pred = np.asarray(labels)[pred_ids]
    gru_accuracy = float(accuracy_score(test_y, gru_pred))

    save_confusion_matrix(
        test_y,
        gru_pred,
        labels,
        OUTPUT_DIR / "unseen_signer_gru_confusion_matrix.png",
        "GRU: person2 held out",
    )

    results = {
        "train_signer": "person1",
        "test_signer": "person2",
        "excluded_labels": sorted(EXCLUDED_LABELS),
        "evaluated_labels": labels,
        "training_samples": int(len(train_y)),
        "test_samples": int(len(test_y)),
        "baseline_accuracy": baseline_accuracy,
        "gru_accuracy": gru_accuracy,
    }
    (OUTPUT_DIR / "unseen_signer_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(f"Baseline accuracy: {baseline_accuracy:.3f}")
    print(classification_report(test_y, baseline_pred, labels=labels, zero_division=0))
    print(f"GRU accuracy: {gru_accuracy:.3f}")
    print(classification_report(test_y, gru_pred, labels=labels, zero_division=0))
    print(f"Metrics saved: {OUTPUT_DIR / 'unseen_signer_metrics.json'}")
    print(
        "This evaluation covers only the shared labels listed above; "
        "it is not a 20-word unseen-signer score."
    )


if __name__ == "__main__":
    main()
