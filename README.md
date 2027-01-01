# Real-Time Indian Sign Language Word Recognition

A Python machine learning prototype for recognizing 20 isolated Indian Sign Language (ISL) words from webcam hand landmarks.

MediaPipe extracts two-hand landmarks. The project compares an RBF SVM baseline with a CPU GRU sequence model.

## Current status

- Webcam preview and hand landmark tracking work locally.
- The recorder saves 30-frame landmark samples.
- Landmark normalization, baseline training, and GRU training are implemented.
- The current pilot contains 66 clips across 20 labels.

Pilot scores from a random sample split:

| Model | Accuracy |
| --- | ---: |
| RBF SVM baseline | 0.750 |
| CPU GRU | 0.850 |

The test split had only 20 clips, with some labels represented by one clip or none. These scores are preliminary and are not an unseen-signer evaluation. Samples currently use the signer ID person1.

## Setup on Windows

Use Python 3.13 or another version supported by MediaPipe and PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

## Run the pipeline

Preview the webcam:

```powershell
python webcam_check.py
```

Preview hand landmarks:

```powershell
python hand_preview.py
```

Record 30-frame samples. Press Space once per sample and Q to quit:

```powershell
python src\record_samples.py --word hello --signer person1 --count 3
```

Normalize all saved samples:

```powershell
python src\normalize_landmarks.py
```

Train the baseline:

```powershell
python src\train_baseline.py
```

Train the GRU:

```powershell
python src\train_gru.py
```

## Vocabulary and dataset

The current word list is in [config/labels.txt](config/labels.txt). Labels are English glosses for ISL signs; use a reliable ISL reference or instructor when recording.

The list began from the [Indian Sign Language Real-life Words dataset](https://data.mendeley.com/datasets/s6kgb6r3ss/2), which contains static images. The current vocabulary has been customized, and this project records its own sequences.

## Privacy

Local recordings, downloaded model files, and trained model files are excluded by .gitignore. Webcam previews are not saved as videos; the recorder saves landmark coordinates in local NumPy files.

