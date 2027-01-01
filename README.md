# Real-Time Indian Sign Language Word Recognition

A Python machine learning project exploring recognition of 20 isolated Indian Sign Language (ISL) words from webcam video. MediaPipe extracts hand landmarks; the planned models are a simple baseline and an LSTM or GRU sequence model.

## Current status

- Webcam preview works.
- MediaPipe detects hand landmarks on the CPU.
- A recorder saves 30-frame landmark samples by word and signer.
- Normalization, model training, signer-held-out evaluation, and the live prediction demo are still in progress.

This is an experimental word-recognition prototype, not a general ISL translation system.

## Setup on Windows

Use Python 3.13 or a compatible Python version.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

Check the webcam:

```powershell
python webcam_check.py
```

Press Q to close the preview.

Check hand landmarks:

```powershell
python hand_preview.py
```

Press Q to close. Green dots indicate detected landmarks.

## Record samples

The recorder captures 30 frames each time you press Space. Press Space once per sample; press Q to stop early.

```powershell
python src\record_samples.py --word agree --signer person1 --count 10
```

Use a consistent signer ID such as person1. Record the actual ISL sign for the selected word, following a reliable ISL reference or instructor. For unseen-signer evaluation, recordings from multiple signers are needed.

Samples are saved as compressed NumPy files under data/recordings/<signer>/<word>/.

## Word labels

The starter list is in config/labels.txt. It is based on the 20-word Indian Sign Language Real-life Words dataset, with decide replacing assistance and know replacing become and hello replacing from and welcome replacing pain and play replacing pray and help replacing secondary and sick replacing skin and health replacing small and pay replacing specific and cancel replacing stand and kill replacing today and wear replacing warn and namaste replacing which and month replacing work and week replacing you for this project. The source dataset contains static images, so this project records its own short sequences for temporal modeling. See the [dataset page](https://data.mendeley.com/datasets/s6kgb6r3ss/2).

## Privacy and repository contents

Local recordings, downloaded model files, and the virtual environment are excluded by .gitignore. Do not commit recordings of other people without their informed permission.

## Planned work

1. Normalize landmark sequences.
2. Train and compare a simple baseline with an LSTM or GRU.
3. Report accuracy and a confusion matrix using a signer-held-out split.
4. Build a webcam demo that displays a prediction, confidence, and an unsure result below a confidence threshold.















