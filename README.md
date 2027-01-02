# Real-Time Indian Sign Language Word Recognition

A Python machine learning prototype for recognizing 20 isolated Indian Sign Language (ISL) words from webcam hand landmarks.

MediaPipe extracts two-hand landmarks. The project compares an RBF SVM baseline with a CPU GRU sequence model and includes a webcam demo.

## Current status

- Webcam preview and hand landmark tracking work locally.
- The recorder saves 30-frame landmark samples.
- Landmark normalization, baseline training, GRU training, and the webcam demo are implemented.
- The current local set has 87 clips across 20 labels. The person2 recording set is partial.

Pilot scores from the current 87-clip random sample split:

| Model | Accuracy | Test clips |
| --- | ---: | ---: |
| RBF SVM baseline | 0.852 | 27 |
| CPU GRU | 0.889 | 27 |

These are preliminary sample-level results. The test set is small, and samples from the same signer can appear in both training and test sets.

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

Record 30-frame samples:

```powershell
python src\record_samples.py --word hello --signer person1 --count 3
```

Record the full word list for another signer. The count is the target total for each word, so rerunning resumes at incomplete words:

```powershell
python src\record_all_words.py --signer person2 --count 3
```

Normalize saved samples, train the models, and run the available signer-held-out subset evaluation:

```powershell
python src\normalize_landmarks.py
python src\train_baseline.py
python src\train_gru.py
python src\evaluate_unseen_signer.py
```

The current signer-held-out subset result and confusion matrices are in [reports/unseen_signer_evaluation.md](reports/unseen_signer_evaluation.md). It covers five labels and is not a full 20-word unseen-signer score.

Run the local browser demo:

```powershell
python src\web_app.py
```

Open `http://127.0.0.1:5000` in a browser, choose **Start camera**, and allow webcam access. The browser sends small camera frames only to the local Python server on your computer; frames are processed in memory and are not saved. Press **Stop camera** to end the stream, or Ctrl+C in PowerShell to stop the server. This is a local development app, not a public production website.

The page uses the current GRU checkpoint at `models\gru_cpu.pt` and MediaPipe task file at `models\hand_landmarker.task`. It does not retrain models. The practice flow links to the official ISLRTC dictionary so visitors can look up a word before trying it; the site does not copy or host dictionary videos. A results section shows both random-split and signer-held-out pilot scores, the five-word scope, and confusion matrices.

Run the OpenCV webcam demo:

```powershell
python src\webcam_demo.py
```

The demo shows the predicted word and confidence. It displays unsure below a 60% confidence threshold. Press Q to close.

## Vocabulary and dataset

The current word list is in [config/labels.txt](config/labels.txt). Labels are English glosses for ISL signs; use a reliable ISL reference or instructor when recording.

The list began from the [Indian Sign Language Real-life Words dataset](https://data.mendeley.com/datasets/s6kgb6r3ss/2), which contains static images. The current vocabulary has been customized, and this project records its own sequences.

## Privacy

Local recordings, downloaded model files, and trained model files are excluded by .gitignore. Webcam previews are not saved as videos; the recorder saves landmark coordinates in local NumPy files.
