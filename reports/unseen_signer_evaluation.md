# Unseen-Signer Subset Evaluation

This evaluation trains on samples tagged person1 and tests on samples tagged person2.

- Evaluated words: afraid, college, decide, doctor, hello
- Training clips: 21
- Test clips: 15, with 3 examples per evaluated word
- Baseline RBF SVM accuracy: 0.600 (9 of 15)
- CPU GRU accuracy: 0.467 (7 of 15)

The labels agree and bad were excluded because friends may have contributed to their person1 clips. The remaining 13 labels do not yet have person2 samples, so this is not a full 20-word unseen-signer result. All numbers are preliminary because each evaluated word has only three test clips.

![Baseline confusion matrix](unseen_signer_baseline_confusion_matrix.png)

![GRU confusion matrix](unseen_signer_gru_confusion_matrix.png)
