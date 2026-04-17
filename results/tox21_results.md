# Tox21 Results

Dataset: 7,823 molecules, 12 toxicity tasks
Split: 6,258 train / 782 validation / 783 test (scaffold-based)
Atom features: 75 per atom
Metric: ROC-AUC (averaged across all 12 tasks)
Epochs: 50
Batch size: 100

## Task names

NR-AR, NR-AR-LBD, NR-AhR, NR-Aromatase, NR-ER, NR-ER-LBD,
NR-PPAR-gamma, SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53

## Model 1 — Baseline GraphConvModel (DeepChem built-in)

Training ROC-AUC : 0.9523248397633176
Test ROC-AUC     : 0.682728049703509

## Model 2 — Custom GCN (TensorFlow/Keras)

Architecture:
  GraphConv(128, Tanh) + BatchNorm + GraphPool  (Block 1)
  GraphConv(128, Tanh) + BatchNorm + GraphPool  (Block 2)
  Dense(256, Tanh) + BatchNorm
  GraphGather (512-dim output)
  Dense(24) → Reshape(12, 2) → Softmax

Training ROC-AUC : 0.97386277378323
Test ROC-AUC     : 0.718126107502323

## Model 3 — Custom GCN (PyTorch)

Architecture: identical to TensorFlow model

Training ROC-AUC : 0.9795175142305571
Test ROC-AUC     : 0.6909507357640653

## Summary

| Model | Train ROC-AUC | Test ROC-AUC | Train/Test Gap |
|-------|--------------|-------------|----------------|
| Baseline GraphConvModel | 0.9523 | 0.6827 | 0.2696 |
| Custom TF GCN | 0.9739 | 0.7181 | 0.2558 |
| Custom PyTorch GCN | 0.9795 | 0.6910 | 0.2885 |

Note: A test ROC-AUC above 0.5 is better than random. Scores of 0.68–0.72 are
consistent with published results on Tox21 under scaffold-based splitting, which
places structurally novel molecules in the test set.
