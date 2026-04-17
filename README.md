# Graph Convolutional Networks — Molecular Property Prediction

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/DeepChem-2.8.1-purple?style=flat-square"/>
  <img src="https://img.shields.io/badge/PyTorch-2.10-red?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?style=flat-square&logo=googlecolab"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square"/>
</p>

Graph Convolutional Networks (GCNs) for molecular toxicity prediction and blood-brain barrier penetration prediction, implemented in both TensorFlow and PyTorch using the DeepChem library.

---

## What this project does

Molecules are naturally represented as graphs: atoms are nodes with feature vectors (atomic number, charge, hybridization, aromaticity, etc.) and chemical bonds are edges. Standard CNNs cannot process this irregular structure, but Graph Convolutional Networks can — by aggregating each atom's features with those of its bonded neighbors, then pooling across all atoms into a fixed-size molecular embedding.

This project trains GCN models on two molecular datasets:

**Tox21** (12-task toxicity prediction, 7,823 molecules) — the in-lab dataset, demonstrating GCNs on a multi-task imbalanced classification problem. Three model implementations are compared: DeepChem's built-in `GraphConvModel`, a custom GCN in TensorFlow/Keras, and a custom GCN in PyTorch.

**BBBP** (Blood-Brain Barrier Penetration, 2,039 drug molecules) — the post-lab dataset, using a custom 3-block deeper GCN to predict whether a drug can cross the blood-brain barrier.

---

## Results

### Tox21 dataset (12-task toxicity prediction)

Dataset split: 6,258 train / 782 validation / 783 test molecules. Metric: ROC-AUC (averaged across 12 tasks).

| Model | Train ROC-AUC | Test ROC-AUC |
|-------|--------------|-------------|
| Baseline `GraphConvModel` (DeepChem) | 0.9523 | 0.6827 |
| Custom GCN — TensorFlow | 0.9739 | 0.7181 |
| Custom GCN — PyTorch | 0.9795 | 0.6910 |

The large train/test gap (0.27–0.30) is expected for Tox21 due to its severe class imbalance and the structural diversity between train and test splits (scaffold-based splitting ensures test molecules are structurally different from training molecules).

Tox21 tasks:
`NR-AR`, `NR-AR-LBD`, `NR-AhR`, `NR-Aromatase`, `NR-ER`, `NR-ER-LBD`, `NR-PPAR-gamma`, `SR-ARE`, `SR-ATAD5`, `SR-HSE`, `SR-MMP`, `SR-p53`

### BBBP dataset (blood-brain barrier penetration)

Dataset split: 1,631 train / 204 validation / 204 test molecules. Metric: ROC-AUC.

| Model | Train ROC-AUC | Test ROC-AUC | Train/Test Gap |
|-------|--------------|-------------|----------------|
| Baseline `GraphConvModel` (DeepChem) | 0.9995 | 0.6822 | 0.3173 |
| Custom 3-block GCN (PyTorch) | 0.9995 | **0.7272** | **0.2722** |

The custom model achieves 4.5% higher test ROC-AUC and a 14% smaller train/test gap compared to the baseline, demonstrating that the deeper, wider architecture with Dropout generalizes better on this small dataset.

Custom GCN training loss progression:

| Epoch | Loss |
|-------|------|
| 1 | 1.0611 |
| 10 | 0.3027 |
| 20 | 0.1652 |
| 30 | 0.1283 |
| 40 | 0.1197 |
| 50 | 0.1080 |

---

## Repository structure

```
gcn-molecular-property-prediction/
├── README.md                     ← This file
├── METHODOLOGY.md                ← Full background and technical explanation
├── requirements.txt              ← Python dependencies
├── .gitignore                    ← Excludes downloaded datasets, model files
│
├── notebooks/
│   └── gcn_tox21_bbbp.ipynb     ← Main notebook — run this in Colab
│
├── results/
│   ├── tox21_results.md          ← Exact Tox21 scores for all three models
│   └── bbbp_results.md           ← BBBP training loss + model comparison
│
└── assets/
    └── gcn_architecture.md       ← Layer-by-layer architecture reference
```

---

## How to run

**Recommended: Google Colab**

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload `notebooks/gcn_tox21_bbbp.ipynb`
3. Run all cells — the first cell installs DeepChem automatically

> DeepChem installation takes approximately 2 minutes. Warning messages about optional dependencies are safe to ignore.

**Local setup**

```bash
git clone https://github.com/YOUR_USERNAME/gcn-molecular-property-prediction.git
cd gcn-molecular-property-prediction
pip install --pre deepchem
pip install -r requirements.txt
jupyter notebook notebooks/gcn_tox21_bbbp.ipynb
```

---

## Architecture — custom GCN (Tox21, 12 tasks)

```
Input: atom feature vectors (75 features per atom) + adjacency structure
  └─ GraphConv(128, Tanh) + BatchNorm + GraphPool     Block 1
  └─ GraphConv(128, Tanh) + BatchNorm + GraphPool     Block 2
  └─ Dense(256, Tanh) + BatchNorm
  └─ GraphGather → 512-dim molecule vector
  └─ Dense(24) → Reshape(12, 2) → Softmax
  Output: P(non-toxic), P(toxic) for each of 12 tasks
```

## Architecture — custom GCN (BBBP, 1 task)

```
Input: atom feature vectors (75 features per atom) + adjacency structure
  └─ GraphConv(128, ReLU) + BatchNorm + GraphPool     Block 1
  └─ GraphConv(256, ReLU) + BatchNorm + GraphPool     Block 2
  └─ GraphConv(256, ReLU) + BatchNorm + GraphPool     Block 3 (deeper)
  └─ Dense(512, ReLU) + BatchNorm
  └─ GraphGather → 1024-dim molecule vector
  └─ Dropout(0.3)
  └─ Dense(2) → Softmax
  Output: P(does not cross BBB), P(crosses BBB)
```

---

## Key concepts

- **Graph Neural Networks** — deep learning on non-Euclidean graph-structured data
- **GraphConv** — neighborhood aggregation: each atom combines its own features with those of bonded neighbors
- **GraphPool** — graph max-pooling: retains strongest activations across atom neighborhoods
- **GraphGather** — readout: concatenates mean and max over all atom embeddings into a fixed-size molecule vector
- **ROC-AUC** — area under ROC curve; the correct metric for imbalanced molecular classification
- **Multi-task learning** — simultaneously predicting 12 toxicity endpoints sharing atomic representations
- **ConvMol format** — DeepChem's molecular graph representation (atom features + degree-grouped adjacency lists)
- **Data generator pattern** — batch-by-batch conversion of ConvMol to numerical arrays for training

For full technical detail, see [METHODOLOGY.md](METHODOLOGY.md).

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| deepchem | 2.8.1.dev | Molecular datasets, GCN layers, model wrappers |
| torch | 2.10.0+cpu | PyTorch GCN implementation |
| tensorflow | ≥ 2.12 | TensorFlow GCN implementation |
| numpy | ≥ 1.23 | Array operations |
| matplotlib | ≥ 3.7 | Training plots |
| rdkit | auto via deepchem | Molecular chemistry toolkit |

---

## References

- Duvenaud, D. et al. (2015). *Convolutional Networks on Graphs for Learning Molecular Fingerprints.* NeurIPS.
- Ramsundar, B. et al. (2019). *Deep Learning for the Life Sciences.* O'Reilly Media.
- Wu, Z. et al. (2018). *MoleculeNet: A Benchmark for Molecular Machine Learning.* Chemical Science.
- [DeepChem Documentation](https://deepchem.io/)
- [Tox21 Challenge](https://tox21.gov/)
- [BBBP Dataset — MoleculeNet](https://moleculenet.org/)

---

*NUST — SINES | Deep Learning in LIfe Sciences | Lab 05 | 2026*
