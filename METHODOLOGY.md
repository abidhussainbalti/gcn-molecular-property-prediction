# Methodology — Graph Convolutional Networks for Molecular Property Prediction

This document explains every component of this project in full technical detail, from the representation of molecules as graphs to the mechanics of graph convolution, pooling, and readout.

---

## 1. Problem statement

Predicting molecular properties from chemical structure is a fundamental challenge in drug discovery, toxicology, and materials science. Traditional approaches represent molecules as fixed-length fingerprint vectors (ECFP, MACCS keys), discarding structural detail. Deep learning on graphs directly processes the molecular graph without lossy encoding.

This project addresses two problems:

**Tox21** — Predicting whether a compound is toxic across 12 biological assay endpoints simultaneously. This is a 12-task multi-label binary classification problem on 7,823 molecules.

**BBBP** — Predicting whether a drug can penetrate the blood-brain barrier. This is a single binary classification problem on 2,039 molecules, relevant to drugs targeting the central nervous system.

---

## 2. Molecular graph representation

### SMILES strings

Chemical structures are commonly encoded as **SMILES** (Simplified Molecular-Input Line-Entry System) strings — a compact text notation for molecular topology. For example, ethanol is `CCO` and aspirin is `CC(=O)Oc1ccccc1C(=O)O`.

DeepChem's `GraphConv` featurizer converts SMILES strings into `ConvMol` objects — explicit graph representations suitable for graph neural network processing.

### ConvMol object structure

Each `ConvMol` contains:

**Atom feature matrix** — shape `(n_atoms, 75)`. Each row describes one atom using 75 binary and integer features, including:
- One-hot encoding of atomic number (44 common elements)
- Chirality (R/S configuration, 4 values)
- Degree (number of bonds, values 0–10)
- Formal charge
- Number of bonded hydrogens
- Number of radical electrons
- Hybridization (sp, sp2, sp3, etc.)
- Aromaticity flag
- Whether in a ring

**Degree slice** — an array grouping atoms by their degree (number of bonds). Atoms of the same degree are processed together in the GraphConv layer for efficiency.

**Membership array** — shape `(n_atoms,)`. Maps each atom to its molecule index in the batch. Essential for the GraphGather readout to correctly pool per molecule when multiple molecules are combined.

**Degree adjacency lists** — for each possible degree value (0–10), a list of which neighboring atoms are bonded to each atom of that degree.

### Batch agglomeration

When training with batches of 100 molecules, all molecules in the batch are combined into a single large graph using `ConvMol.agglomerate_mols(batch)`. This produces one large atom feature matrix `(N_total, 75)` where `N_total` is the sum of all atom counts, plus a membership array mapping each atom back to its original molecule. This enables efficient GPU-parallel processing of all molecules in the batch simultaneously.

---

## 3. Graph convolution

### Motivation

Standard CNN convolution works because images have a regular grid structure — every pixel has exactly 8 neighbors in the same spatial arrangement. Molecules have an irregular graph structure — each atom has 1–4 neighbors (bonds), and the neighbor count varies per atom and per molecule.

Graph convolution generalizes the convolution operation to irregular graphs by replacing the fixed spatial filter with a learned aggregation function over variable-size neighborhoods.

### GraphConv operation

For each atom `v` in the molecule, the GraphConv layer:

1. Groups the neighbors of `v` by their degree (number of bonds). Atoms are grouped this way because atoms with different degrees contribute differently to the molecular context.
2. For each degree group, applies a separate learned linear transformation `W_d` to the concatenation of `v`'s features and the sum of its neighbors' features within that group.
3. Sums all degree-group contributions and applies an activation function (Tanh or ReLU).

The output is a new feature vector for atom `v` of size `out_channels` (128 in this project). This new vector incorporates information from `v`'s bonded neighborhood.

**Key insight:** After one GraphConv layer, each atom has "seen" its immediate neighbors. After two layers, each atom has seen atoms up to 2 bonds away. After three layers, up to 3 bonds away. This is analogous to a CNN with receptive field growing with depth.

### Batch normalization

After each GraphConv layer, `BatchNorm1d` normalizes the per-atom feature vectors across the batch dimension. This stabilizes the distribution of activations, prevents gradient explosion/vanishing in deep networks, and allows higher learning rates.

### GraphPool operation

GraphPool replaces each atom's embedding with the element-wise maximum over itself and all its bonded neighbors. This is graph-structured max-pooling:

```
h_v_new = max(h_v, max over all u in neighbors(v): h_u)
```

This is analogous to MaxPooling2D in image CNNs — it retains the strongest activation in each local neighborhood and creates slight translation invariance in graph space (the same substructure activating at different positions in the molecule produces similar pooled outputs).

---

## 4. Readout operation (GraphGather)

After the convolutional blocks, we have a feature vector for every atom in the molecule. But the final prediction (toxic/non-toxic) must be a single vector per molecule, not per atom. The **GraphGather** layer performs this aggregation:

1. For each molecule in the batch (identified by the membership array), it computes the element-wise **mean** and **mean + max** of all atom embeddings.
2. These are concatenated into a single vector of size `2 × hidden_size` (2 × 256 = 512 for the in-lab model, 2 × 512 = 1024 for the BBBP model).
3. A Tanh activation is applied.

This produces one fixed-size vector per molecule regardless of molecule size — which is then fed to standard Dense layers for classification.

The use of both mean and max pooling (concatenated) captures complementary information: the mean reflects the average atomic environment, while the max captures the most strongly activated feature across all atoms (which may correspond to a key functional group determining toxicity).

---

## 5. Model architectures

### Baseline: DeepChem GraphConvModel

DeepChem's built-in `GraphConvModel` wraps a complete GCN architecture. For Tox21 with 12 tasks, it uses `number_input_features=[75, 64]` — 75 input atom features and 64 features after the first graph conv layer. It runs on CPU for reproducibility.

### Custom GCN — TensorFlow (Tox21, 12 tasks)

Implemented as a `tf.keras.Model` subclass using DeepChem's TensorFlow graph layers.

| Component | Details |
|---|---|
| Block 1 | GraphConv(128, Tanh) → BatchNorm → GraphPool |
| Block 2 | GraphConv(128, Tanh) → BatchNorm → GraphPool |
| Dense | Dense(256, Tanh) → BatchNorm |
| Readout | GraphGather(batch_size=100) → 512-dim |
| Output | Dense(24) → Reshape(12, 2) → Softmax |
| Loss | Categorical Cross-Entropy |
| Training | fit_generator() with custom data generator |

The model is wrapped in `dc.models.KerasModel` for DeepChem's evaluation infrastructure. The `TF_USE_LEGACY_KERAS=True` environment variable is required for compatibility between DeepChem's graph layers and the Keras version in Colab.

### Custom GCN — PyTorch (Tox21, 12 tasks)

Identical architecture to TensorFlow, implemented as a `nn.Module` subclass using DeepChem's PyTorch graph layers (`deepchem.models.torch_models.layers`).

Key difference: PyTorch's `GraphConv` requires the number of input features to be specified at construction time (`number_input_features=75`), unlike TensorFlow which infers it from the first batch. After two GraphConv + GraphGather operations, the output is 512-dimensional (GraphGather concatenates mean and max of 256-dim vectors).

The model is wrapped in `dc.models.TorchModel`. Training uses `fit_generator()` with the same data generator as the TensorFlow model.

### Custom 3-block GCN — PyTorch (BBBP, 1 task)

An original architecture designed for the smaller BBBP dataset, with several improvements over the in-lab model:

| Component | Details | vs In-Lab Model |
|---|---|---|
| Block 1 | GraphConv(128, ReLU) → BatchNorm → GraphPool | Same depth |
| Block 2 | GraphConv(256, ReLU) → BatchNorm → GraphPool | Wider (128→256) |
| Block 3 | GraphConv(256, ReLU) → BatchNorm → GraphPool | Additional block |
| Dense | Dense(512, ReLU) → BatchNorm | Wider (256→512) |
| Readout | GraphGather(batch_size=64) → 1024-dim | Wider |
| Dropout | Dropout(0.3) | Added for small dataset |
| Output | Dense(2) → Softmax | Single task |
| Activation | ReLU throughout (vs Tanh) | Better gradient flow |

**ReLU vs Tanh:** ReLU (`max(0, x)`) is used instead of Tanh for the convolutional blocks. ReLU avoids the vanishing gradient problem that can affect deep networks with Tanh activation (Tanh saturates at ±1, producing near-zero gradients for large inputs). For the readout layer, Tanh is retained because GraphGather's concatenated output benefits from values being bounded.

**Dropout(0.3) after readout:** BBBP has only 1,631 training molecules vs 6,258 for Tox21. On smaller datasets, overfitting is more severe. Dropout at 0.3 (disabling 30% of readout neurons per training step) regularizes the classification head.

**Batch size 64 vs 100:** The smaller batch size is appropriate for the smaller BBBP dataset (fewer molecules per batch means more gradient update steps per epoch, which compensates for fewer total training examples).

---

## 6. Data generator

### Why a generator is needed

DeepChem's high-level `GraphConvModel.fit()` handles data conversion internally. For custom models, we must convert `ConvMol` Python objects to numerical arrays manually. A Python generator function does this on-the-fly for each batch:

```python
def data_generator(dataset, epochs=1):
    for X_b, y_b, w_b, ids_b in dataset.iterbatches(batch_size, epochs, ...):
        multiConvMol = ConvMol.agglomerate_mols(X_b)
        inputs = [
            multiConvMol.get_atom_features(),       # (N_atoms, 75)
            multiConvMol.deg_slice,                  # degree grouping
            np.array(multiConvMol.membership)        # atom → molecule mapping
        ] + multiConvMol.get_deg_adjacency_lists()[1:]  # adjacency per degree
        labels = [to_one_hot(y_b.flatten(), 2).reshape(-1, n_tasks, 2)]
        weights = [w_b]
        yield (inputs, labels, weights)
```

Using `yield` makes this a memory-efficient lazy iterator — only one batch is held in memory at a time.

---

## 7. Evaluation metric: ROC-AUC

### Why not accuracy?

Tox21 and BBBP are both imbalanced classification datasets. In Tox21, approximately 5–15% of compounds are toxic for any given endpoint (the rest are non-toxic). A model that predicts "non-toxic" for every compound would achieve 85–95% accuracy — but this model is useless for toxicology.

### ROC-AUC explained

The **ROC curve** (Receiver Operating Characteristic) plots the True Positive Rate (sensitivity) against the False Positive Rate (1 − specificity) at every possible decision threshold between 0 and 1.

- A perfect classifier produces a curve that goes straight up the left edge (TPR=1 at FPR=0) and then across the top (TPR=1 for all FPR). AUC = 1.0.
- A random classifier produces a diagonal line (TPR = FPR at every threshold). AUC = 0.5.
- Any real classifier falls between these extremes.

**AUC = 0.68–0.73** (our results for Tox21) means the model ranks a randomly chosen toxic compound above a randomly chosen non-toxic compound about 68–73% of the time — a genuine improvement over chance (50%) despite the class imbalance.

For Tox21, the reported score is the average AUC across all 12 tasks, weighted by task difficulty.

---

## 8. Results and analysis

### Tox21 results

All three models achieve similar training ROC-AUC (0.95+), confirming that all implementations learn correctly from the training data. Test ROC-AUC (0.68–0.72) reflects the challenge of generalizing to structurally dissimilar test molecules under scaffold-based splitting.

| Model | Train | Test | Gap |
|-------|-------|------|-----|
| Baseline | 0.9523 | 0.6827 | 0.2696 |
| Custom TF | 0.9739 | 0.7181 | 0.2558 |
| Custom PyTorch | 0.9795 | 0.6910 | 0.2885 |

The custom TensorFlow GCN achieves the best test ROC-AUC (0.7181), slightly outperforming both the baseline and the PyTorch version. The difference between implementations is within normal run-to-run variation due to random initialization and batch ordering.

### BBBP results

| Model | Train | Test | Gap |
|-------|-------|------|-----|
| Baseline | 0.9995 | 0.6822 | 0.3173 |
| Custom 3-block | 0.9995 | 0.7272 | 0.2722 |

Both models overfit to near-perfect training performance (0.9995 ROC-AUC). The custom model's lower test gap (0.2722 vs 0.3173) and higher test score (0.7272 vs 0.6822) confirm that the additional depth, wider channels, and Dropout(0.3) improve generalization on this small dataset.

BBBP training loss decreased steadily from 1.0611 (epoch 1) to 0.1080 (epoch 50), indicating stable convergence without divergence or plateau.

---

## 9. Conclusions

- Graph Convolutional Networks can learn chemically meaningful representations directly from molecular graph structure, without handcrafted features.
- The 75-dimensional atom feature vectors provide sufficient information for the GCN to predict toxicity and BBB penetration.
- All three implementations of the Tox21 model (baseline, TF, PyTorch) achieve comparable performance, confirming architectural correctness across frameworks.
- The custom 3-block wider PyTorch GCN with ReLU activation and Dropout outperforms the 2-block baseline on BBBP, achieving 4.5% higher test ROC-AUC and 14% smaller train/test gap.
- The large train/test gap in both datasets reflects the inherent difficulty of molecular generalization under scaffold-based splitting — test molecules are structurally dissimilar from training molecules, a realistic simulation of drug discovery scenarios.
- Graph convolution's neighborhood aggregation is directly analogous to CNN convolution: both propagate local information through learned filters across a structured space. The key difference is that the graph's adjacency is irregular and molecule-specific, while the image grid is fixed and universal.
