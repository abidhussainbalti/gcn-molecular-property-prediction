# GCN Architecture Reference

## In-lab model — Tox21, 12 tasks (TensorFlow and PyTorch)

Input per atom: 75 features
Batch size: 100 molecules

| Component | Input shape | Output shape | Notes |
|---|---|---|---|
| GraphConv(128, Tanh) | (N_atoms, 75) | (N_atoms, 128) | Neighbor aggregation by degree |
| BatchNorm | (N_atoms, 128) | (N_atoms, 128) | Normalize across batch |
| GraphPool | (N_atoms, 128) | (N_atoms, 128) | Max over neighborhood |
| GraphConv(128, Tanh) | (N_atoms, 128) | (N_atoms, 128) | Block 2 |
| BatchNorm | (N_atoms, 128) | (N_atoms, 128) | |
| GraphPool | (N_atoms, 128) | (N_atoms, 128) | |
| Dense(256, Tanh) | (N_atoms, 128) | (N_atoms, 256) | Per-atom |
| BatchNorm | (N_atoms, 256) | (N_atoms, 256) | |
| GraphGather | (N_atoms, 256) | (batch, 512) | mean + max concat per molecule |
| Dense(24) | (batch, 512) | (batch, 24) | 12 tasks × 2 classes |
| Reshape | (batch, 24) | (batch, 12, 2) | |
| Softmax | (batch, 12, 2) | (batch, 12, 2) | Per-task probabilities |

## Post-lab model — BBBP, 1 task (PyTorch)

Input per atom: 75 features
Batch size: 64 molecules

| Component | Input shape | Output shape | Notes |
|---|---|---|---|
| GraphConv(128, ReLU) | (N_atoms, 75) | (N_atoms, 128) | Block 1 |
| BatchNorm1d | (N_atoms, 128) | (N_atoms, 128) | |
| GraphPool | (N_atoms, 128) | (N_atoms, 128) | |
| GraphConv(256, ReLU) | (N_atoms, 128) | (N_atoms, 256) | Block 2 — wider |
| BatchNorm1d | (N_atoms, 256) | (N_atoms, 256) | |
| GraphPool | (N_atoms, 256) | (N_atoms, 256) | |
| GraphConv(256, ReLU) | (N_atoms, 256) | (N_atoms, 256) | Block 3 — deeper |
| BatchNorm1d | (N_atoms, 256) | (N_atoms, 256) | |
| GraphPool | (N_atoms, 256) | (N_atoms, 256) | |
| Linear(512, ReLU) | (N_atoms, 256) | (N_atoms, 512) | Per-atom |
| BatchNorm1d | (N_atoms, 512) | (N_atoms, 512) | |
| GraphGather | (N_atoms, 512) | (batch, 1024) | mean + max concat |
| Dropout(0.3) | (batch, 1024) | (batch, 1024) | Regularization |
| Linear(2) | (batch, 1024) | (batch, 2) | Single task |
| Softmax | (batch, 2) | (batch, 2) | P(no BBB), P(BBB) |

## ConvMol batch data structure

When batching B molecules:

```
Total atoms: N = sum(n_atoms_per_molecule)

atom_features:  (N, 75)       — all atoms from all molecules concatenated
deg_slice:      (11, 2)       — start/end indices for each degree group
membership:     (N,)          — membership[i] = molecule index of atom i
adj_lists:      list of arrays — deg_adjacency_lists[d] for degree d=1..10
```

GraphGather uses membership to aggregate per molecule:
  molecule_embedding = concat(mean(atoms_of_molecule), max(atoms_of_molecule))
