"""Construction of the Anatomy-aware Medical Knowledge Graph (AMKG) for chest radiography.

Node types:
    - 14 thoracic findings (label nodes, NIH ChestX-ray14 label set)
    - 8  anatomical structures
    - 4  clinical categories

Edge types:
    - located_in      : finding -> anatomy      (curated from radiology knowledge)
    - associated_with : finding <-> finding     (curated clinical co-occurrence prior)
    - belongs_to      : finding -> category     (curated taxonomy)
    - co_occurs       : finding <-> finding     (data-driven, PMI on training labels)

The module builds the adjacency matrices used by AKG-Net and exports graph
statistics used in the paper.
"""
import json
from paths import DATA_DIR, ROOT
import numpy as np

FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]

ANATOMY = [
    "Lung", "Pleura", "Heart", "Mediastinum",
    "Diaphragm", "Chest_Wall", "Hilum", "Costophrenic_Angle",
]

CATEGORIES = ["Parenchymal_Opacity", "Pleural_Disorder", "Cardiomediastinal", "Other"]

F2I = {f: i for i, f in enumerate(FINDINGS)}
A2I = {a: i for i, a in enumerate(ANATOMY)}
C2I = {c: i for i, c in enumerate(CATEGORIES)}

# ---------------- curated relations (radiology domain knowledge) ----------------
LOCATED_IN = [
    ("Atelectasis", "Lung"), ("Infiltration", "Lung"), ("Mass", "Lung"),
    ("Nodule", "Lung"), ("Pneumonia", "Lung"), ("Consolidation", "Lung"),
    ("Edema", "Lung"), ("Emphysema", "Lung"), ("Fibrosis", "Lung"),
    ("Effusion", "Pleura"), ("Pneumothorax", "Pleura"),
    ("Pleural_Thickening", "Pleura"), ("Effusion", "Costophrenic_Angle"),
    ("Edema", "Hilum"), ("Cardiomegaly", "Heart"),
    ("Cardiomegaly", "Mediastinum"), ("Hernia", "Diaphragm"),
    ("Mass", "Hilum"), ("Fibrosis", "Chest_Wall"),
]

ASSOCIATED_WITH = [
    ("Pneumonia", "Consolidation"), ("Pneumonia", "Infiltration"),
    ("Edema", "Cardiomegaly"), ("Edema", "Effusion"),
    ("Atelectasis", "Effusion"), ("Pneumothorax", "Pleural_Thickening"),
    ("Fibrosis", "Infiltration"), ("Emphysema", "Pneumothorax"),
    ("Mass", "Nodule"), ("Consolidation", "Atelectasis"),
    ("Cardiomegaly", "Effusion"), ("Fibrosis", "Pleural_Thickening"),
]

BELONGS_TO = [
    ("Atelectasis", "Parenchymal_Opacity"), ("Infiltration", "Parenchymal_Opacity"),
    ("Mass", "Parenchymal_Opacity"), ("Nodule", "Parenchymal_Opacity"),
    ("Pneumonia", "Parenchymal_Opacity"), ("Consolidation", "Parenchymal_Opacity"),
    ("Edema", "Parenchymal_Opacity"), ("Emphysema", "Parenchymal_Opacity"),
    ("Fibrosis", "Parenchymal_Opacity"),
    ("Effusion", "Pleural_Disorder"), ("Pneumothorax", "Pleural_Disorder"),
    ("Pleural_Thickening", "Pleural_Disorder"),
    ("Cardiomegaly", "Cardiomediastinal"), ("Hernia", "Other"),
]

REL_TYPES = ["located_in", "associated_with", "belongs_to", "co_occurs"]


def build_graph(train_labels: np.ndarray, pmi_threshold: float = 0.15):
    """Build AMKG adjacency matrices.

    Args:
        train_labels: (N, 14) multi-hot label matrix from the training split.
        pmi_threshold: threshold on positive-PMI to keep a co_occurs edge.

    Returns:
        dict with adjacency (26x26, symmetric, weighted), label subgraph index
        slices, graph statistics, and the co-occurrence matrix.
    """
    n_f, n_a, n_c = len(FINDINGS), len(ANATOMY), len(CATEGORIES)
    n = n_f + n_a + n_c
    A = np.zeros((n, n), dtype=np.float64)
    edge_list = []  # (src_name, dst_name, rel)

    def fid(f): return F2I[f]
    def aid(a): return n_f + A2I[a]
    def cid(c): return n_f + n_a + C2I[c]

    for f, a in LOCATED_IN:
        A[fid(f), aid(a)] += 1.0; A[aid(a), fid(f)] += 1.0
        edge_list.append((f, a, "located_in"))
    for f1, f2 in ASSOCIATED_WITH:
        A[fid(f1), fid(f2)] += 1.0; A[fid(f2), fid(f1)] += 1.0
        edge_list.append((f1, f2, "associated_with"))
    for f, c in BELONGS_TO:
        A[fid(f), cid(c)] += 1.0; A[cid(c), fid(f)] += 1.0
        edge_list.append((f, c, "belongs_to"))

    # ---- data-driven co-occurrence via pointwise mutual information ----
    Y = train_labels.astype(np.float64)
    p_i = Y.mean(axis=0)                                    # marginal
    p_ij = (Y.T @ Y) / Y.shape[0]                           # joint
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(p_ij / (p_i[:, None] * p_i[None, :]))
    pmi[~np.isfinite(pmi)] = 0.0
    np.fill_diagonal(pmi, 0.0)
    pmi_pos = np.clip(pmi, 0.0, None)

    co_edges = 0
    for i in range(n_f):
        for j in range(i + 1, n_f):
            if pmi_pos[i, j] > pmi_threshold:
                w = pmi_pos[i, j]
                A[i, j] += w; A[j, i] += w
                edge_list.append((FINDINGS[i], FINDINGS[j], "co_occurs"))
                co_edges += 1

    stats = {
        "num_nodes": int(n), "num_findings": n_f, "num_anatomy": n_a,
        "num_categories": n_c, "num_edges": len(edge_list),
        "num_located_in": len(LOCATED_IN),
        "num_associated_with": len(ASSOCIATED_WITH),
        "num_belongs_to": len(BELONGS_TO),
        "num_co_occurs": co_edges,
        "num_relation_types": len(REL_TYPES),
        "pmi_threshold": pmi_threshold,
    }
    return {
        "adjacency": A, "pmi": pmi, "cooc_joint": p_ij,
        "edge_list": edge_list, "stats": stats,
    }


def normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """Symmetric normalization  D^{-1/2} (A + I) D^{-1/2}  (Kipf & Welling)."""
    A_hat = A + np.eye(A.shape[0])
    d = A_hat.sum(axis=1)
    d_inv_sqrt = np.power(d, -0.5, where=d > 0)
    D = np.diag(d_inv_sqrt)
    return D @ A_hat @ D


if __name__ == "__main__":
    d = np.load(DATA_DIR / "chestmnist.npz")
    g = build_graph(d["train_labels"])
    print(json.dumps(g["stats"], indent=2))
    np.save(ROOT / "amkg_adjacency.npy", g["adjacency"])
    print("PMI range:", g["pmi"].min(), g["pmi"].max())
