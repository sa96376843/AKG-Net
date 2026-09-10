# AKG-Net

Code and experiment artifacts for **AKG-Net: Anatomy-aware knowledge graph-enhanced deep network for multi-label thoracic disease diagnosis on chest radiographs**.

AKG-Net combines a compact image encoder with a graph containing 14 finding nodes, 8 anatomical nodes, and 4 clinical-category nodes. Label embeddings support classification and knowledge-guided spatial attention.

## Data and saved experiments

The [v1.0.0 release](https://github.com/sa96376843/AKG-Net/releases/tag/v1.0.0) contains:

| Asset | Contents |
|---|---|
| `chestmnist.npz` | Unmodified official 28 × 28 ChestMNIST dataset, 82,802,576 bytes |
| `pneumoniamnist.npz` | Unmodified official 28 × 28 PneumoniaMNIST dataset, 4,170,669 bytes |
| `results-v1.0.0.zip` | 19 metric JSON files, 19 prediction NPZ files, and 18 ChestMNIST checkpoints |

The files are hosted as release assets to keep the source checkout small. SHA-256 values are in `assets_manifest.json`; individual result-file hashes are in `results_manifest.json`. The downloaded datasets retain their upstream CC BY 4.0 license. Attribution and original distribution links are in [DATA.md](DATA.md).

## Quick start

Use Python 3.12 and a virtual environment. The reference training implementation runs on CPU.

```bash
git clone https://github.com/sa96376843/AKG-Net.git
cd AKG-Net
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_assets.py
python verify_artifacts.py
```

`download_assets.py` verifies the three release assets and extracts the original results into `results/`. It refuses to overwrite different experiment outputs. To retrieve only the datasets from the official upstream distribution, run `python download_assets.py --data-only --source zenodo`.

## Train and reproduce

The saved main experiments use **12,000 training images sampled from the 78,468-image official training split**, 10 epochs, batch size 256, learning rate 0.001, and seed 42. Evaluation uses all 22,433 official test images. The 112,120-image figure is the size of the complete ChestMNIST dataset, including training, validation, and test splits; it is not the number of training examples used in these runs.

`experiment_configs.json` records the settings of all 18 ChestMNIST experiments, including the 5,000- and 10,000-image experiments, ablations, and seeds 123 and 456.

```bash
# Inspect all saved configurations without training:
python run_experiments.py --dry-run
# Train missing runs (already downloaded complete runs are skipped):
python run_experiments.py
# Explicitly rerun and replace all existing ChestMNIST results:
python run_experiments.py --force
# Run the transfer probes after the main checkpoints are available:
python transfer_pneumonia.py
```

For a single fresh run:

```bash
python train_chestmnist.py --variant akg --adj full --subset 12000 --epochs 10 --batch 256 --seed 42 --out results/my_akg
```

Transfer training replaces `results/transfer_pneumonia.json` and `results/transfer_preds.npz`. To keep new runs separate, set `AKG_RESULTS_DIR` before running the training/transfer scripts. `AKG_DATA_DIR` overrides the dataset directory; `AKG_REPORT_DIR` overrides the generated-report directory. The defaults are resolved from the code location, independently of the current working directory.

Checkpoint selection uses the first 2,048 validation samples (eight batches of 256). The decision threshold is subsequently selected on the entire validation split by micro-F1. ChestMNIST ACC means exact-match accuracy across all 14 labels. It is not the label-wise accuracy used by some benchmark tables. These original evaluation choices are retained in this release.

## Inspect the reported results

`reported_results.json` contains all original metric records for inspection without downloading model weights.

| Experiment (seed 42) | CNN baseline | AKG-Net |
|---|---:|---:|
| Main, 12k training images: macro-AUC | 0.7148 | 0.7161 |
| 5k training images: exact-match accuracy | 0.2487 | 0.2966 |
| PneumoniaMNIST frozen-backbone probe: accuracy | 0.8237 | 0.8590 |
| PneumoniaMNIST frozen-backbone probe: AUC | 0.9544 | 0.9588 |

The saved main Cooc-GCN macro-AUC is 0.7204. These are the supplied experiment results. Upload validation checks their integrity and consistency; it does not represent a new execution of the full experiment suite.

```bash
# Recompute metrics and compare checkpoint inference with saved predictions:
python verify_artifacts.py
# Regenerate the original empirical figures, tables and numeric macros:
python gen_results.py
```

`gen_results.py` writes to `generated/` and includes the original bootstrap analyses, which can take substantial CPU time. It uses 1,000 resamples for the main AUC comparisons and 2,000 for the low-data/transfer accuracy comparisons. The original `fig_static.py` and `fig_framework.py` are retained as plotting-source provenance. No manuscript PDF or submission documents are included in this source release.

## Files and provenance

- `models.py`: original network and ablation implementations.
- `kg_data.py`: curated relations and training-label PMI graph construction.
- `train_chestmnist.py`, `transfer_pneumonia.py`: original experiments with portable filesystem locations.
- `run_experiments.py`: portable queue driven by the saved experiment settings.
- `amkg_adjacency.npy`: original exported adjacency snapshot; training rebuilds the graph from the selected training labels.
- `source_provenance.json`: hashes of the original Python source files before portability changes.
- `REPRODUCIBILITY.md`: packaging changes, validation scope, and known implementation details.

The original network equations, optimization, saved predictions, checkpoints, and metric records are preserved. This repository does not assign a new license to the authors' code; dataset licensing is documented separately. MedMNIST is a research benchmark and is not intended for clinical use.
