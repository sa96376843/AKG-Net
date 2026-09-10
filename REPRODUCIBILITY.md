# Reproducibility notes

## Changes for this release

1. Replaced the original server's absolute paths with repository-relative paths and optional `AKG_DATA_DIR`, `AKG_RESULTS_DIR`, and `AKG_REPORT_DIR` overrides.
2. Added a dataset-path command-line option and support for output filenames without a parent directory.
3. Added pinned Python dependencies, checksummed release-asset retrieval, configuration-driven experiment queues, and artifact verification.
4. Replaced the legacy six-epoch shell queue with wrappers around the saved ten-epoch experiment configurations. A run is skipped only if its JSON, checkpoint, and predictions all exist.
5. Included the full original results directory: 19 JSON files, 19 prediction archives, and 18 checkpoints. Transfer head checkpoints were not present in the supplied artifacts; the transfer predictions and metrics are included.

Model computation and the original saved experiment artifacts have not been changed. `models.py` is byte-identical to the supplied Python source after text newline normalization. `source_provenance.json` records original source hashes.

## Scope of verification

`verify_artifacts.py` checks all dataset and result hashes, confirms every ChestMNIST prediction uses the official test-label order, recomputes each reported metric, and compares checkpoint predictions on the first 16 test images with the stored predictions. It also verifies the two transfer probes' metrics from their saved predictions. It does not re-execute all training runs or verify the from-scratch transfer result by inference, because that checkpoint and its predictions were not supplied.

Library versions are pinned for the release validation environment. The original package specified Python 3.12 but did not provide exact library versions. Floating-point differences across platforms are possible; verification uses explicit numerical tolerances. Metric verification compares scores to the stored threshold in float64: NumPy scalar-promotion differences can otherwise flip a prediction exactly at a float32 boundary (observed for the seed-123 Cooc-GCN run).

## Original implementation details

- The main experiments select 12,000 training images, not the entire training split.
- Validation checkpoint selection stops after 2,048 images due to the 256-image batch size and a nominal `max_samples=2000` limit. Threshold tuning uses the full validation split.
- `make_loader` accepts an `augment` argument, but the supplied implementation applies no augmentation.
- The prior-only ablation clears finding-to-finding entries whose PMI exceeds the threshold. If a curated relation occupies the same entry, that contribution is also cleared. This original behavior is retained and should be accounted for when interpreting the ablation.
- The graph smoothness function acts on the finding-node subgraph. The exported adjacency snapshot is built from the full official training labels, while training rebuilds adjacency from its selected subset; the checkpoint stores its actual normalized adjacency.
- In the original t-SNE plotting section, the freshly created baseline model is not explicitly set to evaluation mode. The plotting source is retained unchanged apart from paths; its feature visualization should be reviewed before reuse in a revised paper.

These notes describe the supplied implementation. They do not change the manuscript or claim a new experimental evaluation.
