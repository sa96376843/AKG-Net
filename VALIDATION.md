# Release validation — 2026-09-10

Environment: Windows, Python 3.12.14, PyTorch 2.5.1+cpu, NumPy 2.1.3, SciPy 1.14.1, scikit-learn 1.5.2, Matplotlib 3.9.2, NetworkX 3.4.2.

Completed checks:

- Parsed every Python source and JSON manifest; `pip check` found no broken requirements.
- Confirmed both data files match their official Zenodo MD5 and release SHA-256 checksums.
- Exercised the release download helper with local copies of the three assets, verified and extracted all 56 result files, and confirmed existing identical datasets were reused.
- Recomputed all stored ChestMNIST test metrics for 18 runs and both transfer-probe metrics from the supplied predictions.
- Confirmed all prediction label arrays match the official test split order.
- Loaded every ChestMNIST checkpoint with `weights_only=True` and matched inference on the first 16 official test images to the saved probabilities.
- Checked that the experiment runner emits exactly 18 saved configurations.
- Completed an AKG-Net training smoke run using 256 real training images, one epoch, and batch size 128, including validation threshold selection, evaluation on all official test images, and writing JSON, checkpoint, and prediction files.

The smoke-run outputs are separate local validation artifacts and are not paper results. The complete training suite, transfer training, and empirical plotting suite were not rerun for this upload. The from-scratch transfer result could not be verified from predictions or a checkpoint because those artifacts were not supplied.
