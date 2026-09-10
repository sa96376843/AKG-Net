# Dataset provenance and attribution

The v1.0.0 release mirrors the original, unmodified 28 × 28 NPZ files from the [official MedMNIST Zenodo record](https://zenodo.org/records/10519652). This repository is an experiment-specific mirror; Zenodo remains the official distribution.

| Dataset | Train | Validation | Test | Labels | Upstream MD5 |
|---|---:|---:|---:|---|---|
| ChestMNIST | 78,468 | 11,219 | 22,433 | 14 binary finding labels | `02c8a6516a18b556561a56cbdd36c4a8` |
| PneumoniaMNIST | 4,708 | 524 | 624 | Normal/pneumonia | `28209eda62fecd6e6a2d98b1501bb15f` |

Both local files were checked against these official MD5 values before release. SHA-256 values and byte sizes are in `assets_manifest.json`. The archives contain image arrays and their labels in the six standard `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`, and `test_labels` arrays.

## License

The [MedMNIST project](https://medmnist.com/) distributes these two datasets under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The dataset creators retain their rights. The files in this release are unchanged. Give appropriate credit, link to the license, and indicate any later modifications when redistributing them. This statement applies to the datasets and does not relicense this repository's training code or author-generated artifacts.

## Sources to cite

- Jiancheng Yang et al. *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data 10, 41 (2023). [DOI](https://doi.org/10.1038/s41597-022-01721-8).
- Jiancheng Yang, Rui Shi, and Bingbing Ni. *MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis*. ISBI (2021). [DOI](https://doi.org/10.1109/ISBI48211.2021.9434062).
- MedMNIST dataset creators: Jiancheng Yang, Rui Shi, Donglai Wei, Zequan Liu, Lin Zhao, Bilian Ke, Hanspeter Pfister, and Bingbing Ni. [Dataset DOI](https://doi.org/10.5281/zenodo.10519652).
- ChestMNIST derives from NIH ChestX-ray14: Xiaosong Wang et al., *ChestX-Ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR (2017). [Original distribution](https://nihcc.app.box.com/v/ChestXray-NIHCC).
- PneumoniaMNIST derives from the pediatric chest-radiograph data associated with Daniel S. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell (2018). [Source dataset, Mendeley Data V2](https://doi.org/10.17632/rscbjbr9sj.2).

The data are intended for research and education, not clinical use.
