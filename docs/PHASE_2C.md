# Phase 2C | Image-group experiment | 14 December 2026

**Decision.** Keep the app as a legacy research demonstration. The best new benchmark is texture logistic regression. Its apparent success depends on two groups. Do not deploy it or train ResNet18 on this evidence.

## Recovery

The [Phase 2B report](PHASE_2B.md) covers sources, attribution and licensing. No originals were removed. We screened all 4,668 rows, including all 4,397 holds. We restored 302 pair-review and 23 group-review images. Of the 271 earlier candidates, 219 remained and 52 moved to review. Net gain 273. The 544 selected rows contain 455 not-visible and 89 visible labels. The original train and test archives contributed 365 and 179 rows respectively. They are origin indicators only.

- Keep all conflicting copies, invalid labels, redundant exact copies and known external overlaps out. Extend similarity links across held bridge rows. Use every Phase 2B pHash edge up to ten bits plus normalized correlation of at least 0.80 over the central 48 × 48 pixels of a 64 × 64 grayscale resize. Centering reduces the effect of shared scanner margins. These links are precautionary.
- Reviewed thumbnails across oversized components, then one representative of each of 373 provisional eligible components and examples from the ten largest positive groups. Some similarly framed scans differ internally. Some separate clusters show consistent structures through changes of view. For example rows 1531 and 1627 motivated an additional link across a series with two large dark regions. The script records the review links and verifies a fingerprint of the initial groups. The fixed links apply only to this archive ordering.
- Keep possible sequences in one component. Hold entire components above 50 rows to limit domination by long sequences and chains. Counts are 2,537 prior or external holds and 1,587 additional oversized-component holds. Similarity does not confirm duplication. Neither filenames nor imagery establish reliable video or patient IDs. Remaining dependence, mixed visibility within eight components, uncertain annotation and selection bias limit interpretation.
- A preliminary five-fold pass on 753 rows preceded the representative review. Files directly under experiments/results/phase2c are superseded. The additional sequence links changed the groups. Only the [reviewed metrics](../experiments/results/phase2c/reviewed/metrics.csv) describe the final experiment. This adaptive audit is exploratory, with no untouched independent test set.

## Evaluation

Use three deterministic folds on 228 components. Assign largest positive groups first, balance the number of positive-bearing groups and then negative counts. Each group is held out once. Only nine groups have any visible cases. No augmentation, test threshold selection or clinical inputs. Train scalers and logistic regressions separately per training partition. Fixed threshold 0.5, C=1, maximum 2,000 iterations. Majority predicts the training majority. Border uses fractions below 15 and above 240 in the outer 10% strips. Metadata uses dimensions, brightness and contrast. Texture uses sector-texture-1. Positive means labeled visible.

| Fold | Groups | Visible | Other | Texture detections among visible |
|---|---:|---:|---:|---:|
| 0 | 78 | 44 | 152 | 39 |
| 1 | 73 | 32 | 152 | 27 |
| 2 | 77 | 13 | 151 | 0 |

| Model | TN / FP / FN / TP | Accuracy | Precision | Recall | Specificity | F1 | AUROC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 455 / 0 / 89 / 0 | .836 | .000 | .000 | 1.000 | .000 | .500 | .164 |
| Metadata | 418 / 37 / 89 / 0 | .768 | .000 | .000 | .919 | .000 | .692 | .162 |
| Border | 431 / 24 / 89 / 0 | .792 | .000 | .000 | .947 | .000 | .593 | .181 |
| Texture | 438 / 17 / 23 / 66 | .926 | .795 | .742 | .963 | .767 | .914 | .070 |

Precision is reported as zero when no positives were predicted. The texture AUROC interval was .666–.971 using 500 group bootstrap resamples of fixed held-out predictions, seed 42. This excludes training variability. Metadata ranks above chance on this sample and its scores correlate 0.20 with texture scores. Acquisition bias remains possible. In the [highest probability bin](../experiments/results/phase2c/reviewed/calibration.csv) the mean estimate was 93.1% and the observed frequency was 65.5% (29 rows). Avoid interpreting scores as medical probabilities.

Components 4 and 139 account for 69 of 89 visible cases and 65 of 66 true positives. [Removing those groups from the pooled predictions](../experiments/results/phase2c/reviewed/outside_two_largest_positive_groups.csv) leaves recall 1/20 and AUROC .726. This post-hoc sensitivity analysis does not refit the models. The historical Fusion V2 AUROC used another dataset and target and cannot be compared directly.

## Legacy replay and reproduction

The optional `ovanet.pipeline.analyze_fusion_v2_legacy(encoded_bytes)` uses OpenCV BGR decode and detector FUSION_V2_8EAA328. Its area minimum is 12, percentile 88, no contrast filter. The app keeps TUNED_E9D9555 with minimum 40, percentile 75 and contrast 0.08. The replay matched all 13 ordered values, scores and bands for 15/15 reference scans within 0.00001. This establishes limited numerical compatibility only. Neither the full original dataset nor anatomical accuracy was verified. The app's unchanged default still differs on three bands.

After Phase 2B setup run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/check_feature_parity.py
.\.venv\Scripts\python.exe -m scripts.recover_phase2c
.\.venv\Scripts\python.exe -m scripts.baselines_phase2c
.\.venv\Scripts\python.exe -m pytest -q
```

Private folds, review rows and links are in data/raw/phase2c. The reviewed subdirectory holds 12 fold estimators, their feature and preprocessing configuration and held-out predictions. Keep these ignored and separate from weights/. The parity script requires local Git history. The legacy inference function works without Git.

## Optional future Colab workflow

No action now. The notebook was syntax checked only. A random-weight fixture verified CPU loading and Grad-CAM. No pretrained training or cloud execution occurred.

After approval for training and cloud use, open notebooks/phase2c_resnet18.ipynb in Colab, select a GPU runtime and run the cells in order. Upload scripts/resnet_phase2c.py and the matching approved folds.csv at the prompt. The notebook fetches the two public Zenodo archives and verifies checksums. It freezes ImageNet ResNet18 including batch statistics, fits a weighted linear head per fold using training counts only for ten fixed epochs and reports held-out metrics. Grad-CAM is a model inspection aid. Keep outputs private.

Extract experiment.zip under data/raw/phase2c/resnet/. Use only trusted checkpoints. For a local CPU check run the following from the root.

```powershell
.\.venv\Scripts\python.exe -c "from scripts.resnet_phase2c import load_cpu,gradcam; from pathlib import Path; m=load_cpu('data/raw/phase2c/resnet/fold-0.pt'); print(gradcam(m,Path('data/gold_test_annotations/images/img_0_1195.jpg').read_bytes())[0])"
```

No checkpoint is connected to Streamlit. Phase 3 should prioritize quality warnings, unsupported-input handling, and clear separation of image evidence, candidate follicles and the independent checklist.
