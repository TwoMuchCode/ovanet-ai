# Phase 5.3 · Performance and model reliability

Keep Fusion V2 active for demonstration. Neither new research classifier passed the generalization checks. The existing reference tests compare Fusion V2 against the original scoring implementation. No model weights, feature definitions, website thresholds or clinical checklist rules changed.

## Website

The local server now loads trusted model artifacts during startup. An isolated load took 1.34 seconds. This shifts work earlier, so the server can take longer to become ready. If preload fails, history and research remain accessible. Fingerprinted JS, CSS and fonts are cacheable for a year. Public brand files and the synthetic texture are cacheable for one hour. The HTML and private API responses still request no storage.

Edge on this laptop reached review for the first synthetic input in 0.94 seconds, previously 2.50 seconds. The second input took 0.28 seconds in both runs. These are single observations across separate runs with different machine load. No sustained latency guarantee. Both browser workflows and 131 Python tests passed.

## Appearance experiment

Reused the frozen [PCOSGen training](https://zenodo.org/records/14592001) and [test](https://zenodo.org/records/14591782) material in the [Phase 4.6 split](PHASE_4_6.md). The target is agreement with Visible versus Not-visible source labels. The new head averages original and horizontally flipped EfficientNet-B0 features, fits a group and class weighted scaler and logistic regression with C=1, then calibrates and chooses the decision threshold using only inner out-of-fold margins. Full outer training sets are refit after calibration. No backbone updates. All decisions below are forced binary decisions.

| Split and head | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | F1 | AUROC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Development, previous | 53.9% | 71.4% | 95.8% | 46.9% | 23.1% | 37.2% | .856 | .124 |
| Development, new | 50.9% | 68.8% | 93.8% | 43.8% | 21.7% | 35.3% | .816 | .111 |
| Stress, previous | 55.0% | 59.7% | 83.3% | 36.1% | 46.5% | 59.7% | .752 | .323 |
| Stress, new | 70.0% | 75.0% | 100% | 50.0% | 57.1% | 72.7% | .910 | .280 |

Development used 336 images across 169 groups and nine positive-bearing groups. Balanced accuracy with equal group weight fell from 72.4% to 66.0%. New development errors included 162 false positives and three misses. Stress used 60 images in only three groups, two positive-bearing. The new head missed none of the 24 positives but gave 18 false positives among 36 negatives. The stress data had already been examined. No independent ovarian morphology cohort with adequate permissions and labels was verified during this pass. These experiments cannot establish general accuracy for the website's different target.

## Offline anatomy screening

Two CC BY 4.0 archives were obtained locally. Keep them private. Never use them as patient diagnoses or ovarian morphology examples.

* Zbigniew Omiotek, [Biomedical Images Dataset v1](https://zenodo.org/records/17859444), MD5 e8319c04d18c8a4096b604cc8acea18b. All 800 thyroid BMPs were 100 by 75 pixels, below the upload minimum. Excluded without resizing.
* Noelia Vallez and colleagues, [BUS-UCLM v3](https://data.mendeley.com/datasets/7fvgj4jsp7/3), [dataset paper](https://www.nature.com/articles/s41597-025-04562-3). Publisher reports 683 breast images from 38 patients. Local ZIP SHA256 7cb15270f1a2c920b4cd89122acc5dd399eae0fe545893a44596676225ac313e. Selected from 521 frames without Doppler, marks or combined views, using the first accepted frame per filename prefix, with a perceptual hash distance exclusion of 10 or fewer bits. Prefixes are only a grouping proxy.

The offline probe used 37 breast and 169 ovarian representatives, one per selected group. Three stratified folds, seed 5301, yielded 204/206 correct with frozen EfficientNet features. A dimensions-only baseline got 206/206. With only one source per class, anatomy and acquisition source are confounded. A refit tested on the ten unsupported controls that passed the existing screen accepted nine, including both unrelated ultrasound examples, six photos and the retinal image. Reject this candidate for deployment. The two challenges were already known. Next obtain multiple scanners and sources per class with patient grouping and evaluate on a completely unseen source.

## Reproduction

Use the existing Phase 4.6 environment, verified private cohort, cached embeddings, ImageNet weights, controls and stored predictions. Place the original Mendeley v3 ZIP in .local/phase53/bus3.zip. The excluded Zenodo archive is .local/phase53/biomedical.zip. Outputs are private and versioned. Use a fresh workspace for a repeat as existing outputs are protected.

```powershell
.\.venv\Scripts\python -m scripts.phase53_model
.\.venv\Scripts\python -m scripts.phase53_gate
.\.venv\Scripts\python -m pytest -q --tb=line
.\.venv\Scripts\python scripts/check_web.py
```

The aggregate [metrics CSV](../experiments/results/phase53/metrics.csv) includes equal-group rows with weighted counts. Local predictions and checkpoints are under .local/phase53/appearance-v1 and .local/phase53/gate-v1. The latter is a research probe only. The two downloaded archives and all derived weights remain outside Git.
