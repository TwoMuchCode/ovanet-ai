# Phase 2A | Dataset and model decision | 14 December 2026

**Decision.** Keep Fusion V2 as a frozen demonstration. Start the next experiment with five texture and intensity measurements and regularized logistic regression. Only proceed with data that pass the checks below. The target is visible image appearance. Keep the clinical checklist independent.

## Why the old scores cannot guide deployment

The original download was [Anagha Choudhari's Kaggle collection](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images). The [metadata API](https://www.kaggle.com/api/v1/datasets/view/anaghachoudhari/pcos-detection-using-ultrasound-images) still lists the dataset and says license unknown. Original clinics, patient identities, scanner models and diagnostic criteria remain unverified. Hold off on new training or publishing the bundled images until rights are clear.

**Local audit.** The full data/raw folder is absent. Counts below come from data/processed/manifest.csv and splits.csv. Only 15 bundled JPEGs could be checked directly. Their byte hashes match test rows.

- 3,856 entries, 10 unreadable, 3,846 readable and 1,921 distinct MD5 hashes. All 1,920 distinct original test hashes occur in training. Never use those supplied folders for evaluation.
- OvaNet's replacement split has 1,345 training, 289 validation and 287 test images. No shared MD5, perceptual hash or saved group across partitions. The smallest train/test perceptual hash distance is 12 bits, above the old cutoff of 10. Similarity grouping cannot establish patient independence.
- No conflicting labels for identical hashes. One of 417 similarity groups contains 260 positive and 231 negative examples, all in training. Investigate clustering chains and uncertain labels manually. A mixed group alone does not prove an error. The underlying diagnoses cannot be checked.
- All 11 width/height pairs are exclusive to one class and all occur in training and test. Matching test dimensions to their training class gives 287/287 matches without reading anatomy. This is a table consistency check, not a trained model. The 315 × 160 format alone accounts for 94 of 136 negative test rows.

| Median of each column | Width | Height | Brightness | Contrast |
|---|---:|---:|---:|---:|
| Positive folder | 299 | 266 | 69.04 | 57.42 |
| Negative folder | 850 | 578 | 48.74 | 42.73 |

In the outer 10% strips of the 15 grayscale images, pixels below 15/255 averaged 9.6% for eight positives and 50.2% for seven negatives. This small selected sample suggests a border shortcut. It cannot identify the device or represent all scans. Resizing alone may preserve framing, text and compression clues.

## Model review

Fusion V2 learns weighted associations with folder labels from five masked intensity/texture measurements and eight statistics describing detected spots, their sizes and spatial relationships. It scales inputs and calibrates logistic regression using grouped folds. The mask covers the scan sector. The baseline vote is a separate rule.

| Evidence | What it means |
|---|---|
| [Recorded comparison](../experiments/results/ablation_table_real.md) | Test AUROC was 0.9091 for texture alone, 0.9722 with graph statistics, 0.9902 for metadata alone and 1.0000 for the CNN embedding. These are historical experiments. Graphs helped on this split, but acquisition cues could explain the gains. The GCN alone was near chance at 0.4963. |
| Saved model replay | Loaded the existing scaler, ordered v2 columns and saved model. Ranking the 287 stored test rows gave AUROC 0.9611. This is a different model from the uncalibrated comparison above. It does not measure the live image pipeline. |
| Live feature comparison | Joined all 1,921 feature rows on path, label, group and split. For the 15 matching JPEGs, all five radiomics values agreed within 0.00001. All eight graph values differed on every scan. Average counts were 16.93 saved versus 2.93 live. Both OpenCV and the app's grayscale loading showed count mismatch on all 15. Rescoring saved versus live features changed 3 of 15 bands. |
| Likely contributor | features_v2.csv dates to Git revision 8eaa328. Detector tuning in e9d9555 later changed area and percentile cutoffs and added a contrast filter. Reconcile the versions before relying on graph features. Preserve the current peripheral index until this is resolved. |
| [Detector evaluation](../experiments/results/gate_g2_evaluation.md) and [tuning log](DECISIONS.md) | The same 15 test images were used for tuning. Reported tuned F1 was 0.157. Treat these as development cases. Neither the counts nor the old U-Net masks are reliable reference labels. |

## Alternative data

**First candidate for a controlled engineering experiment** — updated PCOSGen [training archive](https://zenodo.org/records/14592001) and [test archive](https://zenodo.org/records/14591782), both CC BY 4.0. Credit the authors and versions, link the license and mark changes. Use the specific visibility label. General abnormality includes cases without a visible polycystic ovary. Avoid diagnosing a person from these labels.

Both downloads matched Zenodo's published MD5 checksums. In memory, 3,200 train images yielded 3,120 distinct file hashes and 1,468 test images yielded 1,449. No identical file hashes crossed these two archives or matched the original Kaggle manifest. A [published description](https://pmc.ncbi.nlm.nih.gov/articles/PMC11499604/) reports online sourcing. Patient IDs, original rights and site independence need verification. This is a candidate for an audited image-pattern exercise only.

**Reject the supplied split for independent testing.** Matched image filenames to both label columns. Among identical-file groups, 36 train and 5 test groups had differing label pairs. This does not establish which field or label is correct. The visibility label also shifts from 362/3,200 training images to 549/1,468 test images. Training has 1,794 dimension pairs while test has one.

Using the project's default 64-bit ImageHash pHash, compare each image against its nearest match by differing bits. Of 1,468 test files, 255 had an identical perceptual hash in training, 929 matched within four bits and 1,250 within ten. Of all 4,668 files, 572 matched a Kaggle hash within four bits. These are screening flags, not confirmed duplicate patients. Review contact sheets, remove conflicts and split by source and related-image group before use. If too few independent cases survive, stop training plans. Do not treat these archives as independent external validation.

**Small secondary candidate** — [Telkom University Dataverse](https://doi.org/10.34820/FK2/QVCP6V). The record describes specialist annotations. The API lists 54 unrestricted files under CC0. Too small for a primary training plan. Check label equivalence, independence and privacy before any exploratory comparison.

**Preferred longer-term source** — an authorized collection with both classes per scanner, explicit label criteria, anonymized patient groups and an independent site. If none is available, limit claims to the public image benchmark.

## Public implementation review

Inspected default-branch file lists, selected source, notebooks and documentation. GitHub listed zero releases for each and no reuse license file was verified for any of the five. No external code or weights were imported. External model hosting was not validated.

| Project | Useful evidence and limits |
|---|---|
| [HANA](https://github.com/SUWAANsilveroak/HANA-PCOS-Care-Assistant/tree/master/ml-research) | Best reference for duplicate grouping, shortcut probes, input checks and held-out evaluation. The repository contains a TFLite file and newer model manifests. Their equivalence and independent patient provenance are unverified. |
| [Anish](https://github.com/anishvkalbhor/PCOS/blob/main/notebooks/03_ultrasound_model.ipynb) | EfficientNetB0 and visualization example. The test generator doubles as validation. No independent final evaluation, patient linkage or matching ultrasound checkpoint verified. |
| [Adeeba](https://github.com/Adeeba-Aslam2003/PCOS-Detection-Streamlit/blob/main/app.py) | Useful Streamlit and Grad-CAM example. App fetches Keras weights from Drive and accepts uploaded evaluation CSVs. No training notebook, reproducible split or traceable source verified in the four-file tree. |
| [Ali](https://github.com/AliRooshan/PCOS-Multimodal-Predictor/blob/main/backend/app.py) | Separate CNN and CatBoost probabilities are averaged. The notebook uses separate archives and an image validation split. No paired evaluation or required model bundle verified. Avoid combining unrelated patient data. |
| [Azmain](https://github.com/Azmain-Elahi/pcos-detection-explainable-ai) | Useful cross-dataset experiment design. [Split script](https://github.com/Azmain-Elahi/pcos-detection-explainable-ai/blob/main/scripts/split_dataset.py) randomly partitions files within class. Kaggle source overlaps ours. The cited Figshare ID returned 404 via API. No checkpoint or license file confirmed despite an MIT badge. |

## Phase 2B proposal, pending approval

1. Confirm rights, label definitions and patient/source identifiers. Inventory exact and near duplicates within and across datasets. Quarantine conflicts. Review overlays and both classes per source. Stop if labels follow format or patient independence cannot be established for the intended claim.
2. Freeze a versioned extractor and an image-to-features regression test. Preserve V2 artifacts separately. Reserve an untouched source or patient-group test set before preprocessing experiments. Keep the existing 15 development images out of final scoring. Split before augmentation.
3. Compare a majority baseline, metadata-only and border-only controls against five masked texture features and regularized logistic regression. Fit scaling and calibration inside training folds. Choose thresholds on validation only. Test masking and border removal. Do not select by old test scores.
4. If texture is inadequate and there are enough independent scans, try a frozen ResNet18 encoder and small classifier on the same split. Use Grad-CAM for shortcut inspection only. EfficientNet-B0 is another compact option, with no demonstrated advantage here. Defer segmentation until consistent expert masks and independent evaluation cases exist.
5. Evaluate once on held-out groups. Report class counts, confusion matrix, sensitivity, specificity, AUROC, precision-recall area, calibration and group-level confidence intervals. Inspect errors by source. If shortcuts compete or performance collapses on a new source, keep the demo and report the negative finding.

**Compute and learning effort.** Texture plus regression is low effort on a Windows CPU. ResNet18 is moderate effort with a Colab GPU for experiments and CPU inference to benchmark locally. Segmentation is high effort because of annotation and validation costs.

**Proposed flow.** Upload → quality and input checks → scan-region masking → versioned features → image-pattern estimate with limitations → separate checklist → report. Withhold unsupported inputs. No combined clinical probability or automatic diagnosis.
