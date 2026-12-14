# Phase 2B | Dataset engineering decision | 14 December 2026

**Hold training.** There are 271 provisional PCOSGen rows after conservative review holds, with just 24 visible cases. Patient and video identities are unavailable. The original test portion contributes only two visible cases after screening. No defensible independent test source was established. No model fitting, augmentation, split allocation or replacement was performed.

## Sources and attribution

- Palak Handa, Anushka Saini, Siddhant Dutta, Harsh Pathak, Nishi Choudhary, Nidhi Goel and Jasdeep Kaur Dhanao. PCOSGen, updated Auto-PCOS [training](https://doi.org/10.5281/zenodo.14592001) and [test](https://doi.org/10.5281/zenodo.14591782) archives, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). General normal/abnormal and specific polycystic ovary visible/not-visible are separate fields. Use visibility for image research only. No diagnostic confirmation inferred. [Prior investigation](PHASE_2A.md) discusses reported online sourcing. Original permissions, individual sources and linkage remain uncertain.
- Adiwijaya, Untari Novia Wisesty and Widi Astuti. [Polycystic Ovary Ultrasound Images Dataset](https://doi.org/10.34820/FK2/QVCP6V), Telkom University Dataverse V1, CC0. All 54 unrestricted JPEGs matched the publisher's per-file checksums. Directory labels are normal (40) and pco (14). The provider reports specialist annotation. These labels may differ in meaning from PCOSGen visibility.
- No login required for these downloads. Preserve citation and attribution with derived outputs. Originals retained unmodified. Derived hashes, grayscale summaries, similarity links and review thumbnails stay local. Scanner text may contain identifiers. Do not publish contact sheets. Kaggle remains separate, using only its saved manifest for overlap checks.

## Reproduce on Windows

From the repository root with the Phase 1 environment and Git history available, run these commands. The acquisition script rechecks prior downloads. For network interruptions resume with the same command or use --source telkom or --source pcosgen.

```powershell
.\.venv\Scripts\python.exe scripts/acquire_phase2b.py
.\.venv\Scripts\python.exe -m scripts.audit_phase2b
.\.venv\Scripts\python.exe scripts/check_feature_parity.py
.\.venv\Scripts\python.exe -m pytest -q -ra --tb=short
```

Require 54 verified Telkom files and both Zenodo archives for a complete audit. The scripts use the existing environment including requests and ImageHash. Published MD5 values are checked before analysis. Telkom's persistent-ID bulk route worked when individual requests failed.

| Archive | SHA-256 |
|---|---|
| train.zip | d694effe7eab128114ac000a47633f7fe659ba14a16448eb7e664126f98bde48 |
| test.zip | 83a7a55632a30402e181b209cf71db19509cd6bb6f7029afd0772ba0816455fb |

Local outputs in ignored `data/raw/phase2b/` include manifest.csv, quarantine.csv, pairs.csv, review.png, telkom.json, telkom_manifest.csv and original files. Manifest row numbers identify pair endpoints. Reference rows index Kaggle splits.csv for PCOSGen and the PCOSGen manifest for Telkom. Quarantine is a status list, never deletion. A candidate is still subject to review.

## Audit results

All 4,668 PCOSGen images decoded. Train had 3,120 unique files out of 3,200. Test had 1,449 out of 1,468. No byte-identical overlap across supplied folders. Of 99 excess copies, some were in contradictory groups. One spreadsheet key marked nan had no matching image.

| Sequential operation | Held at step | Remaining |
|---|---:|---:|
| Image integrity | 0 | 4,668 |
| Entire conflicting exact-hash groups | 82 | 4,586 |
| Normal plus visible label combinations | 2 | 4,584 |
| Remaining redundant copies | 58 | 4,526 |
| Close Kaggle references | 505 | 4,021 |
| Tight groups with conflicting visibility or flagged members | 2,313 | 1,708 |
| Remaining unresolved non-identical pairs | 1,380 | 328 |
| Telkom overlap | 54 | 274 |
| Additional weaker Kaggle flags | 3 | 271 |

- SHA-256 exact groups disagreed on general labels in 33 cases and visibility in eight. Both copies were held in each case. No label was guessed.
- The 64-bit perceptual hash screen found 98,156 pairs within ten bits. Connected links within four bits produced 1,357 groups, largest 438. Chaining can overgroup. These are review units, not patient counts. Of test images, 929 had a train match within four bits. There were 572 PCOSGen rows within four bits of Kaggle before earlier exclusions.
- Inspected eight pairs from review.png across four distance ranges and both matching and differing visibility labels. Rows 49/9 and 134/121 show nearly repeated frames with matching overlays. The second pair disagrees on visibility. Rows 4/2 show similar fan framing but differing internal detail. Other examples show shifted scan content and text at the edges. Do not infer patient identity or relabel by hash. Bright-border fractions screen for possible markings, without identifying devices.
- All 54 Telkom scans had distinct close PCOSGen counterparts, 52 at zero bits and two at two bits. No exact byte matches. Four side-by-side examples (Telkom manifest indices 0, 15, 40 and 53) showed matching structures. Ten pairs had different category signals when comparing pco with visible. Do not use Telkom as an independent holdout.
- PCOSGen train had 1,794 dimension pairs, test only one. Among remaining rows, median grayscale brightness was 65.32 for visible versus 56.64 for not-visible, contrast 58.08 versus 44.59, and dark border fraction 48.9% versus 47.4%. Border strips span the outer 10% on each edge, dark below 15 and bright above 240 on a 0–255 scale. These differences warrant controls. No new classifier was fitted to measure shortcut learning.

| Supplied origin only | Visible | Not-visible | Total |
|---|---:|---:|---:|
| Train | 22 | 117 | 139 |
| Test | 2 | 130 | 132 |

**No final split exists.** All 271 are unassigned. Missing patient, source and video linkage, uncertain labels, class imbalance and likely overlap make the current evidence insufficient. Conservative holds may be reversible after review. No baseline scores, confusion matrices or calibration estimates exist for this phase.

## Feature compatibility

The historical script read OpenCV BGR images, applied the shared preprocessing, classical detection, scan-mask radiomics and graph construction. Detector revision 8eaa328 used percentile 88, area 12–800 and no local ring contrast filter. The live version uses percentile 75, area 40–800 and minimum ring contrast 0.08. Preprocessing and radiomics were unchanged. Graph changes were documentation only.

The parity script loads the pinned local Git detector in memory and matches by file MD5. All 13 historical values matched on 15/15 reference scans within absolute tolerance 0.00001. Live texture matched 15/15, live graph vectors 0/15. Three bands changed. This explains the sample mismatch without claiming full reconstruction on the unavailable raw dataset. Preserve Fusion V2 as a legacy demo. For future training and inference call `ovanet.data.texture.texture_vector` on encoded bytes and record version sector-texture-1 and ordered RADIOMICS_COLS with the model. Reject version mismatch at integration.

## Conditional experiment specification

1. Obtain source, video and patient identifiers plus rights and label review. Adjudicate linked groups and unknown cases. Reserve a fresh source before model selection. Within remaining sources keep entire patient, video and confirmed duplicate groups together. Aim for 70/15/15 by group with both classes represented, seed 42. Check no overlaps and report effective group counts. Apply augmentation to training only.
2. On identical partitions compare training majority, metadata (width, height, brightness, contrast), border only (dark and bright fractions) and five texture values. For the last three use training-only standardization and logistic regression with C=1, max_iter=2000. Set the decision threshold using validation only. Evaluate once on the locked test set with accuracy, precision, recall, specificity, F1, AUROC, confusion matrix, Brier score and reliability bins by source. Compare with metadata and border controls and inspect errors.
3. Only after approval, use Colab GPU with ImageNet ResNet18 frozen in evaluation mode, a trainable binary linear head, grayscale replicated across channels, 224-pixel inputs and pretrained normalization. Start with batch 16, Adam at 0.001, up to ten epochs and validation early stopping. Inspect Grad-CAM at the last convolutional block for overlays and borders. Test the same saved preprocessing and CPU state dictionary on Windows. Compare latency and scores with the simple baseline. Retain the simpler option unless evidence across sources supports a meaningful improvement. Keep the checklist independent.
