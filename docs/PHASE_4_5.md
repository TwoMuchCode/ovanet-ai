# Phase 4.5 | Protocol before batch inference

Use the unmodified website entry point ovanet.uploads.analyze_upload, including validation. Keep every original row, including duplicate copies, screening failures and rejected fixtures. Cache only byte-identical inputs and record their reused time. Freeze inventory and selection before inference. Seed 45017. Sample without replacement within source-labelled strata, avoid close manual matches and keep a separate neutral blind copy. The blind set tests the interface. It is drawn from the manual pool and is not an additional independent test.

Only the original Kaggle infected and notinfected labels match the trained folder target. Report retrospective agreement separately for train, validation and held-out test by original split MD5. Count one per file hash and exclude conflicting labels. LOW maps to notinfected and HIGH to infected for this comparison only. MODERATE is indeterminate. Compute confusion matrix, accuracy, precision, sensitivity, specificity and F1 on decisive accepted cases and AUROC on all accepted scores including moderate. Report denominator, coverage, rejection and uncertainty. Holdout performance remains internal and acquisition confounded. Never pool reference copies, XAI, visible morphology, hospital conditions or general abnormality with these metrics.

For all sources report upload acceptance and band distributions. Unsupported fixtures have no expected model label. For manual demonstrations record apparent mismatches separately from errors against the original training target. Compare MD5 and nearest 64-bit pHash against training only. Flag distances 0-4 for priority review and 5-10 for possible similarity. Larger distances cannot prove independence. Screen cross-source matches as well. An exact duplicate, a near match and a shared patient are different claims. No clinical diagnosis or patient-level validation.

## Findings | 16 December 2026

Keep Fusion V2 as an explicitly experimental legacy demonstration only. Do not deploy or use it for medical decisions. Pause any claims of model improvement. The upload interface can be redesigned later with the limits displayed prominently. Independent evidence and model work are needed before relying on a prediction.

### Sources, privacy and independence

The controls below stayed private. No images went to online AI services. Downloads used public endpoints without tokens. The local register and raw directory may contain sensitive filenames and record-level descriptions. Never publish them. Consent or anonymization statements by providers do not establish that all burned-in text is safe.

- [Anagha Choudhari, Kaggle V1](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images). License unknown. Local verification of the original training material only. Do not redistribute. Provider folder labels lack clinical or annotator verification. 3,856 entries including ten empty files. 3,846 readable with 1,562 infected and 2,284 notinfected folder labels. 1,921 distinct hashes map to 1,345 train, 289 validation and 287 test. Use processed/splits.csv rather than archive train and test folders. All 15 bundled reference scans are test copies.
- [PCOS-XAI, ibadeus V1](https://www.kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset). Kaggle metadata lists CC0, retrospective collection and resident annotations with supervision. The description also calls it a simulation of messy data. No individual clinic, augmentation or synthetic provenance verified. 6,784 infected and 5,000 noninfected rows. Only 3,996 distinct hashes. 6,711 exact Kaggle rows, 2,512 PCOSGen rows and just 700 distinct new files. Overlap prevents accepting the claimed hospital independence. An uploader license cannot resolve third-party rights.
- [Khushnor Rahman Meem and Sharun Akter Khushbu, UDDMD V2](https://data.mendeley.com/datasets/jps36d9fn9/2), CC BY 4.0. Authors report 223 hospital records from Bangladesh and smartphone photos. JPEG/PNG pipeline checks cover 804 frames. Keep 156 HEIC originals in review. Record diagnoses are not per-frame labels and may involve other organs. This is a possible separate acquisition source only. No shared patient identifiers with training to verify independence.
- PCOSGen updated Zenodo archives and Telkom University V1 remain attributed as in [Phase 2B](PHASE_2B.md). 911 Visible and 3,757 Not-visible. Two Visible rows also have Appears normal, so preserve both fields. Telkom has 40 normal and 14 pco labels. All 54 have PCOSGen matches within two bits, including 52 at distance zero. Ten paired signals differed in the previous review. Three linked pairs crossed a band in this run. Neither labels nor patient identity are interchangeable.
- No additional eligible, provenance-verified independent ovarian test set was established from the other Zenodo, Figshare or university candidates. No human image was labelled original, synthetic or augmented by guesswork. Only the five generated controls are known synthetic here.

SHA-256 files for each frozen batch and a table of archive digests are in 08_Research_Results. The Mendeley archive matched the publisher checksum. Kaggle SHA-256 values are local version pins. Reference list hashes were screened separately against training. Per-row counts include copies.

|Source|Exact train MD5|0-4 bits excluding exact|5-10 bits|More distant, unresolved|
|---|---:|---:|---:|---:|
|Kaggle readable|2694|0|0|1152|
|Reference|0|0|0|15|
|PCOSGen|0|423|1376|2869|
|Telkom|0|0|0|54|
|XAI|4616|500|796|5872|
|Hospital JPEG/PNG|0|0|0|804|

### Upload outcomes

21,337 source rows including the 15 reference copies. 166 excluded before submission. 21,171 readable JPEG/PNG rows represent 8,048 distinct byte sequences. Of these distinct inputs 7,567 passed and 481 were rejected. Zero runtime failures. The five extra controls are separate. Reused timings describe the measured inference on identical bytes. Keep individual rejection details and input values in the local result CSVs.

|Source|Low|Moderate|High|Rejected|Excluded|
|---|---:|---:|---:|---:|---:|
|Kaggle|1039|1307|1500|0|10|
|Reference|4|3|8|0|0|
|PCOSGen|1483|1752|1432|1|0|
|Telkom|9|38|7|0|0|
|XAI|3280|3693|4719|92|0|
|Hospital|9|78|260|457|156|
|Synthetic|0|0|1|4|0|

Hospital rejection was 457/804, including 456 color and one transparency rejection. The remaining images skew HIGH (260/347). Among 715 more isolated hospital hashes, 403 were rejected and 234 HIGH. All 92 rejected XAI rows and one PCOSGen row failed dimensions. Ten different low-resolution manual cases passed with quality flags and eight HIGH. Four unsupported controls failed as expected. A synthetic gradient yielded HIGH at 60.15 with zero viewer candidates. The gate cannot establish modality. Do not infer calibrated probability from score magnitude. Across original Kaggle, PCOSGen and XAI the observed maximum rounded to 60.15.

|Distinct Kaggle split|Correct|Wrong|Moderate|Coverage|Accuracy|Precision|Recall|Specificity|F1|AUROC|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Train|896|1|448|.667|.999|.998|1|.998|.999|.999|
|Validation|180|9|100|.654|.952|.939|1|.824|.968|.974|
|Test|166|16|105|.634|.912|.895|1|.652|.944|.961|

All three splits had zero rejections among readable distinct inputs. Test TP 136, TN 30, FP 16 and FN 0 among 182 decisive outputs. The 105 moderate outputs included 15 infected and 90 notinfected. Across the three splits the 26 distinct errors appear 52 times including duplicates. Internal discrimination does not resolve the known acquisition shortcut.

All 16 test errors were 315 by 160 with quality flags. Compare these false positives with the 30 correctly LOW negative records. Average brightness was 75.8 vs 49.3, contrast 55.7 vs 41.5, dark edge fraction .444 vs .630 and bright edge .002 vs .004. Mean scoring candidate counts were 13 vs 15.9 and viewer counts 2.81 vs 3.67. Mean entropy was 4.404 vs 3.898 and graph degree 3.964 vs 3.861. These associations warrant investigating capture differences, without inferring cause. In the 544 Phase 2C records HIGH occurred in 80/89 Visible and 252/455 Not-visible cases. This illustrates limited separation at the active bands under source shift. No external accuracy is claimed.

### Collections and reproduction

Work from repository root with the existing environment. Do not overwrite an existing register. Raw originals remain in data/raw/phase2b and data/raw/phase45. Use a fresh local output location for a new study and preserve the existing freeze. The commands below reproduce this study with Phase 2B/2C inputs present.

~~~powershell
.\.venv\Scripts\python -m pip install openpyxl==3.1.5
.\.venv\Scripts\python -m scripts.acquire_phase45
.\.venv\Scripts\python -m scripts.prepare_phase45
.\.venv\Scripts\python -m scripts.prepare_phase45 Original Hospital XAI
.\.venv\Scripts\python -m scripts.evaluate_phase45 local Original Hospital XAI
.\.venv\Scripts\python -m scripts.overlay_phase45
.\.venv\Scripts\python -m scripts.report_phase45
~~~

Under .local/validation_collection use 10_Complete_Datasets for the four main collections plus reference copies. Hospital files stay in 09_Review_Required because of record photos, uncertain frame labels and privacy. Only neutral names are exported. Mapping and outcomes are private. Do not open the answer sheet or workbook before a blind run. The final 100 files are in 07_Blind_Test/Final and pair with 08_Research_Results/answers.csv. Ignore the earlier pilot ordering. Source inventory files are local.csv, Original.csv, Hospital.csv and XAI.csv. The manual set was frozen first, then each added source was frozen before its batch. No predictions determined membership. An initial strict pool had 63 examples. Supplementary scans retain the distance screen but can share broad similarity components. The 100 consist of 81 PCOSGen, 14 Telkom and five controls. Bands were 62 HIGH, 29 MODERATE and five LOW with four rejections. This selection is deliberately not representative.

Categories 1-6 are general normal, morphology, unspecified other abnormal appearance, varied aspect ratio, low resolution and unsupported. Scanner models are unknown. Unspecified abnormality cannot identify a disease. The example guide in 11_Demonstration explains the post-run selection and expected website behavior. Check images privately before any demo. Local Windows OCR was blocked by security controls. The fallback checks aligned bright marks at margins and flagged 17/100 manual files, 4,216/21,176 including controls overall. No conclusion about actual identifiers follows from this screen. No manual privacy clearance has been entered.

105 software tests passed. Streamlit AppTest matched all 20 demonstration uploads including both expected rejections with isolated history. Workbook CRC and eight sheet dimensions checked. No training, weight changes, threshold tuning, history writes to the owner's database or push.
