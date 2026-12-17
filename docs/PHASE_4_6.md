# Phase 4.6 | Visibility development study

## Locked design before fitting

Only PCOSGen's specific Visible versus Not-visible field is used. This estimates agreement with source appearance labels. No diagnosis, general abnormality, demographic or checklist inputs. The prior Phase 4.5 collection is development evidence only. There is no verified independent validation set.

Freeze 607526277b7d61b2b4f056b981eed50b5da1a9c964a98b7477cb6dfed5eff599, seed 46017. Keep the Phase 2C bridge graph and reviewed sequence links, including through excluded records. Keep all prior_hold exclusions. Permit oversized components as entire blocks. Discard rows with numeric filename prefixes spanning multiple components. Prefix semantics are unknown. Select at most 12 per component per label in SHA-256 order before fitting. The resulting class mix is artificial. Reserve components 36, 3 and 198 for a one-time transfer stress check after development comparisons. These large groups are from the same public archive, previously seen in Fusion V2 testing. No new model selection on them.

Three grouped outer folds in development. Each outer training partition has three grouped inner folds for out-of-fold calibration, early stopping and threshold choice. Fit preprocessing statistics and class/group weights inside training only. Use fixed regularized logistic, RBF SVM and forest comparisons, no hyperparameter sweep. Compare raw aspect-padded, standardized and CLAHE texture inputs. Use identical standardized 224x224 ImageNet backbones frozen in eval mode, a linear head with AdamW, 60 epoch limit, validation log loss patience 7 and train-only flips. Median inner best epoch for refit. No backbone tuning or stacking given six positive groups per outer training set.

Report ordinary image metrics and equal-component weighted metrics. Use inner logistic calibration of raw margins with positive slope only. Select cutoff by highest equal-component balanced accuracy on inner validation scores, ties nearest 0.5. Abstention radius is the inner 10th percentile of absolute distance to that cutoff. Report full forced decisions first, then actual coverage and selective errors. Measure input gate separately and combined. Majority always selects negative. Use average precision for PR area. Cluster bootstrap entire components on fixed outer predictions. Compare removing dominant positive groups 1 and 139, plus earlier 4 and 139. Choose research candidate by group balance, robustness, calibration and compute. Preserve all outcomes including failures. Do not promote any checkpoint to production.

## Development decision recorded before evaluating reserved components

Select EfficientNet-B0 as the single further research candidate. Among the two trained heads, it had higher equal-group balanced accuracy (.724 vs .594), higher pooled AUROC (.856 vs .747), slightly lower Brier loss (.124 vs .129) and fewer forced decision changes (9 vs 16 out of 240). It had lower image specificity than ResNet18 and insufficient precision. No deployment, ensemble or change of cutoff. Report the stress split for every fixed configuration. The trigger for further work is failure of the original objectives, regardless of stress results.

## Decision and limits

**Keep Fusion V2 as a clearly experimental demonstration. No new model qualifies for adoption.** The measured sensitivity does not compensate for poor specificity. Before a new selection cycle obtain rights-cleared appearance annotations with patient and acquisition identifiers, repeated independent sites and explicit non-ovarian negatives. Reserve a fresh external set. More compute cannot supply this evidence.

The only website change is a pre-score check for smooth gradients and dominant flat fills. An accepted file still follows the original Fusion V2 feature path. The clinical review remains separate. Frozen original V2 results from [Phase 4.5](PHASE_4_5.md) were 166 agreements, 16 errors and 105 moderate on 287 original Kaggle test files. The .961 internal AUROC measures another label. Resolution alone separated those classes. Comparing that AUROC directly with the new appearance experiments would be misleading.

## Source decisions

Counts are records before cross-source deduplication. Metadata and control counts come from [Phase 4.5](PHASE_4_5.md), [Phase 2B](PHASE_2B.md) and [Phase 2C](PHASE_2C.md). All 8,048 distinct readable inputs were available locally. No hospital image, inferred diagnosis, clinical field or new Kaggle record entered supervised training.

|Source|Available|Specific appearance study|Evidence and limitations|
|---|---:|---|---|
|Original Kaggle|3,846 readable, 1,921 distinct|0|1,562 infected, 2,284 notinfected rows. Unknown license and annotation process. 417 legacy similarity groups, 1,345 distinct training images. Resolution confounding. The 15 reference scans repeat test files.|
|PCOSGen updated|4,668, 4,569 distinct|396 across 172 similarity groups|911 Visible, 3,757 Not-visible, challenge annotations. CC BY 4.0. General abnormality is separate. Online sourcing and sequences, individual acquisition provenance uncertain. 423 rows close to original training, 1,376 more within ten bits.|
|PCOS-XAI|11,784, 3,996 distinct|0|6,784 infected, 5,000 noninfected. CC0 listing claims supervised annotation and describes rotation variants. 6,711 exact original matches including 4,616 training matches, 2,512 PCOSGen matches and 500 further close training rows. Only 700 new distinct files.|
|Telkom V1|54|0|40 normal, 14 pco. CC0, provider reports specialist labels. 54 close PCOSGen matches, 52 identical perceptual hashes. No separate holdout.|
|UDDMD V2|804 supported formats and 156 HEIC|0|223 reported hospital records, phone photos, CC BY 4.0. Unknown per-frame anatomy, text risk, no valid positive/negative counts. No close training matches found on supported formats.|

Excluded sources contribute zero eligible groups. Counts of independent patients and independent positive groups are unknown for every source. No independent video mapping or comprehensive original/augmented/synthetic flags were available. Absence of a hash match does not establish independence. We did not fit a learned input classifier to these small and skewed control categories.

### Recovered cases

Among 2,131 PCOSGen rows remaining after the prior source, conflict and duplication holds, 406 were positive across 13 components. A further precaution removed 396 ambiguous-prefix rows, leaving 1,735. Treating every shared numeric prefix as a verified video link would connect 404/406 positive rows into a single chain. This is a serious grouping uncertainty. The capped set uses 266 of the earlier 544 plus 130 from the previously oversized groups. The new downloads did not add trustworthy positive groups. Recovery within PCOSGen and the stricter prefix screen changed the number from nine to eleven. The new data and splits differ from Phase 2C. Scores from those studies are not paired improvements.

|Partition|Images|Visible|Not-visible|Groups|Positive-bearing groups|
|---|---:|---:|---:|---:|---:|
|Outer 0|111|15|96|56|3|
|Outer 1|111|15|96|56|3|
|Outer 2|114|18|96|57|3|
|Reserved stress|60|24|36|3|2|

## Implementation

- The experimental p46-letterbox-v1 path works on grayscale. Raw preserves aspect and pads. Standard estimates a foreground hull only if large enough, suppresses extreme margins, stretches the first to 99th percentiles and pads to 224 square. CLAHE is an additional comparison. The hull and margins can remove signal and cannot guarantee removal of annotations. Images for the CNN use three normalized grayscale channels. Texture features include intensity summaries, local binary patterns and gray-level co-occurrences.
- All models have the same folds and input keys. Logistic C .2, RBF SVM C 1 and 120-tree forest with minimum leaf 3. Statistics use weighted training rows only. Every label has equal total training weight and every group within that label gets equal mass. Metadata and border inputs are shortcut probes only. A numerical warning arose from a constant metadata column with weighted variance about -1.54e-39. Explicit centering resolved it. Development v1 and v2 decisions were identical, with score differences at most 2.23e-16. Use v2.
- Torch 2.8.0 CPU, torchvision 0.23.0. ImageNet ResNet18 and EfficientNet-B0 frozen representations were computed once independently for each image with fixed normalization and batch statistics. Augmented embeddings were only used for training indices. AdamW .001, weight decay .01, batch 32. Inner best state restored. Refits used 6/3/20 epochs for ResNet18 and 3/3/5 for EfficientNet in development. No clinical optimization or end-to-end fine-tuning. Separate linear state files require the matching hash-verified backbone.
- The inner calibrator is a regularized sigmoid fit to held-out training margins with equal component mass. Nonpositive slopes fall back to the original score. These scores do not estimate disease probability. EfficientNet development cutoffs were about .025, .033 and .021. The stress refit cutoff was .071. These low values reflect group weighting and different effective label frequencies. The first score bin in development averaged .035 against .122 observed for 327 rows. Calibration remains poor. No threshold was adjusted using stress outcomes.

## Measured results

Image-level forced binary decisions, including difficult inputs. All 396 passed the final research guard. AP is average precision, a step-function estimate of precision-recall area. Empty precision means no predicted positives. Full confusion matrices, coverage and calibration are in [aggregate metrics](../experiments/results/phase46/metrics.csv), [cluster intervals](../experiments/results/phase46/intervals.csv) and [reliability bins](../experiments/results/phase46/calibration.csv).

|Development model|Accuracy|Balanced|Precision|Sensitivity|Specificity|F1|AUROC|AP|Brier|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Always negative|.857|.500|-|0|1|0|.500|.143|.143|
|Metadata|.551|.668|.219|.833|.503|.346|.636|.271|.148|
|Borders|.539|.618|.198|.729|.507|.311|.633|.182|.233|
|Raw texture logistic|.655|.660|.242|.667|.653|.356|.704|.465|.125|
|Standard texture logistic|.455|.674|.205|.979|.368|.339|.734|.266|.131|
|CLAHE texture logistic|.562|.693|.230|.875|.510|.364|.776|.381|.126|
|Standard SVM|.497|.646|.202|.854|.438|.327|.698|.233|.133|
|Standard forest|.601|.585|.193|.562|.608|.287|.545|.154|.135|
|ResNet18|.601|.707|.244|.854|.559|.380|.747|.398|.129|
|EfficientNet-B0|.539|.714|.231|.958|.469|.372|.856|.550|.124|

|Reserved model|TN / FP / FN / TP|Accuracy|Balanced|Precision|Sensitivity|Specificity|F1|AUROC|AP|Brier|Decisive coverage|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|border|2 / 34 / 4 / 20|0.367|0.444|0.370|0.833|0.056|0.513|0.660|0.719|0.377|0.800|
|clahe|12 / 24 / 2 / 22|0.567|0.625|0.478|0.917|0.333|0.629|0.741|0.636|0.254|0.967|
|efficientnet_b0|13 / 23 / 4 / 20|0.550|0.597|0.465|0.833|0.361|0.597|0.752|0.734|0.323|0.783|
|forest|1 / 35 / 0 / 24|0.417|0.514|0.407|1.000|0.028|0.578|0.539|0.527|0.375|1.000|
|majority|36 / 0 / 24 / 0|0.600|0.500|-|0.000|1.000|0.000|0.500|0.400|0.400|1.000|
|metadata|35 / 1 / 14 / 10|0.750|0.694|0.909|0.417|0.972|0.571|0.935|0.879|0.376|0.850|
|raw|1 / 35 / 0 / 24|0.417|0.514|0.407|1.000|0.028|0.578|0.748|0.698|0.304|0.917|
|resnet18|11 / 25 / 8 / 16|0.450|0.486|0.390|0.667|0.306|0.492|0.498|0.500|0.351|0.850|
|standard|9 / 27 / 0 / 24|0.550|0.625|0.471|1.000|0.250|0.640|0.804|0.802|0.315|0.933|
|svm|30 / 6 / 3 / 21|0.850|0.854|0.778|0.875|0.833|0.824|0.888|0.758|0.369|0.917|

### What failed

- EfficientNet development TN/FP/FN/TP 135/153/2/46. Its 500-draw 95% group bootstrap intervals were .681 to .930 for AUROC, .762 to 1.000 for sensitivity and .369 to .586 for specificity. Equal-component weighting gave .728 AUROC and .724 balanced accuracy. Removing components 1 and 139 dropped pooled AUROC to .779 and AP to .181. Removing the former Phase 2C dominant pair 4 and 139 gave .808 and .274. These are sensitivity summaries on existing predictions without refitting.
- In seven [mixed development groups](../experiments/results/phase46/mixed.csv), EfficientNet classified all 45 positives and all 54 negatives as positive at the learned cutoffs. Mean within-group AUROC was .681. It flagged 85% of development negatives from the train archive and 38% from the test archive. These are archive origins, not independent sites. Development score correlations were .575 with contrast, .452 with dark borders and .172 with the possible annotation proxy. See [acquisition correlations](../experiments/results/phase46/acquisition.csv). The metadata-only stress AUROC of .935 is a strong warning. It does not establish which signal the CNN used.
- EfficientNet abstained on 23/336 development images. Accuracy of the remaining 313 was .546. In stress it abstained on 13/60, leaving 26 correct of 47 (.553), with .870 sensitivity and .250 specificity. Stress AUROC interval .583 to .977 is extremely unstable with three groups. Only 477 bootstrap draws included both classes. These intervals exclude training variability. SVM's higher stress accuracy was observed after locking the candidate. It had poor development performance. Do not switch to it using this result.
- [Stability measurements](../experiments/results/phase46/stability.csv) used the first 60 development hashes. A +12 brightness shift, 15% contrast reduction, 80% resize and eight-pixel padding changed 4/1/2/2 decisions respectively for EfficientNet, and 5/4/4/3 for ResNet18. [CPU measurements](../experiments/results/phase46/cpu.csv) are warm fold-0 end-to-end medians across 20 local cases. EfficientNet took 114 ms with about 16.2 MB of state, ResNet18 95 ms with 44.7 MB. Classical timings include computing all three texture views. Size includes backbone tensors for CNNs and serialized estimators for classical models. Timings vary with CPU load.
- Grad-CAM uses the trained held-out head and the last feature block. Inspected the activation-only grid and measured the mass on padded or dark pixels. The first available case per confusion cell and fold was selected. Of 22 maps two had zero positive activation. Over nonempty maps, an average 41% of EfficientNet mass and 27% of ResNet18 mass fell on zero-valued pixels. Some peaks hug edges. One EfficientNet false negative placed all positive activation there. No verified region outlines exist to establish attention to relevant anatomy. Local overlays are private.
- No model achieved all objectives. In particular high development sensitivity did not transfer at acceptable specificity or coverage. Retain EfficientNet for research only. Avoid selecting a more complicated ensemble from so few groups.

### Upload screening

See [counts by control and source](../experiments/results/phase46/controls.csv). The original gate rejected 36/75 controls. The website now rejects 52/75 (69.3%). The revised research gate rejects 61/75 (81.3%). The set combines generated controls and related real examples, including grayscale variants, so these are engineering checks, not population estimates. Twelve additional noise, chart and blur controls were generated for the revision. The 75 are separate from the earlier five Phase 4.5 controls. The original screen accepted one of those five, and both new checks reject all five.

The website blocks ramps with limited local curvature despite large intensity spread and graphics with a dominant flat foreground. It still accepts noise, four synthetic charts, seven photo/text examples, one retinal variant and two non-ovarian ultrasound examples. On the 396 study rows there were no new false rejections. Across the distinct source files previously accepted by the app the incremental website check added zero rejections. This does not prove anatomical authenticity. No changes to existing model features or thresholds.

The wider research screen also uses neighbor agreement, image sparsity and local texture. Its first version wrongly rejected 14 study inputs including 12 positives from the same component. Removing the extra color rule eliminated these rejections. The revision rejected 26 more of 1,921 Kaggle and 24 more of 3,996 XAI images than the deployed screen. It remains experimental. Files screen.csv, screen-v2.csv and website.csv preserve outcomes. The hospital images are only compatibility probes.

Additional control credits include the installed scikit-image samples and their documented permissions (astronaut, coffee, camera, coins, rocket, chelsea, text and retina), [Normal adult kidney](https://commons.wikimedia.org/wiki/File:Normal_adult_kidney.jpg) by Kristoffer Lindskov Hansen, Michael Bachmann Nielsen and Caroline Ewertsen under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [Ultrasonography of sludge and gallstones](https://commons.wikimedia.org/wiki/File:Ultrasonography_of_sludge_and_gallstones.jpg) by Mikael Häggström under CC0. The two public controls were downloaded unchanged for local testing. No local scan was sent to any external service.

## Reproduction and artifacts

Run from the repository root with the training environment, the existing audited archives, Phase 2C graph and Phase 4.5 inventory. Pretrained weights download from PyTorch with SHA-256 checks. The scripts refuse to overwrite existing runs. For a fresh study use a separate private workspace with the same inputs. Keep the original outputs for comparison. Preserve the manifests exactly including line endings.

~~~powershell
$env:MPLBACKEND = "Agg"
$env:MPLCONFIGDIR = "$PWD\.venv\mpl"
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.phase46.prepare
& $py -m scripts.phase46.features
& $py -m scripts.phase46.controls
& $py -m scripts.phase46.regression
& $py -m scripts.phase46.train
& $py -m scripts.phase46.report development-v2
& $py -m scripts.phase46.inference
# Freeze development choice before proceeding.
& $py -m scripts.phase46.train --stress
& $py -m scripts.phase46.report stress-v1
& $py -m scripts.phase46.audit
& $py -m scripts.phase46.package
& $py -m pytest -q
~~~

Under .local/phase46, development-v2 and stress-v1 contain metrics, intervals, group tables, reliability bins, plots, held predictions, fold assignments and checkpoints. Fold 3 means a head fitted on all development data. Its JSON stores the cutoff and calibration parameters. The local Predictor loads the matching CPU backbone from pretrained. Never load untrusted joblib files. The scripts are offline research utilities. Web storage and inference never load these checkpoints. The application test replay used temporary history. All 20 Phase 4.5 demonstrations were checked. Seventeen accepted cases retained scores, the two original rejections stayed rejected and the gradient now fails before scoring. The original collection including its historical guide remains unchanged.

116 tests passed locally. Both neural checkpoints replayed all 60 stress cases on CPU, maximum score discrepancy below 0.000001 and identical abstentions. Feature-only package replay reproduced 3,360 development predictions in a fresh temporary directory. Windows needed the noninteractive Agg plotting backend. The notebook cells passed syntax checks. Colab and CUDA were not executed.

### Optional Colab

All training was completed locally. No Google account or upload is needed. The [notebook](../notebooks/phase46_visibility.ipynb) repeats the experiment using the private OvaNet46-private-features.zip archive. It contains derived features, hashes, labels and code. No original scan files. Treat even embeddings as sensitive. No cloud permission is presumed.

1. Obtain authorization for cloud use of the derived data. Use a private Colab runtime. Open the notebook via File then Upload notebook. Choose Runtime then Change runtime type then T4 GPU if available.
2. In PowerShell run Get-FileHash .local\phase46\OvaNet46-private-features.zip -Algorithm SHA256. Run setup cells. Enter this digest as EXPECTED_SHA256 and change CLEARED_FOR_CLOUD only if authorized.
3. Run the upload cell, choose only your trusted ZIP, then execute verification, fitting, plots and stress cells in order. The export cell downloads OvaNet46-heads.zip. Follow the final cell for a separate Windows import. Identical scores across hardware are not guaranteed.
4. Image mode is optional and blocked until every scan has cloud rights and identity review. The generated review.csv is empty of approvals. After actual review, record YES and CLEAR only where confirmed and run python -m scripts.phase46.package --reviewed-images. The builder refuses partial approvals or changed bytes. No reviewed image ZIP was created. If even one image needs redaction, keep this run local and design a new audited cohort. Feature-only mode uses local Grad-CAM outputs because embeddings alone cannot recreate spatial evidence.
