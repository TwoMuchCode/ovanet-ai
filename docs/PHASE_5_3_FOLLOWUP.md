# Follicle outlines and cross-source testing

## Decision

Keep Fusion V2 as a research demonstration. No new classifier has earned deployment. The live score now carries a warning about a serious source-transfer failure. The optional Outlines layer inspects dark regions. It can produce many false markings. It is separate from the candidate count, spatial graph, Fusion V2 inputs, clinical checklist, PDFs and saved history.

## New source

The [Borna et al. paper](https://doi.org/10.3389/fphys.2025.1520898) describes 301 transvaginal scans from Fatemieh Hospital, one per patient, from a single Philips system. The [supplied dataset](https://github.com/HananSaadat/ovarian_ultrasound_dataset) states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original RAR SHA256 is 438ee9602771aeae20870dff818fa1718fa1e3604588cff9a22acb9a1f0ae527. Files were renamed without changing the JPEG bytes. Keep the review copies private and check for identifying text before use.

The archive contains 41 Normal, 116 PCO and 144 Dominant Follicle images. There are 299 distinct byte sequences. Two repeated entries occur in Dominant Follicle. In sorted order 50 images had a previous perceptual hash within ten bits. None matched that threshold or exact hashes in the original training records or the selected PCOSGen cohort. Patient independence cannot be confirmed. The downloaded dimensions vary, despite the paper describing 1024-square scans. All PCO files were 728 pixels high. Only ten Normal files were that height.

### Before training with this source

All 301 images passed upload screening. [Fusion V2 bands](../experiments/results/phase53/fusion_bands.csv) included HIGH on 34/41 Normal, 96/116 PCO and 117/144 Dominant Follicle. The other bands were 52 moderate and two low across all categories. These bands are not equivalent to new folder labels. No combined accuracy is appropriate.

The three [frozen models](../experiments/results/phase53/external.csv) were tested using the saved fold-3 thresholds. Folder agreement on PCO versus Normal was 55.4% for the original EfficientNet head, 47.1% for averaged flip features and 52.2% for partial fine-tuning. Dominant Follicle was excluded from that comparison by design. Source labels do not establish a clinical diagnosis.

The [partial experiment](../experiments/results/phase53/partial.csv) used frozen ImageNet feature maps and retrained the final 1×1 convolution and linear layer for eight epochs with training-only horizontal flips, fixed batch-normalization statistics and group/class weighting. Three inner folds determined calibration and thresholds. On PCOSGen development the result was 42.3% accuracy, 100% sensitivity and 32.6% specificity. On the previously examined 60-image stress split it reached 71.7%, 83.3% and 63.9% respectively. CUDA was unavailable. Actual execution used CPU. No data left the computer for training.

### After opening the hospital labels for development

The 157 PCO and Normal images formed 144 connected similarity groups using perceptual hash distances of ten bits or less. Four grouped folds used one training fold (39–40 images) or all three available training folds (117–118). The same test fold stayed out of fitting in both conditions. The new models used a fixed 0.5 cutoff. All subsequent hospital comparisons are development evidence.

* [Within-source results](../experiments/results/phase53/hospital.csv) reached 93.6% accuracy for original EfficientNet features at both training sizes. Full training produced 115 true positives, 32 true negatives, nine false positives and one miss. A baseline using dimensions, brightness and contrast alone reached 93.0%.
* [Sensitivity checks](../experiments/results/phase53/transfer.csv) show that restricting the full-training predictions to height 728 reduced specificity to 10% (1/10) and balanced accuracy to 54.6%. On the 396 PCOSGen images, these four hospital-trained classifiers had sensitivity of 20.8–27.8%. PCOSGen uses different labels. This is a transfer probe only.

## Segmentation

The old evaluation compared original Labelme coordinates to 256-square detections. It now maps both axes independently and evaluates actual uploaded frames. The old generous centroid rule gives 4 matches, 40 unmatched predictions and 31 missed marks. This is distinct from segmentation overlap.

The 15 bundled scans contain 35 follicle polygons on eight images. Seven have no marked follicles. They were previously used for tuning and have no verified expert sign-off. They were used only for local evaluation. No new weights were fitted on them. [USOVA3D](https://usova3d.um.si/wordpress/index.php/usova3d-database/) requires login. No new expert follicle masks were obtained.

The [outline comparison](../experiments/results/phase53/outlines.csv) uses one-to-one matching. IoU measures intersection divided by union. Dice pools the foreground pixels across scans, without awarding automatic points for two empty masks.

| Method | Regions | Matches at IoU ≥ 0.50 | Pooled Dice |
|---|---:|---:|---:|
| Existing viewer masks | 44 | 0 | 0.035 |
| Optional multi-threshold contours | 100 | 16 | 0.228 |
| Synthetic pixel models, 16 training images, five seeds | 14–35 | 0–13 | 0.034–0.235 |
| Synthetic pixel models, 256 training images, five seeds | 25–36 | 7–11 | 0.183–0.214 |

The optional contours recover additional marked structures but leave 84 unmatched regions and miss 19 marks at this cutoff. The 32 suggestions on unmarked images are particularly concerning. Synthetic models used procedural ellipses, gain, speckle, contrast and blur variation. Neither synthetic model is active. Dark areas are not verified follicles. The main missing resource is independently reviewed instance outlines with confirmed negatives across multiple scanners.

## Reproduce

Use the Phase 4.6 and 5.3 private inputs, trusted local checkpoints and Windows tar with RAR support. Preserve existing outputs. Repeating experiments requires a separate clean output directory. Run from repository root with the project virtual environment.

```powershell
python -m scripts.phase53_finetune
python -m scripts.phase53_external
python -m scripts.phase53_transfer
python -m scripts.phase53_external --export-private
python -m ovanet.evaluation.eval_detector
python -m ovanet.evaluation.outline_study
```

The private archive is .local/phase53/ovarian.rar. Review copies and attribution are in .local/phase53/ovarian-review. Only aggregate evidence is committed. To inspect a current analysis, select Outlines and tap a patch or choose a region from the list. Adjust opacity, split and zoom to compare against source pixels. Area is measured on the processing grid, without physical calibration.
