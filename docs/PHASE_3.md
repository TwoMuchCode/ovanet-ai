# Phase 3 | Ultrasound and clinical review | 14 December 2026

## Active image path

The Streamlit uploader and both comparison slots call `ovanet.uploads.analyze_upload`. All rejections occur before prediction. Offline functions such as `analyze` and `analyze_fusion_v2_legacy` remain research utilities for regression comparisons and do not provide upload screening. Use the upload entry point for user files.

Pillow checks the encoded file and forces decoding. OpenCV reads color in BGR order as in the historical feature generator. A single grayscale preprocessing pass supplies both detectors. The original view preserves RGB. The enhanced view shows denoising and local contrast enhancement. The violet mask estimates the scan sector. Neither the mask nor the candidate outlines establish anatomy.

### Limits

These are engineering choices for a grayscale demonstration. No sensitivity or specificity for input screening has been established.

| Check | Action |
|---|---|
| Empty, corrupt or unsupported | Reject. Use a readable, single-frame JPEG or 8-bit PNG. Transparent pixels, unsupported color modes and inconsistent decoded dimensions are rejected. |
| File and dimensions | Reject above 10 MiB, 12,000,000 pixels or 8,192 pixels per side, or below 128 on either side. Warn if either side is below 256. |
| Original grayscale mean, range 0–255 | Reject below 5 or above 250. Warn below 20 or above 225 when otherwise accepted. |
| Original grayscale variation | Reject standard deviation below 3 or fewer than 8 distinct levels. Warn below 12 standard deviation. |
| Detail | Reject Laplacian variance below 2 on the original grayscale image. Warn from 2 to below 10. This depends on resolution and noise. |
| Color | Resize to 256 square. Count pixels where the largest and smallest color channels differ by more than 40. Reject above 25% of pixels, warn above 2% through 25%. |

[Phase 4.6](PHASE_4_6.md) added two checks before prediction. On a 256 × 256 grayscale copy, the app rejects images with standard deviation above 15 if fewer than 5% of pixels have absolute Laplacian values of at least 6. On the original grayscale image, it rejects a single shade occupying more than 55% of pixels brighter than 12.

Some photographs, noise and non-ovarian scans will pass. Some legitimate scans will fail, including color Doppler images. Use de-identified grayscale ovarian scans only. A pass is not confirmation of modality, anatomy or diagnostic quality.

### Model and explanations

The experimental legacy model is fusion-v2-radiomics-graph-only with historical detector 8eaa328. Its inputs are five masked grayscale summaries and eight measurements of the historical spots and their relationships. Under three spots, spatial fields except count default to zero. The score is a scaled model output. The bands are saved model thresholds. Neither is a validated probability, severity or diagnostic category. Dataset acquisition shortcuts and weak detection remain. See [Phase 2C](PHASE_2C.md).

Mean measures brightness, standard deviation measures its spread, entropy measures diversity of gray levels, contrast measures neighboring differences and homogeneity measures similarity. Spatial measurements cover candidate count, nearest-neighbor distance and spread, connectivity, clustering, peripheral distribution, area variation and coverage.

The signed values are standardized inputs multiplied by the average fitted linear coefficient across calibration folds. They omit intercepts and nonlinear calibration. They do not add to the displayed score. Family shares divide each absolute net family contribution by their sum. Opposing terms can cancel. These descriptions are model associations, never medical causes or confidence values.

The separate viewer detector e9d9555 uses stricter area and contrast filtering. Orange markers show equivalent-area radii with IDs, yellow points mark centers and blue widths reflect graph weights. All measurements use resized pixels or relative units. Comparisons use historical overlays and a five-point descriptive margin. No progression claim is supported.

Changing the primary upload clears the checklist and analysis cache. Failed attempts never enter the cache. Successful entries are keyed by file content and capped at three per session. Since [Phase 4](PHASE_4.md), the PDF uses an anonymous reference and can include the evaluated checklist by request. Save Assessment writes to a shared, unencrypted local database. Saving images requires separate consent.

## Clinical history

The checklist summarizes answers for discussion. It cannot establish ovulation, diagnose PCOS, exclude alternative causes or interpret a scan. Unknown, present and absent are separate. No image features, candidate counts or scores enter the checklist. Changes invalidate the previous summary.

- The [2023 International PCOS Guideline](https://academic.oup.com/jcem/article/108/10/2447/7242360) sections 1.1–1.5 inform the cycle guidance, clinician-assessed androgen excess and professional ultrasound question. Menstrual timing depends on years since the first period. A clinician should review persistent irregularity, absence of periods and rapidly changing symptoms. Self-reported irregularity does not prove ovulatory dysfunction.
- The [adolescent-specific recommendations](https://pmc.ncbi.nlm.nih.gov/articles/PMC11899933/) address both cycle irregularity and androgen excess after excluding other causes. Ultrasound morphology and AMH are excluded for adolescents. First-year variability can be physiological.
- As a conservative interface rule, show professional ultrasound history only for confirmed reproductive stage before perimenopause, age at least 20 and more than eight years since the first period with internally consistent timing. This gate is not a diagnostic cutoff. Unknown or inconsistent context excludes ultrasound. Do not infer a finding from a missing report. A professional may not need ultrasound when irregular cycles and androgen excess are already present.
- No universal AMH or LH/FSH thresholds are applied. The checklist neither adds hormone values as extra findings nor assigns a clinical score. Medication effects, pregnancy, competing conditions and laboratory interpretation require professional review.

## Verify manually

1. Run the [README launch command](../README.md). Upload data/gold_test_annotations/images/img_0_1195.jpg. Check the five tabs and the experimental-score warning. Expect 15 historical candidates and one viewer candidate in the tested environment.
2. Inspect all 13 signed inputs and family shares. Try img_0_4200.jpg for a connected viewer graph. Download the PDF and compare score, band, version, warnings and both counts.
3. Replace the scan with a blank PNG, tiny image or text file renamed .png. Check for an explanation and no tabs, score or download. Remove it and retry the original. Try a detailed grayscale 200 × 200 scan to see the resolution warning.
4. Evaluate with all Unknown. Try age 30, 16 years since first period and reproductive stage Yes. Enter a professional finding, then change age to 17 and timing to four years. The old summary must clear and the ultrasound question must disappear. Test Clear checklist. The image score should never change.
5. Compare img_0_1195.jpg and img_0_1590.jpg. Verify historical overlays and numerical changes. Replace one with corrupt bytes and verify the comparison disappears.
6. Run `.\.venv\Scripts\python.exe scripts/check_feature_parity.py` and `.\.venv\Scripts\python.exe -m pytest -q -ra`. The comparison script intentionally keeps the offline tuned path to measure drift. The upload tests check active scoring separately.
