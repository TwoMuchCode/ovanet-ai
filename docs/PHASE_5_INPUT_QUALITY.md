# Input reliability after Phase 5.1

Both Streamlit and FastAPI use the same upload checks before candidate detection and Fusion V2. The old random-noise HIGH example now returns an upload error. No model, threshold for scoring, preprocessing grid, weight or stored result changed.

## Results

The 75 Phase 4.6 development controls were passed through the active upload pipeline. The previous website rejected 52 (69.3%). The wider offline guard previously rejected 61. The updated website rejected 65 (86.7%). This misses the 95% engineering objective. These are known controls, so this measures regression behavior only.

All nine noise controls and four flat charts changed from accepted to rejected. Seven photographic or texture examples, one retinal image and both unrelated ultrasound examples still passed. Even a structured synthetic texture can pass. Never infer modality or anatomy from acceptance. No improvement in classification accuracy, sensitivity or specificity is claimed.

A separate challenge used seed 5207 and ten files per transformation. The first revision rejected all JPEG noise cases but accepted all ten framed and all ten smoothed noise cases. After revising the checks, all 30 were rejected. These cases informed development and are excluded from the 75-control figure.

### Source regression

Replayed the new checks on previously accepted files after verifying source hashes. Previous rejections are retained because the added step only rejects. This avoids rerunning unchanged model inference. Counts are distinct within each source, with overlap between sources. The cohort is a subset.

| Source | Files checked | Previously accepted | Now accepted |
|---|---:|---:|---:|
| Original Kaggle | 1,921 | 1,921 | 1,921 |
| PCOSGen | 4,569 | 4,568 | 4,568 |
| PCOS-XAI | 3,996 | 3,973 | 3,973 |
| Telkom | 54 | 54 | 54 |
| Hospital | 804 | 347 | 347 |
| Reference copies | 15 | 15 | 15 |
| Appearance cohort | 396 | 396 | 396 |

The five historical unsupported fixtures remained rejected. No additional rejection was observed here. Hospital frame anatomy is uncertain. Neither these counts nor the reference-score parity tests establish a clinical false rejection rate.

## Rules and reproduction

The screen rejects images where the top 12 foreground intensities cover over 98% of foreground pixels. It ignores constant margins for the noise check only. A three-by-three grid tests neighboring pixel differences in both directions. Six regions with RMS differences above 1.25 times the regional standard deviation trigger rejection. A second check flags unusually uniform regional means and contrasts relative to average regional spread. These are engineering heuristics. Genuine homogeneous or heavily quantized scans could be rejected.

Run `.venv\Scripts\python -m scripts.audit_input_quality` from the repository root with the frozen Phase 4.6 website CSV, controls, cohort and validation files present. The audit prints aggregate counts. Run the software and browser checks in [the quality audit](PHASE_5_1.md). Successful workflow fixtures use spatially shaded textures or the synthetic illustration. Random noise is tested separately as invalid input.

Next collect permission-cleared examples of non-ovarian scans and photographs, reserve unseen sources, and evaluate anatomy screening separately before considering a learned filter.
