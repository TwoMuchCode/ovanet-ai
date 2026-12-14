# OvaNet AI

Explainable, decision-support research prototype for PCOS risk estimation from ovarian ultrasound images.

Built by Team TwoMuchCode for HackSpire '26.

> **Not a diagnosis. Not clinically validated. Not a medical device.** Research and education only.

## What it does

[Phase 2C experiment](docs/PHASE_2C.md) documents the optional historical replay, grouped baselines and why the app retains its existing model.

**Fusion V2 is a legacy demonstration.** The live detector differs from the version that generated the training features. Historical metrics apply to stored features only. See the [Phase 2B audit](docs/PHASE_2B.md).

1. **Preprocess** — grayscale, resize to 256×256, quality check
2. **Vision** — classical CV detects the ultrasound scan region and individual follicles
3. **Radiomics** — texture features (mean, std, entropy, GLCM contrast/homogeneity), reproducing a published baseline method
4. **Spatial graph** — follicles become nodes in a kNN graph; 8 statistics describe their spatial distribution
5. **Fusion** — a calibrated logistic regression model combines radiomics + graph features into a 0–100 risk score with LOW/MODERATE/HIGH bands
6. **Explainability** — every score comes with real, coefficient-based feature-family attribution, not a black box
7. **Clinical checklist** — a separate, rule-based Rotterdam-criteria checklist for reviewer cross-reference (never fed into the model)
8. **Longitudinal tracking** — compares two visits for risk trend
9. **PDF export** — structured report for the record

## Honest findings (reported, not hidden)

- **Dataset confound:** labels in the underlying public dataset correlate strongly with image-acquisition metadata (width, height, brightness, contrast) — a model using *only* that metadata reaches AUROC ≈ 0.99. Our real radiomics+graph model (AUROC ≈ 0.96 on held-out test) does not exceed this baseline. We report the shortcut baseline next to every headline number rather than hiding it.
- **Follicle detection** uses classical computer vision (no pretrained segmentation model was available). Validated against 15 expert-annotated images: precision ≈ 0.13, recall ≈ 0.20 after tuning. A real limitation, not a solved problem.
- **"Ovary region"** is the detected ultrasound scan area, not a verified anatomical ovary boundary.
- A graph neural network (GCN) embedding was tested separately and found to carry no real signal (AUROC ≈ 0.50 alone) — excluded from the deployed model for this reason.

Full detail: `docs/DECISIONS.md`.

## Tech stack

Python, Streamlit, OpenCV, scikit-learn, PyTorch, ReportLab.

## Running locally

Use 64-bit Python 3.11 and PowerShell from the repository root. For a fresh checkout, run the first two commands once. Keep the repository's trusted weights and processed data in place.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 and press Ctrl+C in PowerShell to stop. Select .venv\Scripts\python.exe in the editor. Activation is optional.

### Verify the installation

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -ra
```

The full suite includes optional GCN and U-Net checks. Normal prediction needs no PyTorch. Direct runtime versions live in pyproject.toml. The optional requirements-train.txt installs extra experimental tools. No training step is needed to run the app.

### Manual smoke test

1. Upload data/gold_test_annotations/images/img_0_1195.jpg. Check all five tabs and the quality messages. A scan mask is an approximate analysis region.
2. Look for a fusion v2 result, attribution and graph statistics. Download and open the PDF. Compare its rounded score and band with the page.
3. Submit the checklist. Confirm the image score stays the same. Compare the sample with img_0_1590.jpg as a demo pair.
4. Replace the main upload with a text file saved with a .png extension. Expect a readable-image error and no report for that file.

### Windows troubleshooting

- For missing modules or pandas DLL errors, confirm the interpreter with ` .\.venv\Scripts\python.exe -c "import sys, pandas; print(sys.executable, pandas.__version__)"`. Use the project installation commands above. Avoid mixing global packages and virtual environments.
- For torch shm.dll or c10.dll failures, use the tested CPU combination from the test extra (torch 2.8.0 and torchvision 0.23.0). Keep Windows protections enabled.
- On the development PC, Application Control blocked scikit-learn's _binning extension when importing optional SHAP. Consult the device administrator if experimental SHAP is needed. App explanations use the fitted coefficients.
- For missing model files, confirm all four fusion v2 joblib files are in weights/. Only load trusted artifacts. Missing baseline data hides the separate vote.

## Team

TwoMuchCode — Sahina (contracts, GNN, fusion, evaluation, app) · Madhumita (data, preprocessing, radiomics, follicle/graph detection, vision)

## Disclaimer

OvaNet AI is a research prototype for decision support only. It does not diagnose, rule out, or treat any condition. All outputs require review by a qualified clinician.
