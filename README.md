# OvaNet AI

**[New to OvaNet? Start here](docs/start-here/README.md)** for Windows setup, a practice scan and a plain-English explanation of the model and results.

A local research workspace for exploring ovarian ultrasound images, inspecting model decisions and testing how well image patterns transfer between datasets.

Built by Team TwoMuchCode for HackSpire '26.

> **Not a diagnosis. Not clinically validated. Not a medical device.** Research and education only.

![Synthetic OvaNet demonstration showing a scan, candidate markers and spatial graph](docs/portfolio/overview.jpg)

[Release review](docs/PHASE_6.md) | [Architecture and demo](docs/PORTFOLIO.md) | [Review a scan](docs/PHASE_5_4.md) | [Hospital evaluation](docs/PHASE_5_3_FOLLOWUP.md) | [Model experiments](docs/PHASE_4_6.md)

## What the evaluation tells us

| Evaluation | Observed result | Interpretation |
| --- | --- | --- |
| Internal test | 166 matched folder labels, 16 disagreed, 105 moderate | 91.2% agreement among decisive results at 63.4% coverage |
| Separate hospital source | 34 of 41 Normal scans scored HIGH | The model frequently failed to transfer |
| [Dataset audit](docs/PHASE_4_5.md) | 8,048 distinct files | Related frames can still represent the same patient |

**Engineering decision** &nbsp; Keep Fusion V2 available for research. The experimental score cannot establish a diagnosis. Try the [offline short film](docs/PORTFOLIO.md#behind-the-score--short-film) for a walkthrough without patient data.

## Where to find things

| Task | Folder |
| --- | --- |
| Edit the React website | [frontend/src](frontend/src) |
| Work on the API, image processing, reports or history | [ovanet](ovanet) |
| Use the original Streamlit interface | [app](app) |
| Review data and trained artifacts | [data](data) and [weights](weights) |
| Review experiments | [experiments/results](experiments/results) and [notebooks](notebooks) |
| Run application checks or research tools | [tests](tests) and [scripts](scripts) |
| Build or verify the short film | [scripts/portfolio](scripts/portfolio) and [production guide](docs/PORTFOLIO.md) |
| Read design decisions and validation reports | [docs](docs) |

On the development machine, open `.local/showcase/index.html` for the standalone presentation. Finished videos and previous editions are in `.local/portfolio/`. Preview images stay in `previews/` subfolders. The private evaluation collection remains at `.local/validation_collection/`. These local files are excluded from Git and do not come with a fresh checkout.

## Start the Lagoon workspace

Use 64-bit Python 3.11, Node.js with npm and Windows PowerShell. From the repository root, create the environment if missing and build the frontend. Only load model artifacts from a trusted checkout.

```powershell
python --version
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
.\.venv\Scripts\python.exe -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [OvaNet](http://127.0.0.1:8000). On subsequent launches only the last command is needed. Stop with Ctrl+C. Use one local worker. Anyone with local access may read or delete shared history. The [Lagoon guide](docs/PHASE_5.md) covers the viewer, privacy, Research Lab, local API and tests.

## What it does

[Phase 3 guide](docs/PHASE_3.md) covers validation thresholds, model explanations, clinical references and manual tests.

1. The website checks uploaded grayscale scans before scoring. It cannot verify that an image is an ovarian ultrasound.
2. Experimental legacy Fusion V2 uses historical detector 8eaa328, five texture summaries and eight spatial inputs. Its 0-100 output and bands are unvalidated model values.
3. The viewer uses tuned detector e9d9555 separately. Candidate spots are unverified. The scan mask is an estimate.
4. The explanation shows signed terms from fitted coefficients. The checklist records history independently and does not diagnose PCOS.
5. Download an illustrated research PDF, explicitly save local snapshots and compare two saved records. See the [Phase 4 instructions](docs/PHASE_4.md). The [grouped radiomics benchmark](docs/PHASE_2C.md) remains separate.

## Model reliability and limitations

See the [hospital transfer and outline audit](docs/PHASE_5_3_FOLLOWUP.md) before interpreting predictions. Fusion V2 returned HIGH on 34/41 scans labelled Normal in a separate dataset. The optional live Outlines view is for visual inspection only.

The subsequent [input reliability audit](docs/PHASE_5_INPUT_QUALITY.md) added pre-inference checks for noise and flat graphics. Some photos and unrelated ultrasound frames still receive scores. Use only known ovarian ultrasound inputs.

[Development and stress results](docs/PHASE_4_6.md) and the [optional Colab notebook](notebooks/phase46_visibility.ipynb) cover separate PCOSGen visibility models. None qualified to replace Fusion V2. No changes to trained weights or scoring. The website now rejects smooth ramps and dominant flat fills before inference. The historical Phase 4.5 gradient demonstration should now show an upload error. Noise, photographs and unrelated ultrasound can still pass. Never rely on this screen to establish anatomy.

## Private local use

Keep both interfaces on loopback. The repository contains previously tracked reference images. Review the [release boundaries](docs/PORTFOLIO.md#release-boundaries) before sharing any files.

Launch from the repository root with `.venv\Scripts\python -m streamlit run app/streamlit_app.py`. The project config binds to 127.0.0.1. Never expose this app to a shared network. Anyone who can access the app can read and delete its shared, unencrypted history in `.local/assessments.sqlite3`.

Use de-identified research data only. Save Assessment stores measurements once per upload. Checklist inclusion and local image storage require separate selections. The live PDF contains images even when local image storage is off. Downloads remain on your device after deletion.

## Historical experiments

- **Dataset confound:** labels in the underlying public dataset correlate strongly with image-acquisition metadata (width, height, brightness, contrast) — a model using *only* that metadata reaches AUROC ≈ 0.99. Our real radiomics+graph model (AUROC ≈ 0.96 on held-out test) does not exceed this baseline. We report the shortcut baseline next to every headline number rather than hiding it.
- **Follicle detection** uses classical computer vision (no pretrained segmentation model was available). Tuned on 15 annotated images with precision ≈ 0.13, recall ≈ 0.20 after tuning. A real limitation, not a solved problem.
- **"Ovary region"** is the detected ultrasound scan area, not a verified anatomical ovary boundary.
- A graph neural network (GCN) embedding was tested separately and found to carry no real signal (AUROC ≈ 0.50 alone) — excluded from the deployed model for this reason.

Full detail: `docs/DECISIONS.md`.

## Tech stack

React, TypeScript, Vite, Python, FastAPI, OpenCV, scikit-learn, SQLite and ReportLab. Streamlit remains available. PyTorch is used for experiments.

## Python setup and original Streamlit interface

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

### Private Streamlit smoke test

1. Upload data/gold_test_annotations/images/img_0_1195.jpg. Check all five tabs and the quality messages. A scan mask is an approximate analysis region.
2. Look for a fusion v2 result, attribution and graph statistics. Download and open the PDF. Compare its rounded score and band with the page.
3. Submit the checklist. Confirm the image score stays the same. Compare the sample with img_0_1590.jpg as a demo pair.
4. Replace the main upload with a text file saved with a .png extension. Expect a readable-image error and no report for that file.

### Windows troubleshooting

- For missing modules or pandas DLL errors, confirm the interpreter with ` .\.venv\Scripts\python.exe -c "import sys, pandas; print(sys.executable, pandas.__version__)"`. Use the project installation commands above. Avoid mixing global packages and virtual environments.
- For torch shm.dll or c10.dll failures, use the tested CPU combination from the test extra (torch 2.8.0 and torchvision 0.23.0). Keep Windows protections enabled.
- On the development PC, Application Control blocked scikit-learn's _binning extension when importing optional SHAP. Consult the device administrator if experimental SHAP is needed. App explanations use the fitted coefficients.
- For missing model files, confirm all four fusion v2 joblib files are in weights/. Only load trusted artifacts. The historical baseline vote is excluded from the website summary.

## Team

TwoMuchCode — Sahina (contracts, GNN, fusion, evaluation, app) · Madhumita (data, preprocessing, radiomics, follicle/graph detection, vision)

## Disclaimer

OvaNet AI is a research prototype for decision support only. It does not diagnose, rule out, or treat any condition. All outputs require review by a qualified clinician.
