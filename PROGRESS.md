# OvaNet AI progress

## 2026-12-18 | Workspace cleanup

Removed the disposable Phase 6 installation copy and temporary caches. Grouped production tools in scripts/portfolio and separated previews and narration from finished media. See the README folder guide and [updated commands](docs/PORTFOLIO.md). All 143 tests passed. Film verification, byte-identical HTML regeneration and offline Edge playback passed.

## 2026-12-18 | Phase 6 local release checks

[Release review](docs/PHASE_6.md). Clean Windows environment, both Edge workflows, lint, production build, 12 accessibility states, standalone film playback and 143 Python tests passed. Fixed a Windows launcher issue in setup instructions, heading and contrast findings, and missing headers on rejected requests. One offline page staged under .local/showcase. Physical phones, assistive technology and publication permissions remain open. Keep the app and repository private.

## 2026-12-18 | Behind the Score

[Short film and credits](docs/PORTFOLIO.md). Updated the offline page with the 2m54s film. Verified 4,168 frames, 28 voice cues, 50 captions and Edge offline playback. All four portfolio tests passed. Original walkthroughs preserved. Review voice and music on the intended playback device before sharing.

## 2026-12-18 | Phase 5.5 portfolio

[Presentation and architecture](docs/PORTFOLIO.md). Added a synthetic MP4 and offline case study under ignored .local/portfolio. Research Lab highlights source transfer. Corrected inaccessible button labels and a playback test incompatible with the restrictive content policy. Both Edge workflows, offline playback, lint, build, pip check and 136 Python tests passed. Keep the research API local. Review rights and privacy for 15 previously tracked reference images before any public release.

## 2026-12-18 | Phase 5.4 review experience

Interactive synthetic scan layers, upload guidance, keyboard-accessible review controls and visible history selections across filters. [Review guide](docs/PHASE_5_4.md). Lint, build, both Edge workflows and all 134 Python tests passed. Fusion V2 is unchanged.

## 2026-12-18 | Follicle and hospital follow-up

Corrected detector evaluation coordinates, added the optional live Outlines view and tested on a new hospital source. No classifier promoted. [Results and limitations](docs/PHASE_5_3_FOLLOWUP.md). All 134 tests and both Edge workflows passed.

## 2026-12-18 | Phase 5.3 performance

Moved model loading to startup. The new appearance head and source-confounded input probe remain offline. [Experimental evidence](docs/PHASE_5_3.md). All 131 tests passed.

## Phase 5 | Input reliability

Added noise and flat-palette rejection before inference. Rejected 65/75 controls, up from 52. All 128 Python tests and both Edge workflows passed. Remaining unsupported inputs and evaluation limits are recorded in [the audit](docs/PHASE_5_INPUT_QUALITY.md).

## 2026-12-17 | Phase 5.1 quality audit

Fixed keyboard escape from Focus Mode. Both isolated Edge workflows, frontend lint, build and all 119 Python tests passed. Random noise remains a known false acceptance. See [audit](docs/PHASE_5_1.md).

## 2026-12-17 | Phase 5 branding

Integrated the supplied women-and-wings web and print assets. Checked mobile, desktop and PDF headers. Updated the report privacy test to account for the embedded logo. All 119 tests, frontend lint and build passed.

## 2026-12-17 | Phase 5

Implemented the [Lagoon workspace](docs/PHASE_5.md) on dev with the existing Fusion V2 pipeline. Python regression tests passed (119). Built and checked the React application in Edge using synthetic fixtures and temporary history. See [checkpoints](docs/PHASE_5_PROGRESS.md). Awaiting owner review.

## 2026-12-17 | Phase 4.6 verification

All 116 tests passed in 63.03 seconds on dev. Compared all eight aggregate CSVs (1,449 rows) with local development, stress and website screening outputs using relative tolerance 0.00001. All matched. Updated the Phase 3 guide for current screening and optional history. No retraining or model promotion. Owner review remains pending before Phase 5.

## 2026-12-16 | Phase 4.6

Trained grouped texture models, SVM, forest and two frozen ImageNet heads on CPU. The capped cohort has 396 images, 11 positive-bearing similarity groups and no verified patient independence. EfficientNet led development ranking but had 23 false positives among 36 reserved negatives. No model promotion. [Full evidence](docs/PHASE_4_6.md). The live graphics check improved control rejection from 36 to 52 of 75. A wider research guard rejected 61. Security and privacy review remains necessary for any cloud transfer. 116 tests passed. No Colab execution, frontend redesign or push.

## 2026-12-16 | Phase 4.5

[Private validation collections and results](docs/PHASE_4_5.md). Recovered original Kaggle, XAI and hospital archives. Evaluated 8,048 distinct JPEG/PNG inputs plus five controls. Internal test had 166 correct, 16 errors and 105 moderate outputs. Overlap, acquisition bias and gradient acceptance preclude clinical claims. Manual privacy review remains outstanding. 105 tests passed and all 20 demonstration uploads matched in AppTest. No Phase 5 or push.

## 2026-12-16 | Phase 4

Implemented opt-in SQLite snapshots, image consent, illustrated research reports, history filters, confirmed deletion and version-aware comparisons. See [Phase 4](docs/PHASE_4.md) for storage limits and manual checks. All 100 tests passed. A fresh process reopened saved data. Edge completed the synthetic workflow after fixing test timing. Inspected 15 rendered pages after correcting a comparison table spill. History is local, shared and unencrypted. No model changes or push. Await owner approval before Phase 5.

## 2026-12-14 — Phase 3

Activated compatible Fusion V2 with detector 8eaa328 after parity checks on 15 reference scans. Tuned e9d9555 remains separate for visualization. Added validated uploads, signed model terms, clinical history eligibility, anonymous report details and state reset. [Guide and test steps](docs/PHASE_3.md).

Full suite passed 92 tests in 20.63 seconds. Live local Edge smoke checks covered five tabs, a 4,275-byte PDF download, unknown checklist answers, comparison and corrupt replacement clearing the report. Tests verified PDF content programmatically. No clinical validation, model training or dataset investigation. Phase 4 awaits approval.

## 2026-12-14 — Phase 2C

[Reviewed results and commands](docs/PHASE_2C.md). Recovered 325 held rows and retained 219 earlier candidates. Evaluated four baselines across three grouped folds. Only nine groups contained visible examples. Texture found 66/89, with 65 detections concentrated in two groups. No deployment change. The historical replay matched all 15 saved feature and prediction references. Default app behavior remains unchanged.

Prepared optional frozen ResNet18 and Grad-CAM code. No network training or Colab execution. Final suite passed 77 tests in 20.88 seconds. Await Phase 3 approval.

## 2026-12-14 — Phase 2B

Downloaded and verified 4,668 PCOSGen and 54 Telkom images under ignored data/raw/phase2b. [Audit report and reproduction steps](docs/PHASE_2B.md). Review holds leave 271 unassigned PCOSGen candidates, including 24 visible cases. All Telkom images had a close PCOSGen match. No trustworthy split or training. Obtain source and patient grouping and resolve conflicting labels first.

Replayed the old detector on 15 scans and matched all saved feature vectors. Live graph drift changed three bands. Fusion V2 remains a legacy demonstration. Added a shared texture extractor for future experiments. The full suite passed 70 tests in 13.49 seconds. No model replacement or ResNet18 training authorized.

## 2026-12-14 — Phase 2A investigation

Owner confirmed the Phase 1 website runs. [Phase 2A decision report](docs/PHASE_2A.md) records the local audit, five repository reviews, public archive checks and Phase 2B proposal.

- Original raw folder absent. Dimensions separate labels on all 287 test rows. Saved Fusion V2 test AUROC 0.9611 was reproduced from stored features only. Live graph features differed on all 15 bundled images and three score bands changed. Treat V2 as a frozen demo.
- PCOSGen is a conditional cleanup candidate. In-memory checks found conflicting labels on identical files and 929/1,468 test files within four perceptual hash bits of a training file. No independent evaluation dataset has been established.
- Next, establish permission, group independence, consistent extraction and a usable target before fitting anything. Prefer masked texture features with logistic regression, with frozen ResNet18 as fallback. Keep checklist separate.
- Documentation only. No training, new weights, pipeline edits or push. Phase 2B awaits approval.

## 2026-12-14 — Phase 1 implementation

Approved after initialization. Local application checks completed on dev. No push, retraining, changes to weights or system security changes. Phase 2 awaits approval.

- Created .venv using Windows Python 3.11.9 x64. Direct runtime dependencies are pinned. Headless OpenCV is the only cv2 provider. The project uses an editable install. CI now requests Python 3.11 and the test extra. Hosted CI was not run.
- Reproduced torch 2.15.0 shm.dll error 126. torch_cpu.dll referenced VCRUNTIME140_THREADS.dll, unavailable to the process. Torch 2.9.1 failed on c10.dll with error 1114. Torch 2.8.0 CPU and torchvision 0.23.0 imported successfully. Pandas 3.1.2 loaded without the previous DLL error.
- Initial pytest collection stopped with three torch errors. Final python -m pytest -q -ra --tb=short completed with 67 passed in 18.81 seconds, zero skips and no warnings. Pip check found no broken requirements. Windows Application Control blocked _binning during an optional SHAP import. No policy changes were made.
- Streamlit AppTest covered invalid input, same-name uploads, checklist and demo comparison. A fresh Python process loaded the model from another directory without torch. Live local Edge tests uploaded synthetic PNG and bundled JPEG img_0_1195.jpg, exercised five image views and downloaded PDFs with valid file markers. The server was stopped. PDF layout was not visually reviewed.
- These checks establish software behavior only. Dataset shortcuts, weak follicle detection and lack of clinical validation remain. Start Phase 2 with a data provenance and split audit after approval.

## 2026-12-14 — Initialization

Phase 1 awaits approval. Initial Git status was clean on dev tracking origin/dev at 4b9301a. No remote refresh performed. The sandbox account differs from the repository owner, so Git checks used a command-only safe.directory exception for this repository.

Repository root is C:/Users/HP/Desktop/OVANET/ovanet-ai. The Streamlit UI lives in app/, analysis in ovanet/, tests in tests/ and research records in docs/ and experiments/. Seven joblib files are present in weights/, including the four expected fusion v2 files. Loading and predictions remain unverified.

The available interpreter was C:/Users/HP/AppData/Local/Programs/Python/Python311/python.exe (Python 3.11.9, 64-bit). It meets the declared Python minimum of 3.10. No active virtual environment was evident. Importing the local ovanet package succeeded. Package discovery showed only ovanet, pip and setuptools.

From the repository root, the README launch command is `streamlit run app/streamlit_app.py`. The equivalent headless check `python -B -m streamlit run app/streamlit_app.py --server.headless true` stopped with No module named streamlit. Separate imports of torch and pandas each raised ModuleNotFoundError. No DLL failure was observed. Although pip check reported no broken requirements, direct imports failed in this environment.

No app page, inference, PDF or test suite was verified. No installs, source changes, training, deletions, commits or pushes. Next, confirm the intended Python environment and follow ROADMAP.md after approval.
