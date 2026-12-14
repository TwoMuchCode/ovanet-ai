# OvaNet AI progress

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
