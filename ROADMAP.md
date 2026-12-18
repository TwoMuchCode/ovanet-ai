# OvaNet AI roadmap

## Phase 1 — Restore local startup

Approved and implemented on dev. The local application passed its workflow checks. See PROGRESS.md for evidence and the optional SHAP restriction.

1. Check the editor's selected Python, terminal Python and pip paths. Look for an existing project environment. Record package versions and reproduce import errors there before changing anything.
2. If needed, create an isolated Python 3.11 environment. Review requirements.txt and pyproject.toml together. The former installs the project with -e . and requests headless OpenCV while the latter requests standard OpenCV. Select one compatible provider for cv2 and review shared dependency edits with the team.
3. Install approved runtime requirements into the selected environment. Run python -m pip check and direct imports of streamlit, pandas, torch, numpy, cv2 and ovanet.pipeline. Capture exact errors. Investigate Windows DLL or version issues only if reproduced.
4. Start with python -m streamlit run app/streamlit_app.py. Open the page and check for exceptions. Verify trusted existing fusion v2 files load without retraining or overwriting them. Exercise a permitted non-sensitive sample, checklist, visit comparison and PDF export. Record any unavailable checks.
5. Run python -m pytest, investigate failures and repeat affected checks. Document the working environment, startup command and remaining issues. Review the diff before committing tested fixes on dev.

Phase 1 is complete when setup is repeatable, the app renders and finishes a sample assessment, and test results and remaining limitations are documented.

## Later phases

2. [Phase 2C](docs/PHASE_2C.md) complete. Exploratory grouped baselines showed strong sequence dependence. Keep Fusion V2 as a legacy demo. The later Phase 4.6 approval covers isolated training only.
3. [Phase 3](docs/PHASE_3.md) complete. Compatible V2 scoring, separate candidate overlays, quality screening and independent clinical history are active.
4. [Phase 4](docs/PHASE_4.md) complete. Local opt-in history, illustrated PDFs and saved comparisons. Stop for owner review before Phase 5.
4.5. [Local evaluation](docs/PHASE_4_5.md) complete. Preserve frozen inputs, review failures and withhold clinical claims. Await owner approval.
4.6. [Model reliability experiments](docs/PHASE_4_6.md) complete. Keep Fusion V2 for demonstration. Require an independent annotated source before deployment consideration. Stop for owner review.

5. [Lagoon frontend](docs/PHASE_5.md) implemented locally. React and FastAPI share the established services with Streamlit. Ready for owner review.
5.5. [Portfolio presentation](docs/PORTFOLIO.md) complete locally. Offline synthetic demonstration, architecture and interview guide verified. No public release.
6. After approval, test a clean Windows installation and physical devices, audit accessibility and data handling, and review the synthetic portfolio demo for publication. Keep private history off public networks.
