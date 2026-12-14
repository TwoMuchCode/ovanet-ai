# OvaNet AI roadmap

## Phase 1 — Restore local startup

Approved and implemented on dev. The local application passed its workflow checks. See PROGRESS.md for evidence and the optional SHAP restriction. Wait for approval before Phase 2.

1. Check the editor's selected Python, terminal Python and pip paths. Look for an existing project environment. Record package versions and reproduce import errors there before changing anything.
2. If needed, create an isolated Python 3.11 environment. Review requirements.txt and pyproject.toml together. The former installs the project with -e . and requests headless OpenCV while the latter requests standard OpenCV. Select one compatible provider for cv2 and review shared dependency edits with the team.
3. Install approved runtime requirements into the selected environment. Run python -m pip check and direct imports of streamlit, pandas, torch, numpy, cv2 and ovanet.pipeline. Capture exact errors. Investigate Windows DLL or version issues only if reproduced.
4. Start with python -m streamlit run app/streamlit_app.py. Open the page and check for exceptions. Verify trusted existing fusion v2 files load without retraining or overwriting them. Exercise a permitted non-sensitive sample, checklist, visit comparison and PDF export. Record any unavailable checks.
5. Run python -m pytest, investigate failures and repeat affected checks. Document the working environment, startup command and remaining issues. Review the diff before committing tested fixes on dev.

Phase 1 is complete when setup is repeatable, the app renders and finishes a sample assessment, and test results and remaining limitations are documented.

## Later phases

2. Audit dataset sources, permissions, duplicates, patient grouping and acquisition shortcuts. Compare against a metadata baseline. Reconcile the peripheral index definition with the training data before considering retraining.
3. Evaluate ultrasound detection against annotations and review clinical checklist behavior separately.
4. Improve PDF reports and assessment history. Test privacy, missing values and repeat visits.
5. Redesign the existing frontend for clarity, accessibility and responsive use.
6. Complete regression tests, README, setup documentation and deployment checks.
