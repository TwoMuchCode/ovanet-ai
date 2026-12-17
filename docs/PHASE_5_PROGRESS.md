# Phase 5 · Lagoon

Work on dev only. Preserve the two existing working edits in PROGRESS.md and docs/PHASE_3.md. No push. The original Streamlit app and trained artifacts stay in place.

## Setup
Verified dev, Python 3.11.9 and the local recording. Installed web dependencies locally. React + TypeScript with Vite, local fonts, SVG planes in CSS perspective. The illustrative WebP is procedurally generated, unrelated to any patient. No WebGL requirement.

Next task is browser inspection of the automatic sequence at desktop and mobile widths, then FastAPI, workstation, history, research and regressions. From frontend run npm.cmd run dev. From the repo run .venv\Scripts\python -m streamlit run app/streamlit_app.py for the original UI.

## Visual foundation
React, Echo O, responsive navigation, seven-step overview, automatic sweep, candidate and graph layers, pause and reduced motion implemented. ESLint, tsc and Vite production build passed. Headless Edge with WebGL disabled inspected at 1366 x 768 and 390 x 844. Adjusted texture edges and paused resize. Native Rollup blocked by Windows, using portable WASM plus native Vite config loading. Navigation destinations pending. Next implement the local API and connect Analyze.

## Local services
Three API tests passed including upload and prediction parity, consent, comparison, PDF and local boundaries. Fixed empty majority precision by returning null. One uvicorn worker holds up to four transient drafts for 30 minutes. History uses the existing database, no schema change. Run .venv\Scripts\python -m uvicorn ovanet.api:app --host 127.0.0.1 --no-access-log after building. Next wire the React viewer and checklist to these endpoints, then history, research and browser tests.
