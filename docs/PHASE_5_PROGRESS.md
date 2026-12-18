# Phase 5 · Lagoon

Work on dev only. Preserve the two existing working edits in PROGRESS.md and docs/PHASE_3.md. No push. The original Streamlit app and trained artifacts stay in place.

## Setup
Verified dev, Python 3.11.9 and the local recording. Installed web dependencies locally. React + TypeScript with Vite, local fonts, SVG planes in CSS perspective. The illustrative WebP is procedurally generated, unrelated to any patient. No WebGL requirement.

Next task is browser inspection of the automatic sequence at desktop and mobile widths, then FastAPI, workstation, history, research and regressions. From frontend run npm.cmd run dev. From the repo run .venv\Scripts\python -m streamlit run app/streamlit_app.py for the original UI.

## Visual foundation
React, Echo O, responsive navigation, seven-step overview, automatic sweep, candidate and graph layers, pause and reduced motion implemented. ESLint, tsc and Vite production build passed. Headless Edge with WebGL disabled inspected at 1366 x 768 and 390 x 844. Adjusted texture edges and paused resize. Native Rollup blocked by Windows, using portable WASM plus native Vite config loading. Navigation destinations pending. Next implement the local API and connect Analyze.

## Local services
Three API tests passed including upload and prediction parity, consent, comparison, PDF and local boundaries. Fixed empty majority precision by returning null. One uvicorn worker holds up to four transient drafts for 30 minutes. History uses the existing database, no schema change. Run .venv\Scripts\python -m uvicorn ovanet.api:app --host 127.0.0.1 --no-access-log after building. Next wire the React viewer and checklist to these endpoints, then history, research and browser tests.

## Workspace and history
Built and linted. Edge end-to-end smoke passed through two synthetic uploads, invalid content rejection, review, checklist, both consent settings, history and PDF downloads against a disposable DB. The synthetic noise fixture received a score, illustrating that the image gate cannot establish anatomy. Existing inference unchanged. Observed displaced hero rings during motion. Next fix SVG transform origin, check pan and add Research Lab. Re-run .venv\Scripts\python scripts/check_web.py after rebuilding.

## Research and visual review
Research Lab explains 287 internal images separately from grouped PCOSGen models. Interactive denominator, model, partition and metric controls, confusion counts and calibration bins use documented counts and checked-in CSVs. Fixed ring alignment and viewer pan bounds. Build, lint and expanded Edge workflow passed with WebGL disabled, including registration, reduced motion, 360 to 1920 widths, real moderate synthetic case and research controls. Inspected local screenshots. Next finalize hardening, full Python tests and documentation.

## Verification
Live viewer and second-scan comparison now expose the actual legacy detector as a separate layer. Saved evidence remains the original five views. Added accessible navigation and light, dark, monochrome Echo O marks. Checked icons at 16, 24, 32 and 44 px. Canceled unused expiry timers. Python regression suite passed 119 tests in 41.65 seconds. ESLint, tsc, production build and full local Edge smoke including live and saved comparisons passed. pip check passed. No new known blocking UI bug. Next finish setup and API documentation, review Git scope.

## Handoff
The animation now stops offscreen and in hidden tabs. The fallback test disabled ResizeObserver and reached the upload screen. Lint, build and Edge workflow passed again after that change. The guide, roadmap and decision log are updated. No public deployment or push. The pre-existing Phase 4.6 verification notes remain outside the Phase 5 commits.

Run from the repository root in PowerShell with `.\.venv\Scripts\python.exe -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000 --no-access-log`. Open http://127.0.0.1:8000/. For rebuilds use `npm.cmd run build` in frontend.

Current state is ready for owner review. Known limitations include false acceptance of synthetic noise, transient draft expiry, unencrypted local storage and verification in Edge only. Next task after approval is a clean Windows installation rehearsal and physical-device accessibility checks. No Phase 6 work started.

## Final brand update
Replaced the Echo O direction with supplied artwork. Seven production files matched the ZIP byte for byte. Reviewed Edge at 360, 1366 and 1920 px, icons at 16 and 32 px, plus synthetic assessment and comparison PDFs. Each sample rendered three pages. Updated metadata-only export checks to verify logo pixels and transparency. 119 tests passed in 39.89 seconds. Lint and production build passed. Restarted the local server on port 8000. Next is owner review.

## Phase 5.1
Fixed Focus Mode keyboard navigation. Extended scripts/check_web.py with disposable mobile history, keyboard, eligibility, viewer and timing checks. Both browser workflows passed, along with lint, build and 119 Python tests in 40.32 seconds. See [audit](PHASE_5_1.md). Startup unchanged. Next check physical-device performance and prioritize false acceptance of unsupported images. Model unchanged.

## Input reliability
Added shared pre-inference quality checks. Lint, production build, 128 tests and both Edge workflows passed. The running local API was restarted. See [evidence](PHASE_5_INPUT_QUALITY.md). Next investigate independent negative examples, especially other anatomy. No model changes.

## Website speed
Preload trusted Fusion V2 files at server startup and allow browser caching only for public artwork and fingerprinted frontend assets. Private API responses remain no-store. Both Edge workflows and 131 Python tests passed. The first synthetic analysis reached review in 0.94 seconds on one run. Next document the isolated model experiments.

## Phase 5.3
Both offline experiments completed. The appearance head regressed on development. The anatomy probe accepted nine of ten unsupported controls. See [results](PHASE_5_3.md). No promotion. Next obtain cross-source labels and reserve unseen patient groups.

## Phase 5.3 follow-up · model evaluation
Added partial EfficientNet tuning, fixed hospital source evaluation and small versus full grouped training. Source shortcuts remain severe. No model promotion. Checkpoints and the private review folder stay in .local/phase53. Next finish outline evidence and release checks.

## Phase 5.3 follow-up
Optional multi-threshold Outlines view and hospital warning live. Corrected source-grid mapping and tested segmentation via one-to-one mask overlap. 134 Python tests passed in 34.63 seconds. Lint, production build and both Edge checks passed. See [follow-up](PHASE_5_3_FOLLOWUP.md). Next obtain multi-scanner expert outlines before further promotion decisions. Phase 5.4 has not started.

## Phase 5.4 | Review and navigation

Added an interactive synthetic layer explorer alongside the existing animation, upload guidance, review shortcuts, visible slider values and persistent comparison selections across filters. Lint, production build and both Edge workflows passed with synthetic fixtures and disposable databases. No model changes. Next check narrow layouts and shortcut focus, then run the full suite. Start from frontend with npm.cmd run build then use .venv\Scripts\python -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000 from the repository root.

## Phase 5.4 | Verification complete

Added Score navigation, focus restoration and narrow-screen review controls. Verified desktop and mobile layouts, multiple-file handling, review navigation and filtered selection. Both Edge workflows, lint, production build and 134 Python tests passed. No known blocking regression. Physical phones and other browser engines remain unverified. [Startup and review guide](PHASE_5_4.md). Next check the guide on a physical phone before release preparation.

## Phase 5.5 | Synthetic showcase

Research Lab now highlights hospital transfer and offers keyboard-accessible section navigation. Fixed decorative numbering in the accessible labels after a browser timeout. Lint, build and both Edge workflows passed. Recorded a silent captioned synthetic walkthrough with a temporary database. Decoded all 697 frames. Packaged a self-contained offline case study with a reviewed video hash. Switched the playback test to property polling to respect the page security policy. Offline Edge playback and 360/1366 layouts passed. Open .local/portfolio/OvaNet.html directly. Next document the architecture, privacy gate and interview guide and run Python regression tests.

## Phase 5.5 | Local handoff

[Portfolio guide](PORTFOLIO.md) includes the two architecture diagrams, resume wording, interview questions, build commands and release restrictions. README, roadmap and guide local links checked. Python suite passed 136 tests in 34.18 seconds. Dependency check clean. Offline file verified in Edge. Launch .local/portfolio/OvaNet.html directly or use the Phase 5.4 startup commands for local inference. Video SHA256 78C647CCFE7AA8342C5CDDE51637C7C41807BC60E613447B80258509FECBFEB9. No publication. Next review the 15 existing tracked JPEGs and repository history before changing visibility. Clean Windows and physical device verification remain pending for Phase 6.

## Narrated showcase

Offline Kokoro speech added to the original demo without re-encoding the picture. ONNX Runtime 1.32 crashed on import so the isolated speech runtime uses 1.20.1. Verified matching video streams, audio in 11 cue windows, three export tests and Edge offline playback. See PORTFOLIO.md for reproduction. Next review the voice by ear.

## Behind the Score | Film cut

Rendered a 173.67 second short film with original music, 28 on-device speech cues, synthetic app footage, aggregate results and two illustrative Commons photographs. Original walkthroughs untouched. scripts/portfolio/check_film.py decoded all 4,168 frames and verified all voice windows and 50 captions. File stays in .local/portfolio/Behind-the-Score.mp4. Next package and test the offline player.

## Behind the Score | Offline release candidate

Open .local/portfolio/OvaNet.html in Edge. Older narrated edition retained in OvaNet-Walkthrough.html. The [guide](PORTFOLIO.md) covers build, credits and sources. Offline Edge playback and captions verified at 1366 and 360 px layouts. Four portfolio tests passed. Review sound on actual speakers before sharing. No release or model change.

## Phase 6 | Clean install and accessibility

Windows 3.11.9 fresh venv and npm ci from an isolated dev archive succeeded. The py launcher could not see Python, so the README uses python. Dependency check, frontend lint, production build and both clean Edge workflows passed with disposable history. Corrected page heading levels and viewer semantics. Dimmed background dots after sampling text contrast. Twelve Edge states passed axe checks. Gradients need manual review, lowest measured sample now 5.4. Next finish local release checks, API privacy and full regression. No physical device or screen reader test yet.

## Phase 6 | Release candidate

[Release review and commands](PHASE_6.md). Staged one offline page at .local/showcase/index.html. Hardened early API rejection headers. Clean runtime browser regression, lint, build, offline player and 143 Python tests passed. Keep private history and all training assets off public networks. Next verify a physical phone and screen reader before owner review for distribution.
