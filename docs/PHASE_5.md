# OvaNet · Lagoon

Local research software. Scores describe an experimental image pattern. A qualified clinician must interpret the original images and clinical history. This redesign has no effect on model accuracy.

## Run on this Windows laptop

Use PowerShell. The existing environment and frontend build are ready.

```powershell
Set-Location 'C:\Users\HP\Desktop\OVANET\ovanet-ai'
.\.venv\Scripts\python.exe -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [Overview](http://127.0.0.1:8000/), [Analyze](http://127.0.0.1:8000/#analyze), [History](http://127.0.0.1:8000/#history) or [Research Lab](http://127.0.0.1:8000/#research). Stop with Ctrl+C. The earlier standalone HTML preview is separate from this build.

For a fresh checkout use Python 3.11 and a recent Node version supported by Vite 7. Tested here with Python 3.11.9 and Node 26.14. Keep the trusted local model artifacts in place. Run these once from the repository root before launching.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend
npm.cmd ci
npm.cmd run lint
npm.cmd run build
Set-Location ..
```

For editing, run the API as above, then run `npm.cmd run dev` in a second terminal inside `frontend`. Use [the development server](http://127.0.0.1:5173) with its API proxy. Rebuild after edits and restart the API. If the root returns 404, check that frontend/dist/index.html exists before starting the server. The build uses the WebAssembly Rollup package because Windows blocked its native module. Keep Windows protections enabled.

The original interface still runs separately with `.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1` at [port 8501](http://127.0.0.1:8501).

## Walkthrough

1. Watch Overview for 16 seconds. Pause, resume and try a narrower window. Keyboard users can skip navigation. Reduced motion starts with the separated planes.
2. Choose Analyze. Use a permitted de-identified grayscale PNG or JPEG. Drag it in or browse, check preview, replace or remove it, then select Analyze scan. A blank image should produce a validation message. Limits are 10 MiB, 128 to 8192 pixels per side and 12 megapixels.
3. Open each layer. Zoom and pan by dragging or using arrow keys in the viewer. Fit resets the view. Try Focus, fullscreen, opacity and the original/processed split. Processed views use a 256 × 256 grid registered back to source proportions. Inspect candidate coordinates on that grid. The region is only an estimate.
4. Compare **Scoring** with **Candidates**. Scoring shows the legacy detector used by Fusion V2. The viewer has different brightness, area and local contrast checks. Its counts may differ. Read the signed terms and quality notes. Moderate is inconclusive. Positive terms raise model output without proving a cause.
5. Evaluate the separate checklist. Unknown answers are allowed. The adult ultrasound question is conditional. Changes invalidate the review. Include it in a save or export only by checking the separate box. Try a second scan for live comparison.
6. Download the PDF. Live PDFs include images. For a synthetic test of persistence, save once with image storage off and save a different analysis with explicit consent. Use a disposable database for practice by setting `$env:OVANET_HISTORY_DB = Join-Path $env:TEMP ("ovanet-" + [guid]::NewGuid() + ".sqlite3")` before starting the API in a fresh shell.
7. Search and filter History. Details and PDFs use the saved snapshot. Select two assessments in order and download a comparison. Missing images stay missing. Incompatible versions suppress deltas. Check deletion only with disposable records. Bulk deletion needs the exact text DELETE ALL and includes hidden records.
8. In Research Lab switch between all images and decisive predictions. In the second experiment switch partitions, choose AUROC, select Metadata only and inspect the confusion counts and calibration. The controls change the display only.

## Architecture and privacy

React 19, TypeScript, Vite, local fonts, Lucide and CSS use a single browser origin. One FastAPI process serves only the production build and API. Hash routes support direct navigation. Streamlit and the new server share Python services. No model retraining, threshold changes, browser inference, telemetry or remote image analysis.

Use one worker on loopback. No accounts or encryption are provided. Anyone with local access could read or delete history. Never expose this server over a network. Uploaded bytes pass through the existing decoder, screening, graphics rejection and Fusion V2 pipeline. The service holds up to four recent drafts in RAM for at most 30 minutes. Leaving Analyze releases drafts when possible. Reloading loses the browser view. A draft can expire while visible. Reanalyze if export then fails.

SQLite history is shared with Streamlit in `.local/assessments.sqlite3` unless OVANET_HISTORY_DB is set. Records require explicit saving. Image consent defaults off. Five established report views can be stored. The extra legacy scoring overlay exists only during live analysis. No image storage does not remove measurements or an explicitly included checklist. Downloads are separate private files.

### HTTP interface

Use the same origin and the header `X-OvaNet: local`. Cross-origin browser calls are unsupported. No access log is needed. Responses request no caching. Errors use a detail message. Invalid fields return 422, oversized requests 413 and expired drafts 410.

| Method and path | Purpose |
|---|---|
| POST /api/analyze | Raw PNG or JPEG bytes. Returns a server-generated record, view descriptions, feature labels and PNG data URLs. |
| POST /api/checklist | Optional age, years_since_menarche, reproductive_age, cycle_irregular, hyperandrogenism and professional_pcom. Answers may be null. |
| POST /api/live/{id}/save or /pdf | JSON options consent and clinical. The server uses its own score and evaluates any supplied checklist. |
| DELETE /api/live/{id} | Release the draft. |
| GET /api/history | Saved summaries. Filtering and sorting happen locally. |
| GET /api/history/{id} or /api/history/{id}/pdf | Stored assessment or PDF. No new predictions. |
| DELETE /api/history/{id} or /api/history | Delete one or explicitly confirm all via the confirm query parameter. |
| POST /api/compare or /api/compare/pdf | Two IDs named first and second, and source history or live. |
| GET /api/research | Aggregated per-image experiments and calibration bins from versioned CSVs. |

### Design

Brand.tsx uses the supplied woman-and-wings SVG with custom lettering, switching to the standalone mark at 380 px or narrower. The web assets live in frontend/public/brand. ReportLab uses the packaged transparent print PNG in ovanet/assets. DM Sans carries headings and body text. IBM Plex Mono labels measurements and stages.

| Role | Color |
|---|---|
| Ocean, Lagoon, panel, selected | #031E29, #052631, #082F3B, #0B3D48 |
| Viewer | #020C11 |
| Turquoise and lime | #4DE8DC, #D4FF78 |
| Frost, mist, secondary text | #F3FFFD, #BCDBDF, #8DB3BA |

The 200 KB synthetic texture contains procedural speckle and dark regions. Three SVG planes share image coordinates and move under CSS perspective. A single animation clock drives the source reveal, radial beam, sequential rings, connections, depth separation and recombination. The wave field uses CSS. Pause, reduced motion, hidden tabs and offscreen handling limit work. The illustration requires no WebGL. Unsupported perspective or observers fall back to the synthetic texture. Uploaded images remain still. This is a 2D processing illustration, never a reconstruction of anatomy.

## Evidence and verification

The [internal benchmark](PHASE_4_5.md) had 166 matches, 16 errors and 105 moderate scores among 287 distinct test images. The decisive subset covered 182 images. Acquisition shortcuts compromise interpretation. The [PCOSGen study](PHASE_4_6.md) addresses a different label. Ten recorded configurations can be compared on development or stress data. Missing precision stays undefined. Neither study establishes clinical or patient-independent accuracy.

Run the following from the repository root after building. The browser check requires local Microsoft Edge. Install test extras only if missing.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pip install --target .venv/browser-test playwright==1.66.0
.\.venv\Scripts\python.exe -m pytest -q --tb=short
.\.venv\Scripts\python.exe scripts/check_web.py
```

119 Python tests passed in 41.65 seconds, including direct pipeline parity for two synthetic uploads. ESLint, TypeScript and the production build passed. Edge with WebGL disabled passed the browser workflow with temporary SQLite and synthetic images. The script writes review screenshots to ignored .local/phase5. Reviewed desktop and phone layouts, animation stages, marker alignment, upload errors, moderate output, checklist, comparison, history, icons and research. Width checks used 360, 390, 820, 1366 and 1920 pixels.

A random noise fixture received a HIGH score. Input checks cannot establish ovarian anatomy or authenticity. No new accuracy study was performed. Physical phone, other browser engines, assistive technology and sustained performance on the target laptop still require review. Keep any future public portfolio demo isolated from medical uploads and private history.
