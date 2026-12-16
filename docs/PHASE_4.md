# Phase 4 | Local research assessments

## Design and privacy

Run from the repository root. The Streamlit project configuration binds to 127.0.0.1. History is for one trusted local user. All browser sessions share the same database. No accounts, encryption, access controls or regulatory compliance are provided. Never expose this app publicly. Use synthetic or de-identified material. Burned-in text can identify people even if a record has an anonymous reference.

The app creates an empty database when history first opens. Only Save Assessment writes an assessment. A new upload creates a UUID, short reference and UTC timestamp. Reruns reuse that identity. A duplicate ID cannot overwrite a saved record. Checklist changes reset inclusion. After saving, only the live export can change. Re-upload to save a new assessment.

- app/ovanet_ui/history.py handles user choices, filters, downloads and confirmations.
- ovanet/assessment.py freezes model and detector versions, preprocessing, quality, warnings, limitations, score, band, ordered inputs, signed terms, family summaries and viewer measurements. The optional checklist includes evaluated responses and review guidance. It never enters scoring.
- ovanet/history.py stores searchable columns and a JSON snapshot in assessments. Optional PNGs live in images keyed by UUID and view. Parameterized statements, foreign keys and transactions keep saves and deletions together. Schema version 1 uses PRAGMA user_version and a snapshot version. Unknown versions are rejected. Future format changes need explicit migration.
- The default path is .local/assessments.sqlite3 relative to the repository. OVANET_HISTORY_DB can point to a separate local file for testing. Keep a private backup before migrations. If storage fails, check space and permissions. The live PDF remains available.
- ovanet/report.py renders from the snapshot in memory. Live PDFs include five views regardless of storage consent. Historical exports cannot reconstruct missing images. Deletion cascades to stored images. There are no server-side report files for saved records. Deletion does not clear active uploads, downloaded files, other open sessions or backups and cannot guarantee forensic erasure.

## Manual walkthrough

1. From the repository root run the commands below in PowerShell for an isolated demo. Keep using the same terminal for restart checks.

```powershell
$env:OVANET_HISTORY_DB = Join-Path $env:TEMP ("ovanet-demo-" + [guid]::NewGuid() + ".sqlite3")
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

2. Open http://127.0.0.1:8501 and upload a permitted PNG or JPEG. Check all five views. In Assessment History download the live PDF. Check the reference, model, score, quality, detector counts, signed bars and limitations. History should remain empty.
3. Leave both optional selections off. Save once and note the reference. Rerun by changing a checklist answer. Expect one unchanged record. Open the record and download its saved PDF. Check that it explains missing images and omits the checklist.
4. Upload another scan. Evaluate the independent checklist with known and unknown answers. Select checklist inclusion and consent to image storage. Save. Change a response and verify the saved copy retains the earlier answers.
5. Stop with Ctrl+C and rerun the launch command. Search by part of a reference, check inclusive UTC dates, model and band filters, switch sort order, then clear filters. Open the second record and check the saved images, measurements and checklist.
6. Compare with the first record. Review the versions and B minus A values. Download the comparison PDF. For two illustrated columns, save a third upload with image consent and compare the two illustrated records. Anonymous records may represent different people. Differences do not demonstrate clinical change. Incompatible schema, model, preprocessing, detectors or feature order suppress all differences.
7. In this isolated demo only, confirm one reference and click Delete assessment. Verify it disappears. Expand Delete all local assessments. Verify the button stays disabled until you type DELETE ALL and submit the field. Click Delete all assessments. Check empty history after restart. Clear the demo override with Remove-Item Env:OVANET_HISTORY_DB after stopping the server.

## Verification on Windows

- Full suite via `.venv\Scripts\python -m pytest -q --tb=line` passed 100 tests in 61.90 seconds. A separate Python process also reopened a temporary database and regenerated a PDF.
- Headless Microsoft Edge with Playwright used two synthetic uploads and a temporary database. Checked live PDF downloads, explicit saves, checklist and image opt-in, reload, saved PDF, comparison PDF, single deletion, disabled bulk deletion before confirmation, confirmed bulk deletion and invalid upload handling. Initial automation timed out during startup and a rerender. Waiting for the controls and the completed deletion resolved both. Windows logged a connection reset on reload. The new connection completed the workflow.
- Run `.venv\Scripts\python -m scripts.sample_reports` for synthetic examples under .local/samples. Reviewed all 15 rendered pages across short (2), full (4), comparison (3) and long (6). Reduced table padding to remove a one-row spill. No visible clipping or blank pages in the reviewed samples. Synthetic noise exercises layout only.
- No training, dataset changes or clinical validation. Phase 5 should focus on navigation, small screens, accessible controls and clearer separation of live and saved records.
