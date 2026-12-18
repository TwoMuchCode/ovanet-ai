# Phase 5.4 | Reviewing a scan

## Run locally

With the existing dependencies installed, run these commands from the repository root in PowerShell.

```powershell
Set-Location frontend
npm.cmd run build
Set-Location ..
.venv\Scripts\python -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and refresh if an older tab is open.

## Walkthrough

1. On Overview, scroll to Inside a scan. Switch between Scan, Markers and Connections. Adjust the overlay to check what is underneath. This illustration is synthetic and separate from live inference. The automatic animation above still supports pause and reduced motion.
2. Open Analyze. Choose one de-identified PNG or JPEG and verify its preview, size and dimensions. Dropping several files together clears the selection so a previous scan cannot be submitted by mistake.
3. Run analysis. Switch viewer layers and compare the overlay against the image with the percentage sliders. Choose Score to jump to the experimental result. Use Checklist or Compare to open the matching panel. These controls also move keyboard focus.
4. Choose Save or export. Review the image and checklist options before saving. History is local, shared and unencrypted. Use only permitted de-identified examples. A live PDF contains images.
5. In History, select two records. Change a filter and verify that A and B remain visible in selection order. Remove an individual selection or reset filters without clearing the pair. Compare the records.

## Verification

ESLint, TypeScript and Vite production build passed. Both Edge workflows in scripts/check_web.py passed with synthetic inputs and disposable history databases. Tests included the layer explorer, keyboard focus, multiple-file rejection, the live viewer, checklist, comparisons, PDF downloads, filtering and deletion. Desktop and phone screenshots were inspected. The Python suite passed 134 tests in 44.87 seconds.

These checks used browser viewport emulation. Physical phones, Safari and Firefox remain unverified. No change to Fusion V2, training data, scoring or clinical rules. The limitations in [Phase 5.3](PHASE_5_3_FOLLOWUP.md) still apply.
