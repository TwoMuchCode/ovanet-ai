# Phase 6 | Local release review

## Decision

The offline showcase is staged for owner review at `.local/showcase/index.html`. It contains the film, poster, captions, credits and transcript. Open that file in Edge. No server is required. Only that single reviewed file is a candidate for static hosting. It is about 49 MB, so check the proposed host's single-file size limit and media policy first. No site has been published.

Keep the repository and live app private. The assessment database is shared and unencrypted, with no per-user authentication. Keep FastAPI on 127.0.0.1 with one worker. Do not expose Streamlit, the development server, the API, or the repository through a public network or tunnel. The [hospital findings](PHASE_5_3_FOLLOWUP.md) still apply. Phase 6 changed no model, scores or stored assessments.

## Windows verification

On the development Windows machine, exported committed dev files into an ignored directory, created a fresh Python 3.11.9 virtual environment and ran the runtime install from requirements.txt. The py launcher did not detect Python here. Use python after confirming its version. The README uses that command. Network restrictions initially blocked pip, then installation succeeded with network access. pip check reported no broken requirements.

Ran npm ci using Node 26.14.0 and npm 11.21.3. Lint and production build passed. npm reported a deprecated ESLint 9 and an esbuild installation-script notice. No blanket script approval or dependency upgrade was applied. The clean build used the lockfile. Updated the clean copy with the Phase 6 source changes and reran the build and both Edge workflows against that runtime. Playwright was supplied separately by the existing browser test tools. Each server used a disposable SQLite file and synthetic images. This tests an isolated installation on the same PC, not a fresh OS or another machine.

The development test environment passed 143 Python tests in 39.20 seconds. The browser workflows covered animation, file rejection, analysis, graph and outlines, checklist, PDFs, comparisons and local history. The API now sets the same private response headers on early origin and size rejections. Tests also verify the server does not expose the private database, environment files, model files, Git configuration or processed manifest through the static mount.

## Accessibility

Added native top-level headings on all main pages and a group role for the keyboard-operated viewer. Tested the home, upload, scan review, checklist, history and research screens at 320 and 1366 CSS pixels using Edge and axe-core 4.10.3. No automated violations or horizontal overflow in these 12 states. Axe referred gradient backgrounds for manual inspection. A separate screenshot-based check measured the bright end of the background under the relevant text. Reducing decorative dot opacity improved the lowest sample from 2.88 to 5.4. This sample is specific to the rendered states with reduced motion. It does not certify accessibility.

The staged film page passed offline playback, captions, transcript, network isolation and simulated touch checks in Edge. The player was checked at 360 and 1366 pixels. Visual checks included desktop and mobile screenshots.

## Privacy review

The dev index and paths seen in reachable dev history include 15 reference JPEGs, 15 dataset JSON files, eight dataset CSVs and seven serialized model files. Other tables, notebooks, artwork and historical content also need review before any source publication. The original Kaggle redistribution permission remains unresolved. No reference images were removed or uploaded.

The local checker reports counts only. It reads historical blobs up to 8 MB for selected private-key headers, GitHub token and AWS key patterns. No hits or oversized blobs were reported in this run. This limited check cannot clear image overlays, patient identities, credentials in other formats, data licenses or third-party rights. Review rights and private content separately. Do not treat .gitignore as retroactive.

The staging command requires the exact reviewed page digest. It refuses other contents in its destination. A new film needs editorial and privacy review before changing the digest. Never copy the entire .local directory. The static page does not run the medical application.

## Repeat the checks

Run from the repository root after [setup](../README.md) and installation of the [browser test tools](PHASE_5.md). Keep the existing [film files](PORTFOLIO.md) for the staging checks.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q --tb=line
Set-Location frontend
npm.cmd run lint
npm.cmd run build
Set-Location ..
npm.cmd install --prefix .local/a11y --ignore-scripts --no-audit --no-fund axe-core@4.10.3
.\.venv\Scripts\python.exe scripts/check_accessibility.py
.\.venv\Scripts\python.exe scripts/check_web.py
.\.venv\Scripts\python.exe scripts/release_check.py --stage
.\.venv\Scripts\python.exe -m scripts.portfolio.check_portfolio --staged
```

## Remaining checks before distribution

- Transfer only the reviewed page to a physical phone using a local method. Open it in the intended browser, start playback, turn on captions, rotate the phone, seek through the film, and expand the transcript and credits. Check readability and sound. No physical mobile device was available to this session.
- Test keyboard and screen-reader output with Narrator or VoiceOver. Verify focus, chart descriptions, form errors and media controls. Other browser engines remain unverified.
- Confirm owner approval, rights and hosting constraints before publication. No pushes or hosting changes were performed.
