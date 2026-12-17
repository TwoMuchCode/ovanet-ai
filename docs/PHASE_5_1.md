# Phase 5.1 quality audit

Tested the local production build in headless Microsoft Edge using two disposable SQLite databases and synthetic inputs. No patient scans, saved user assessments, model updates or clinical evaluation were involved.

## Findings

| Priority | Finding | Action |
|---|---|---|
| High | The existing input gate still scored random noise HIGH. Blank, gradient, corrupt and wrong-format controls were rejected. | Keep research limitations visible. Improve the gate in a separately evaluated reliability phase. |
| Medium | After opening Focus Mode on the original view, two Tab presses reached hidden controls. Escape then failed. | Fixed keyboard cycling and restored focus on Escape. Tested 16 forward and 16 reverse tabs on the graph view. |
| Review | Headless rendering varied across runs. | Measure on the target laptop before changing the animation. |

## Checks

The expanded browser checks passed for automatic animation, registration, pause, reduced motion, fallback, mobile navigation, file removal, invalid input, both synthetic analyses, six viewer layers, keyboard pan, zoom, fit, opacity, split, fullscreen, Focus Mode, clinical eligibility reset, explicit checklist inclusion, opt-in image storage, PDF downloads, live and historical comparison, missing evidence, history search, sort, date and band filters, deletion safeguards and research controls.

Reviewed captured sweep, separated planes, upload, moderate result, history and research screens. Width checks cover selected states from 360 to 1920 CSS pixels. Real touch devices, screen readers, other browser engines and exhaustive button combinations remain unverified.

Two local runs with WebGL disabled measured navigation load events at 278 and 280 ms. The first synthetic scan took 2.49 seconds to reach review in each run. The second took 0.26 and 0.27 seconds. Different fixtures and warm-up can both affect these times. Over two seconds the browser scheduled 16.4 and 50.4 animation callbacks per second. These are scheduling observations, not displayed frame rates. After forced garbage collection the JavaScript heap measured 1.7 and 1.9 MiB on Overview and 4.6 MiB on Research Lab. Different screens prevent a leak conclusion. These figures exclude browser graphics and server memory.

## Repeat

Follow [the local setup](PHASE_5.md). Run these from the repository root.

```powershell
Set-Location frontend
npm.cmd run lint
npm.cmd run build
Set-Location ..
.\.venv\Scripts\python.exe scripts/check_web.py
.\.venv\Scripts\python.exe -m pytest -q --tb=line
```

The script starts its own loopback servers and writes screenshots under the ignored .local/phase5 directory. Keep the deletion checks on disposable databases.
