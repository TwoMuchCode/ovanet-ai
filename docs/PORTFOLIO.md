# OvaNet | Portfolio and interview guide

**Category** &nbsp; Applied machine learning, computer vision and full-stack engineering. Built by Team TwoMuchCode. Credit the team and describe your own contributions accurately.

## Behind the Score | Short film

Open `.local/portfolio/OvaNet.html` locally or play `Behind-the-Score.mp4` in the same folder. The film runs 2 minutes 54 seconds with AI narration, original music and English captions. The page has a transcript and credits. The previous 46-second narrated presentation is preserved in `OvaNet-Walkthrough.html`. Keep the film and the original recordings separate. The walkthrough export commands below replace OvaNet.html, so back up the current film page before running those commands.

The opening and closing use the [same hospital comparison](PHASE_5_3_FOLLOWUP.md). The grayscale incident and internal counts come from [Phase 4.5](PHASE_4_5.md). The metadata experiment comes from [the acquisition audit](DECISIONS.md). The app demonstration uses a synthetic fixture. The research plots use aggregate results. The photographs do not show the study site or a study participant.

**Photographs from Wikimedia Commons**

- [Ultrasound (1)](https://commons.wikimedia.org/wiki/File:Ultrasound_(1).jpg), Linda Bartlett, National Cancer Institute, public domain. Save the original as `.local/film/room.jpg`. SHA256 `ba5bc13357d26dfda4b5969f1fadcfb21503adc73452085acb70d4a78fc33a1a`.
- [Hospital hallway in Lagos](https://commons.wikimedia.org/wiki/File:Hospital_hallway_in_Lagos.jpg), Beendy234, CC0. Save as `.local/film/hall.jpg`. SHA256 `6e86ca5533f5c37b2702e0e2a3d7d60eee01b147d176433d204f03fcd92ef614`.

**Rebuild only when needed**

Use the Windows environment described below, including SciPy, Kokoro, Playwright, FFmpeg and a local frontend build. Retain the original silent demo OvaNet.mp4 and its previews/export.jpg for the animated title and report shot. If rebuilding them, use the same synthetic inputs and review the cut. Review the score, count, terms and crop positions after any product change. The cue timing and editorial graphics assume this specific synthetic fixture and the recorded Fusion V2 version.

```powershell
.\.venv\Scripts\python.exe -m scripts.portfolio.film_capture
.\.venv\Scripts\python.exe -m scripts.portfolio.film_voice
.\.venv\Scripts\python.exe -m scripts.portfolio.film_sound
.\.venv\Scripts\python.exe -m scripts.portfolio.film_edit --preview
.\.venv\Scripts\python.exe -m scripts.portfolio.film_edit
.\.venv\Scripts\python.exe -m scripts.portfolio.check_film
```

Review the MP4, poster, transcript and logo, then substitute the printed digest for REVIEWED_SHA256. The exporter only embeds the movie, poster, WebVTT captions and logo. The browser test verifies playback offline. Captions can be enabled from the player menu.

```powershell
.\.venv\Scripts\python.exe -m scripts.portfolio.film_export REVIEWED_SHA256
.\.venv\Scripts\python.exe -m scripts.portfolio.check_portfolio
```

## A 30-second introduction

> We built a local web app to investigate ovarian ultrasound image patterns. You can compare the original frame with candidate markers and a spatial graph, then inspect the features behind an experimental score. The most important result came from testing it on a different source. The model frequently scored Normal scans HIGH, so we kept the limitations visible and the application restricted to research.

## Architecture

```mermaid
flowchart TD
  UI["React and TypeScript viewer"] --> API["FastAPI on loopback"]
  API --> Q{"File and quality checks"}
  Q -->|Fail| RE["Explain rejection"]
  Q -->|Pass| P["Image preparation"]
  P --> V["Viewer candidates, graph and outlines"]
  P --> L["Legacy scoring detector"]
  L --> F["Five texture and eight spatial inputs"]
  F --> M["Fusion V2 and signed contributions"]
  V --> R["Scan review"]
  M --> R
  C["Separate checklist"] -->|Optional inclusion| E["Save or export"]
  R --> E
  E -->|Explicit save| DB["SQLite history"]
  E --> PDF["Live PDF with images"]
  DB --> H["Compare snapshots and export reports"]
```

### How the demonstration stays separate

```mermaid
flowchart LR
  S["Synthetic fixture"] --> B["Temporary local server"]
  B --> T["Disposable SQLite"]
  B --> V["Captioned video"]
  V --> A["Visual review and SHA256 check"]
  A --> X["Offline HTML"]
  P["Synthetic cover and logo"] --> X
```

The offline file contains no inference endpoint or upload form. It plays the recorded workflow. Keep the local research app on the development machine.

## Resume wording

Choose the lines that match your contribution. Update the test count if it changes.

- Co-developed a React and FastAPI ultrasound research workspace with interactive image overlays, feature explanations, SQLite assessment history and PDF comparisons.
- Evaluated an experimental classifier across 287 internal test images and a separate 301-image hospital dataset, documenting inconclusive results and sensitivity to acquisition conditions.
- Automated synthetic browser workflows with Playwright and isolated SQLite databases to check upload validation, model output, reporting and history without modifying user records.

## Questions to prepare for

**What was the accuracy?** On the original internal test, 166 of 182 decisive outputs matched folder labels. The other 105 of 287 were moderate. That gives 91.2% agreement at 63.4% decisive coverage. The result cannot establish clinical accuracy. In a separate [hospital evaluation](PHASE_5_3_FOLLOWUP.md), 34 of 41 Normal scans scored HIGH.

**Why keep two detection views?** The trained weights depend on a specific detector and feature order. We retained that path and exposed the newer viewer overlays separately. Changing the inputs would require new training and validation.

**Why keep the checklist separate?** The image and clinical records lack verified pairing for supervised fusion. Feeding responses into the image score would make it harder to interpret.

**Why avoid deploying the API publicly?** Local records share a database and stored history is unencrypted. A public service would need user isolation, authorization, secure retention and a separate privacy review. The offline file demonstrates the workflow without accepting uploads.

**What would you improve next?** Reserve unseen patients from multiple scanners, obtain expert image labels and outlines, evaluate rejection and coverage, and compare against acquisition-only baselines before choosing a replacement.

## Build the presentation locally

Use Windows, Edge, Segoe UI, the [built frontend and project Python environment](../README.md). These optional tools stay under the ignored virtual environment. The recorder uses the same temporary server harness as the browser tests. Rebuilding replaces generated copies under `.local/portfolio`. Keep approved copies separately before recording again.

```powershell
.\.venv\Scripts\python.exe -m pip install --target .venv/browser-test playwright==1.66.0 imageio-ffmpeg==0.6.0
.\.venv\Scripts\python.exe -m scripts.portfolio.portfolio_demo
Get-FileHash .local/portfolio/OvaNet.mp4
```

Watch the MP4 through the end before approving its hash. Verify that all frames are synthetic, labels are readable and no private data appears. Check the tracked synthetic cover and logo too. The hash detects subsequent changes to the video. It cannot review the content.

```powershell
.\.venv\Scripts\python.exe -m scripts.portfolio.portfolio_export REVIEWED_SHA256
.\.venv\Scripts\python.exe -m scripts.portfolio.check_portfolio
```

Replace `REVIEWED_SHA256` with the reviewed file's 64 hexadecimal characters. Open `.local/portfolio/OvaNet.html` directly in Edge. The exported file is self-contained. For a static host, stage only this file as `index.html` after owner approval and verify that playback works with the host's content policy. Never serve the project root or the whole `.local` folder.

## Release boundaries

The current Git tree already includes 15 reference JPEGs under `data/gold_test_annotations/images`. Review rights, identifying overlays, processed data, model permissions and Git history before changing repository visibility. A synthetic showcase does not clear the repository for publication. Check the presentation on a physical phone and other browser engines before distributing. No publication or upload is part of this phase.

## Optional AI narration

Open .local/portfolio/OvaNet.html to play the narrated edition. The standalone video is OvaNet-Narrated.mp4. OvaNet.mp4 remains silent.

The 11 cues in scripts/portfolio/narrate_demo.py match the original 697-frame recording. A new recording requires reviewing the timing and updating the source hash. Keep imageio-ffmpeg in .venv/browser-test as above. Install kokoro-onnx==0.5.0 into .venv/voice with pip --target and onnxruntime==1.20.1 into .venv/voice-runtime with --no-deps. Download voices-v1.0.bin and kokoro-v1.0.int8.onnx from the [Kokoro ONNX release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into .local/voice. Speech uses af_heart locally. Review narration and pronunciation before distribution.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.portfolio.narrate_demo
Get-FileHash .local/portfolio/OvaNet-Narrated.mp4
.\.venv\Scripts\python.exe -m scripts.portfolio.portfolio_export REVIEWED_SHA256 --narrated
.\.venv\Scripts\python.exe -m scripts.portfolio.check_portfolio
~~~
