# OvaNet AI | Start here

**First goal:** Run the website on your Windows computer, upload the included practice image and download a PDF. You do not need a GPU, the raw datasets, a cloud account or any model training. The trained files are already in `weights/`.

**What to expect:** A dark teal homepage with an animated scan. The practice image should give **42.07 / 100, MODERATE**. This is a software check using a synthetic image. It says nothing about a person's health.

## 1. Run the website

### Get the project

You need access to the team's GitHub repository, Git, **64-bit Python 3.11** and **Node.js with npm**. We tested Python 3.11.9 and Node.js 26.14.0 on Windows. Open PowerShell in the folder where you want the project to live. Run these lines one at a time. If a command fails, stop and see the help table at the end.

```powershell
git clone --branch dev --single-branch https://github.com/TwoMuchCode/ovanet-ai.git
Set-Location ovanet-ai
git branch --show-current
```

The last line should print `dev`. If you already have the project, **skip the clone**. Open PowerShell in your existing `ovanet-ai` folder, run `git status -sb` and confirm you are on `dev`. If the tree is clean, run `git pull --ff-only origin dev`. If you have edits, keep them safe and coordinate with the team before updating.

### Set up once

You are in the right folder if you can see `requirements.txt`, `frontend` and `ovanet` together. The first three commands should each print a version. Confirm Python says 3.11 before continuing. The downloads need internet access.

```powershell
python --version
node --version
npm.cmd --version
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
```

This gives OvaNet its own Python environment and builds the browser interface. You can use one terminal. No separate frontend server is needed.

### Start every time

From the `ovanet-ai` folder, run this one command and leave the window open.

```powershell
.\.venv\Scripts\python.exe -m uvicorn ovanet.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Wait for **Application startup complete**, then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in Edge or Chrome. That address works on your own computer while the server is running. Press **Ctrl+C** in PowerShell to stop. The website has no public deployment.

### The result in one glance

| Question | Short answer |
| --- | --- |
| What did we build? | A website that shows how an experimental model scores ovarian ultrasound images. |
| What runs on the website? | Fusion V2 combines five image-texture measurements and eight measurements of the layout of possible follicles. |
| How well did it work? | 166 matches, 16 errors and 105 inconclusive results on 287 internal test images. The 91.2% agreement figure covers only the 182 decisive results. |
| Can we trust it for diagnosis? | No. On another dataset, 34 of 41 scans labelled Normal scored HIGH. Keep it for research and education. |

## 2. Try a complete example

1. Click **Analyze**, then **Choose image**. In the project folder, open `docs\start-here\synthetic-demo.png`. [Preview the practice file](synthetic-demo.png). It is a computer-generated test fixture with no patient data.
2. Click **Analyze scan**. On **Scan review**, look for the results below. Your reference number and time will differ.
3. Switch between **Original**, **Enhanced**, **Region**, **Candidates**, **Graph** and **Scoring**. Move the opacity slider to see what is underneath the markings. Try **Outlines** for experimental boundaries.
4. Open **Explain the score** to see which measurements raised or lowered the result. Open **Checklist** to see the separate history questions. Use fictional answers for this demo.
5. Choose **Save or export**, then **Download PDF**. Open the PDF and compare its score to the page. You can do this without saving a history record.
6. Optional: choose **Save assessment**, then **Open history**. Only saved records appear there. Images and checklist answers have separate options. **Compare** lets you review a second upload. In **History**, select two saved records to compare them.

| What we saw using this exact PNG | How to read it |
| --- | --- |
| Quality check passed | The file passed basic checks. It is synthetic, so this also shows why the checks cannot verify anatomy. |
| 42.07 / 100, MODERATE | The model could not give a decisive answer. This does **not** mean a 42.07% chance of PCOS. |
| 5 viewer spots and 31 scoring candidates | Two detector versions use different rules. Neither number is a verified follicle count. |

**Privacy:** Use the practice file first. Keep the app on your own computer. Saved history is shared and unencrypted. A live PDF includes images even if you leave image storage off. Do not upload identifiable scans or share private reports.

## 3. What did we build?

OvaNet is a research project that asks **which image patterns influenced the model's score, and can we trust them on different scans?** You can inspect each visual layer, question the score, and review study results in **Research Lab**. OvaNet cannot diagnose or rule out PCOS.

| Step | What the algorithm does in plain English |
| --- | --- |
| Screen the upload | Checks file format, size and image detail. Rejects many blank, noisy or very smooth images. Unrelated scans can still pass. |
| Prepare the image | OpenCV resizes a grayscale copy to 256 by 256 pixels. A bilateral filter reduces noise while keeping edges. CLAHE improves local contrast so details are easier to see. The estimated scan area is not a traced ovary. |
| Find candidates | Image-processing rules look for dark regions that might be follicles. The viewer filters them more strictly. The score still uses the original detector because those are the measurements the model learned from. |
| Measure texture | **Radiomics** turns pixels into five numbers describing brightness, variation, randomness, contrast and how similar neighboring pixels are. |
| Measure layout | A **spatial graph** treats spots as points and connects nearby ones. Eight numbers describe their count, spacing, connections, size and arrangement. |
| Calculate the score | **Fusion V2** combines all 13 measurements. It puts them on comparable scales, then uses **logistic regression**, a model that learned a weight for each measurement. A fitted curve adjusts the output before it is displayed on a 0-100 scale. |
| Interpret and review | LOW and HIGH indicate resemblance to the original training groups. MODERATE is inconclusive. The checklist uses separate rules and never changes the image score. |

The model learned folder labels called `infected` and `notinfected`. These are the dataset creator's names. They do not verify an infection, visible ovarian appearance or a clinical diagnosis.

**How the website fits together:** React and TypeScript draw the interface. FastAPI takes the upload to Python. OpenCV and scikit-learn process and score it. SQLite stores records you choose to save. ReportLab makes the PDFs. The older Streamlit interface is an optional fallback.

## 4. How accurate is it?

**There is no verified overall clinical accuracy.** Here is the result we can defend for the active model on the original internal test.

| Out of 287 distinct test images | Count |
| --- | ---: |
| Decisive and matched the folder label | 166 |
| Decisive and disagreed | 16 |
| MODERATE, left inconclusive | 105 |

The model gave a decisive answer on **182 / 287 images (63.4% coverage)**. Among those answers, **166 / 182 matched (91.2% agreement)**. Across the entire test, 166 / 287, or 57.8%, received a decisive matching answer. The 105 inconclusive images are a separate group.

Among decisive answers, the model matched all 136 positive-folder images, but only 30 of 46 negative-folder images. That is **100% sensitivity and 65.2% specificity** against those folder labels. The 16 errors were all HIGH scores for negative-folder images.

**Why this matters:** On a separate hospital dataset, **34 of 41 images labelled Normal scored HIGH**. The hospital categories are different, so we cannot average the two tests. A separate experiment also found that image size, brightness and contrast alone could predict the original folders unusually well. The model may be picking up how the scans were produced.

**Follicle detection has its own test.** On 15 previously used development scans, the optional outlines matched only 16 of 35 marked regions at the study's overlap threshold. The markings lacked verified expert sign-off. Do not use image classification agreement as a measure of outline accuracy.

## 5. Which datasets did we use?

The earlier multi-source audit counted **8,048 distinct files** after removing exact duplicates. That was before the separate 301-entry hospital study. Related frames can come from the same person. The rows below overlap and should not be added together.

| Source | What we used it for |
| --- | --- |
| Original Kaggle ultrasound dataset | Active model. 1,921 distinct images split into 1,345 for learning, 289 for checking choices and 287 for internal testing. |
| PCOSGen | 4,668 entries. Experiments used 396 selected images in 172 similarity groups. 72 were labelled visible and 324 not visible. Only 11 groups contained positive examples. |
| PCOS-XAI | 11,784 entries, 3,996 distinct files. Many duplicate or rotated images and overlap with Kaggle limited its usefulness. |
| Telkom University | All 54 images had close matches in PCOSGen. We did not count them as an independent test. |
| UDDMD | 804 supported hospital images used for input checks. Uncertain anatomy and image labels kept them out of supervised training. |
| Fatemieh Hospital | Separate check on 301 entries, 299 distinct files. Source labels were 41 Normal, 116 PCO and 144 Dominant Follicle. |

**Other models we tried:** Random forests combine many decision trees. An SVM learns a boundary between groups. ResNet18 and EfficientNet-B0 are neural networks that reuse patterns learned from other images. We tested these alternatives on experimental data. None provided enough reliable evidence to replace Fusion V2. The live app uses the 13-measurement model above.

Raw collections, personal history and the portfolio movie are local files and do not come with a GitHub clone. You do not need them for this walkthrough.

## 6. If something goes wrong

| Problem | Try this |
| --- | --- |
| GitHub says repository not found | Sign in with the GitHub account invited to the team repository and confirm access. |
| Python or npm is missing | Install 64-bit Python 3.11 and Node.js with npm, reopen PowerShell and check the versions again. |
| Cannot find requirements.txt or the Python module | Return to the folder containing this project's README. Use the full `.venv` command above. |
| Page does not open or returns 404 | Check that the build finished, stop the server, rebuild the frontend and restart the server. |
| Port 8000 is busy | Change the launch command to `--port 8001` and open `http://127.0.0.1:8001`. |
| The practice result differs | Check you are on `dev` and used the exact PNG rather than a screenshot. Confirm the four Fusion V2 files are present in `weights/`. |

**Further reading:** [Dataset audit and internal results](../PHASE_4_5.md) | [Alternative models](../PHASE_4_6.md) | [Hospital test and outlines](../PHASE_5_3_FOLLOWUP.md) | [Setup and software checks](../PHASE_6.md)

**One sentence for a presentation:** We built a tool that shows how an ultrasound image becomes a score, then tested where that score becomes unreliable.
