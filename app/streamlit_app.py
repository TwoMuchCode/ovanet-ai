"""
app/streamlit_app.py

OvaNet AI -- redesigned frontend. PRESENTATION ONLY: calls the same pipeline functions
as before (preprocess, analyze, evaluate_checklist, compare, generate_pdf_report) and
renders their real outputs. No model, contract or pipeline logic lives here.

Run:  streamlit run app/streamlit_app.py
"""

from hashlib import sha256
import numpy as np
import streamlit as st
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ovanet.visualization import draw_follicle_overlay, draw_graph_overlay
from ovanet.uploads import analyze_upload, UploadError, MAX_BYTES
from ovanet.checklist import evaluate_checklist, adult_context
from ovanet.longitudinal import compare as real_compare
from ovanet.report import generate_pdf_report
from ovanet.contracts import GRAPH_STAT_NAMES, ClinicalInput

from ovanet_ui.theme import CSS
from ovanet_ui import components as ui

st.set_page_config(page_title="OvaNet AI", layout="wide", page_icon="🩺", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
def _file_key(f):
    return sha256(f.getbuffer()).digest()


def _region_view(raw01, mask):
    """Tint the existing ovary mask over the preprocessed image (display only)."""
    g = np.clip(raw01 * 255.0, 0, 255).astype(np.float32)
    rgb = np.stack([g, g, g], axis=-1)
    m = np.asarray(mask) > 0
    tint = np.array([139, 92, 246], dtype=np.float32)
    rgb[m] = rgb[m] * 0.62 + tint * 0.38
    return rgb.astype(np.uint8)


def _reset_history():
    for key in ("age", "years", "stage", "cycle", "androgen", "pcom", "_checklist", "_history_input"):
        st.session_state.pop(key, None)


def _reset_scan():
    st.session_state.pop("_cache", None)
    _reset_history()


def _run(f, tl_slot=None):
    # Cache only successful results. Never fall back to a previous image.
    if f.size > MAX_BYTES:
        raise UploadError("File exceeds 10 MiB. Export a smaller scan.")
    cache = st.session_state.setdefault("_cache", {})
    key = _file_key(f)
    if key not in cache:
        if tl_slot is not None:
            with tl_slot.container():
                ui.timeline("running")
        scan = analyze_upload(f.getvalue())
        if len(cache) >= 3:
            cache.pop(next(iter(cache)))
        cache[key] = scan
    return cache[key]


ui.nav()
ui.hero()
st.caption("Legacy Fusion V2 uses historical detector 8eaa328. Its score is an experimental "
           "image output and has no established clinical probability interpretation.")
ui.how_it_works()
ui.section("Analysis workspace", "Ultrasound analysis workspace",
           "Use a de-identified grayscale ovarian ultrasound. Quality checks cannot confirm "
           "that an image is an ultrasound or identify the anatomy.", anchor="analysis")

with st.container(key="glass_workspace"):
    ui.workflow_strip()
    uploaded = st.file_uploader("Upload ovarian ultrasound", type=["png", "jpg", "jpeg"], key="single", on_change=_reset_scan)
    st.caption("Single PNG or JPEG up to 10 MiB and 12 megapixels. Each side must be 128 to 8192 pixels. Changing the upload clears the checklist.")
    tl_slot = st.empty()
    scan = None
    if uploaded is not None:
        try:
            scan = _run(uploaded, tl_slot)
        except UploadError as exc:
            tl_slot.error(str(exc))
        except Exception:
            tl_slot.error("Analysis failed. Check the local Fusion V2 files and retry. No score was generated.")
        if scan is not None:
            with tl_slot.container():
                ui.timeline("done", scan.result.timings["total_s"])
    else:
        ui.timeline("idle")

if scan is not None:
    result, prep, view = scan.result, scan.prep, scan.candidates
    count = len(view.follicles)
    for message in result.warnings:
        st.warning(message)
    st.caption("Viewer detector e9d9555 marks experimental candidates. These overlays do not supply "
               "the historical model inputs. Neither detector verifies anatomical follicles.")
    with st.container(key="viewer_main"):
        tabs = st.tabs(["Original", "Enhanced", "Scan Region", "Follicle Candidates", "Spatial Graph"])
        with tabs[0]:
            st.image(scan.original, width="stretch")
        with tabs[1]:
            st.image(prep.enh, clamp=True, width="stretch")
            st.caption("Contrast-enhanced 256 x 256 image. Texture measurements use the unenhanced grayscale frame.")
        with tabs[2]:
            st.image(_region_view(prep.raw, view.ovary_mask), width="stretch")
            st.caption("Violet marks the estimated scan region. It does not trace an anatomical ovary boundary.")
        with tabs[3]:
            st.image(draw_follicle_overlay(prep.raw, view.follicles), width="stretch")
            st.caption(f"{count} candidate spots. Orange circles show equivalent areas. Numbers identify spots."
                       if count else "No candidate spots detected. This does not establish absence of follicles.")
        with tabs[4]:
            st.image(draw_graph_overlay(prep.raw, view.follicles, scan.graph), width="stretch")
            st.caption("Yellow points mark candidates. Thicker blue links carry larger proximity weights."
                       if count >= 3 else "At least three candidates are needed for graph connections.")
    ui.status_strip(prep.quality.ok, [], bool(view.ovary_mask.any()), count, scan.graph.n, len(scan.graph.edges))
    ui.section("Result", "Experimental model score")
    ui.risk_card(result.fusion.risk_score, result.fusion.band, result.fusion.model_version)
    st.write(f"The scoring detector used {result.graph.n} candidate spots. The viewer marked {count}. "
             "The historical detector uses different intensity and area thresholds and lacks the newer contrast filter.")
    try:
        pdf_bytes = generate_pdf_report(result, patient_label="Uploaded scan", display_count=count)
        st.download_button("Download PDF report", data=pdf_bytes, file_name="ovanet_report.pdf", mime="application/pdf")
    except Exception:
        st.error("The report could not be created for this image. Retry after checking ReportLab.")

    ui.section("Insights", "What shaped the score?", anchor="insights")
    st.write("Fusion V2 uses five texture measurements and eight spatial measurements. "
             "The table multiplies each standardized input by its average fitted coefficient. "
             "Positive and negative signs show direction in the underlying linear models. "
             "These terms are associations, not medical causes or changes in probability.")
    ui.radiomics_cards(result.radiomics)
    st.table([{"Scoring input": name.replace("graph_n_follicles", "candidate_count").replace("follicle", "candidate").replace("_", " "),
               "Value": f"{value:.5g}", "Signed term": f"{term:+.4f}"}
              for name, value, term in result.fusion.inputs])
    st.caption("Neighbor distances describe spacing relative to the scan radius. Degree counts connections. "
               "Clustering measures links between neighbors. Peripheral index describes distance from the scan center. "
               "Size CV compares area spread to mean area. Area fraction measures how much of the scan mask the spots cover.")
    if result.graph.n < 3:
        st.info("The scoring graph has fewer than three candidates. Its seven non-count inputs default to zero.")
    ui.attribution({k: v for k, v in result.fusion.family_attribution.items() if k not in ("cnn", "gnn")}, [])
    ui.section("Viewer only", "Experimental candidate measurements")
    st.caption("Measurements refer to the resized 256 x 256 image. There is no physical calibration.")
    ui.follicle_section(view.follicles, scan.graph.stats)
    if count >= 3:
        ui.graph_section(scan.graph, GRAPH_STAT_NAMES)
else:
    ui.section("Result", "Experimental model score")
    ui.empty("A usable scan is required for a score and report.")
    ui.section("Insights", "What shaped the score?", anchor="insights")
    ui.empty("Measurements will appear after a successful analysis.")


def answer(label, key):
    choice = st.selectbox(label, ["Unknown", "Yes", "No"], key=key)
    return {"Unknown": None, "Yes": True, "No": False}[choice]


ui.section("Clinical review", "Clinical Review Checklist",
           "Record history separately from image analysis. Leave uncertain information as Unknown.", anchor="checklist")
with st.container(key="glass_checklist"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age in completed years", min_value=1, max_value=120, value=None, key="age")
        years = st.number_input("Years since first period", min_value=0.0, max_value=100.0, value=None, step=0.5, key="years")
        stage = answer("In the reproductive years, before perimenopause?", "stage")
    with c2:
        cycle = answer("Irregular cycles reported?", "cycle")
        androgen = answer("Has a clinician identified clinical or biochemical androgen excess?", "androgen")
        pcom = None
        if adult_context(age, years, stage):
            pcom = answer("Did a qualified professional report polycystic ovarian morphology on ultrasound?", "pcom")
            st.caption("Use a professional report only. Never infer this answer from OvaNet.")
        else:
            st.caption("Adult ultrasound findings are excluded for adolescents and when eligibility is uncertain.")
    st.caption("Cycle timing varies after the first period. During year one, variability is common. "
               "From 1 to under 3 years, discuss cycles shorter than 21 or longer than 45 days. "
               "From 3 years to perimenopause, discuss cycles shorter than 21 or longer than 35 days, "
               "or fewer than eight per year. After year one, discuss any gap over 90 days. "
               "If periods have not started, leave timing unknown and seek review by age 15 "
               "or if more than three years have passed since breast development began.")
    clinical = ClinicalInput(age=age, years_since_menarche=years, reproductive_age=stage,
                             cycle_irregular=cycle, hyperandrogenism=androgen, professional_pcom=pcom)
    if st.session_state.get("_history_input") != clinical:
        st.session_state.pop("_checklist", None)
        st.session_state["_history_input"] = clinical
    if st.button("Evaluate checklist"):
        st.session_state["_checklist"] = evaluate_checklist(clinical)
    st.button("Clear checklist", on_click=_reset_history)
    if st.session_state.get("_checklist"):
        review = st.session_state["_checklist"]
        ui.checklist_cards(review)
        for note in review["notes"]:
            st.write(note)
    st.markdown("Seek professional review for absent periods or rapid changes in androgen-related symptoms. "
                "See the [2023 International PCOS Guideline](https://academic.oup.com/jcem/article/108/10/2447/7242360) "
                "and [adolescent guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC11899933/).")


# LONGITUDINAL COMPARISON
# =========================================================================
ui.section("Longitudinal", "Compare model outputs",
           "Comparison overlays show historical scoring candidates. The images are not verified to be the same patient’s real visits.", anchor="comparison")
with st.container(key="glass_compare"):
    col1, col2 = st.columns(2)
    with col1:
        ui.visit_header(1, "Previous Scan")
        img1_file = st.file_uploader("Visit 1 image", type=["png", "jpg", "jpeg"], key="v1")
    with col2:
        ui.visit_header(2, "Current Scan")
        img2_file = st.file_uploader("Visit 2 image", type=["png", "jpg", "jpeg"], key="v2")

    if img1_file is not None and img2_file is not None:
        try:
            with st.spinner("Analyzing both visits…"):
                first = _run(img1_file)
                p1, r1 = first.prep, first.result
                second = _run(img2_file)
                p2, r2 = second.prep, second.result
                comparison = real_compare(r1, r2, is_demo_pair=True)
            v1c, v2c = st.columns(2)
            with v1c:
                st.image(draw_follicle_overlay(p1.raw, r1.vision.follicles), width="stretch")
                ui.visit_summary(r1)
            with v2c:
                st.image(draw_follicle_overlay(p2.raw, r2.vision.follicles), width="stretch")
                ui.visit_summary(r2)
            ui.comparison_result(comparison, r1, r2)
        except UploadError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Comparison failed. Please check both scans and the model files.")
    else:
        ui.empty("Upload both visits to compare model scores and legacy candidate counts.")

# =========================================================================
ui.section("Precautions", "Professional review and general care", anchor="precautions")
st.markdown("Discuss persistent cycle changes, excess hair growth or other concerns with a qualified "
            "clinician. Seek prompt review for sudden or rapidly worsening symptoms. "
            "Do not change treatment based on this score. The "
            "[international guideline](https://academic.oup.com/jcem/article/108/10/2447/7242360) "
            "supports individualized healthy eating and physical activity. "
            "A record of cycle dates and symptoms can help a clinician review your history.")

ui.transparency()
ui.footer()
