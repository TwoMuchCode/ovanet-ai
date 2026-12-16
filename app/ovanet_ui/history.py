"""Explicit exports and local record management."""
import streamlit as st

from ovanet.assessment import VIEWS, checklist, comparison, evidence, identity, snapshot
from ovanet.history import History, HistoryError
from ovanet.report import comparison_report, report, stamp


def download(label, filename, builder, *args):
    try:
        content = builder(*args)
    except Exception:
        st.error("PDF generation failed. Check the image data and ReportLab installation.")
        return
    st.download_button(label, content, filename + ".pdf", "application/pdf", on_click="ignore")


def current(scan, clinical):
    state = st.session_state
    key = state.setdefault("_assessment", identity())
    st.write(f"**{key['ref']}** · {stamp(key)}")
    st.warning("The current PDF includes images. Ultrasound images may contain identifying text. "
               "Use de-identified data and protect downloaded files.")
    review = state.get("_checklist")
    selected = review and st.checkbox("Include evaluated checklist in current PDF and any new save",
                                      key="_include_clinical")
    data = snapshot(scan.result, scan=scan, key=key,
                    clinical=checklist(clinical, review) if selected else None)
    if "_pictures" not in state:
        state["_pictures"] = evidence(scan)
    images = state["_pictures"]
    download("Download PDF report", data["ref"], report, data, images)
    if state.get("_saved_id") == key["id"]:
        st.info("Already saved for this upload. Changes affect only the current PDF. "
                "Upload again to create a new record.")
        return
    consent = st.checkbox("I consent to storing the scan and four derived images locally", key="_save_images")
    if st.button("Save Assessment", key="save_record"):
        History().save(data, images=images if consent else None, consent=consent)
        state["_saved_id"] = key["id"]
        st.rerun()


def summary(record, images):
    st.write(f"**{record['ref']}** · {stamp(record)}")
    st.write(f"Experimental score {record['score']:.2f} / 100 · {record['band']}")
    st.caption(f"Model {record['model']} · Scoring detector {record['scoring']} · "
               f"Viewer {record['viewer']} · {record['preprocessing']}")
    if not images:
        st.info("No saved images. Historical visualizations cannot be regenerated.")
    for name, (label, caption) in VIEWS.items():
        if name in images:
            st.image(images[name], caption=f"{label} · {caption}")


def details(a, images):
    download("Download saved report", a["ref"], report, a, images)
    with st.expander("Saved measurements, quality and checklist"):
        st.write(a["quality"])
        for warning in a["warnings"]:
            st.warning(warning)
        st.write({"Scoring candidates": a["scoring_count"], **a["measures"]})
        st.table([dict(Feature=k, Value=v, Term=t) for k, v, t in a["inputs"]])
        if a["clinical"]:
            st.write(a["clinical"]["fields"])
            for note in a["clinical"]["notes"]:
                st.write(note)
        else:
            st.caption("No checklist stored.")
        for note in a["limitations"]:
            st.caption(note)


def browse(db):
    records = db.search()
    if not records:
        st.info("No saved assessments yet. Use Save Assessment after analyzing an upload.")
        return
    query = st.text_input("Search anonymous reference")
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("From (UTC)", value=None)
    end = c2.date_input("Through (UTC)", value=None)
    sort = c3.selectbox("Sort by date", ["Newest first", "Oldest first"])
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model version", sorted({r["model"] for r in records}), index=None, placeholder="All models")
    band = c2.selectbox("Experimental band", sorted({r["band"] for r in records}), index=None, placeholder="All bands")
    matches = db.search(query, start, end, model, band, sort == "Newest first")
    if not matches:
        st.info("No matches. Check the date range or clear filters.")
    else:
        st.dataframe([{"Reference": r["ref"], "Time": stamp(r), "Model": r["model"],
                       "Score": r["score"], "Band": r["band"], "Images": bool(r["has_images"])}
                      for r in matches], hide_index=True)
        ids = {r["ref"]: r["id"] for r in matches}
        first = st.selectbox("Open assessment", list(ids), index=None)
        if first:
            a, left = db.get(ids[first])
            details(a, left)
            second = st.selectbox("Compare with another record", [r["ref"] for r in records if r["ref"] != first],
                                  index=None)
            if second:
                b, right = db.get(next(r["id"] for r in records if r["ref"] == second))
                st.warning("Anonymous records may be from different people. Differences do not establish "
                           "clinical improvement or deterioration.")
                for col, item, views in zip(st.columns(2), (a, b), (left, right)):
                    with col:
                        summary(item, views)
                mismatch, rows = comparison(a, b)
                if mismatch:
                    st.warning("Differences withheld. Incompatible or unknown " + ", ".join(mismatch))
                st.caption("A is the opened record. Terms are signed model associations.")
                st.dataframe([{"Measurement": k, "A": x, "B": y, "B minus A": delta}
                              for k, x, y, delta in rows], hide_index=True)
                download("Download comparison PDF", first + "_" + second, comparison_report, a, b, left, right)
            else:
                summary(a, left)
            if st.checkbox("Confirm deletion of " + first):
                if st.button("Delete assessment", key="delete_" + first):
                    db.delete(a["id"])
                    st.rerun()
    with st.expander("Delete all local assessments"):
        st.warning("This removes every saved assessment and image, including filtered records. Downloads remain.")
        confirm = st.text_input("Type DELETE ALL to confirm", key="confirm_clear")
        if st.button("Delete all assessments", disabled=confirm != "DELETE ALL"):
            db.clear(confirmed=confirm == "DELETE ALL")
            st.rerun()


def panel(scan, clinical):
    st.caption("Local SQLite history is unencrypted and shared by everyone with app access. "
               "Nothing is saved automatically. Use only on a private computer.")
    try:
        if scan is not None:
            current(scan, clinical)
        st.subheader("Saved records")
        browse(History())
    except HistoryError as exc:
        st.error(str(exc))
