"""Produce local summary tables, demonstrations and a private Excel register."""
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from scripts.prepare_phase45 import BASE, DATA, OUT, F, OLD, NEW, ROOT, read, write, preserve, digest
from scripts.evaluate_phase45 import frozen

SOURCES = {
    "Original": ("Kaggle V1 | Unknown rights, private review only", "Original training folder label", "https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images"),
    "Reference": ("Kaggle subset | test overlap", "Original training folder label", "See Original"),
    "PCOSGen": ("Updated Auto-PCOS | CC BY 4.0", "Visible appearance and general impression", "https://doi.org/10.5281/zenodo.14592001 and 14591782"),
    "Telkom": ("Telkom V1 | CC0 | linked to PCOSGen", "Provider normal or PCO", "https://doi.org/10.34820/FK2/QVCP6V"),
    "Hospital": ("UDDMD V2 | CC BY 4.0", "Record only, image target unknown", "https://doi.org/10.17632/jps36d9fn9.2"),
    "XAI": ("Kaggle V1 | CC0 | provenance uncertain", "Folder claim only", "https://www.kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset"),
    "Unsupported": ("Generated", "Engineering control", "scripts/prepare_phase45.py"),
}


def ratio(a, b):
    return round(a/b, 5) if b else None


def summary(key, rows, score=False):
    n = len(rows)
    counts = Counter(r["status"] for r in rows)
    bands = Counter(r.get("band") for r in rows)
    ok = counts["accepted"]
    processed = n - counts["excluded"]
    decisive = bands["LOW"] + bands["HIGH"]
    result = {"Population":key, "Rows":n, **{k:counts[k] for k in ["accepted","rejected","failure","excluded"]},
              **{k:bands[k] for k in ["LOW","MODERATE","HIGH"]},
              "Rejection rate":ratio(counts["rejected"], processed),
              "Moderate / accepted":ratio(bands["MODERATE"], ok),
              "Decisive / submitted":ratio(decisive, processed)}
    if score:
        accepted = [r for r in rows if r["status"] == "accepted"]
        c = Counter((r["label"] == "infected", r["band"]) for r in accepted)
        tp, fn, tn, fp = c[True,"HIGH"], c[True,"LOW"], c[False,"LOW"], c[False,"HIGH"]
        y = [r["label"] == "infected" for r in accepted]
        result.update(TP=tp, FN=fn, TN=tn, FP=fp, Accuracy=ratio(tp+tn, decisive),
                      Precision=ratio(tp,tp+fp), Recall=ratio(tp,tp+fn), Specificity=ratio(tn,tn+fp),
                      F1=ratio(2*tp,2*tp+fp+fn),
                      AUROC=round(roc_auc_score(y,[float(r["score"]) for r in accepted]),5) if len(set(y))==2 else None)
    return result


def collect():
    rows = []
    for key in ("local", "Original", "Hospital", "XAI"):
        batch = frozen(key)
        outcomes = read(OUT / (key + "_results.csv"))
        assert len(batch) == len(outcomes)
        for r,x in zip(batch, outcomes):
            assert r["id"] == x["id"] and r["sha256"] == x["sha256"]
            r.update(x)
            r["meaning"] = SOURCES[r["source"]][1]
            r["interpretation"] = {"LOW":"Lower experimental band","MODERATE":"Indeterminate",
                                    "HIGH":"Higher experimental band"}.get(r.get("band"), "No result")
            rows.append(r)
    return rows


def compare_sources(rows):
    by_hash = defaultdict(list)
    for r in rows:
        if r.get("phash") and r["source"] != "Unsupported":
            by_hash[r["sha256"]].append(r)
    for members in by_hash.values():
        for r in members:
            r["also_in"] = " ".join(sorted(set(x["source"] for x in members) - {r["source"]}))
            r["label_conflict"] = len({x["label"] for x in members if x["source"]==r["source"]}) > 1
    # Distance to the closest other file, and to the closest PCOSGen file.
    unique = [v[0] for v in by_hash.values()]
    h = np.array([int(r["phash"],16) for r in unique], dtype=np.uint64)
    pc = [i for i,r in enumerate(unique) if r["source"]=="PCOSGen"]
    for i,r in enumerate(unique):
        d = np.bitwise_count(h ^ h[i])
        d[i] = 65
        j = int(d.argmin())
        for item in by_hash[r["sha256"]]:
            item.update(nearest=unique[j]["id"], distance=int(d[j]), pcos_bits=int(d[pc].min()) if i not in pc else "")
    write(OUT / "similarity.csv", [{k:r.get(k,"") for k in
          ("id","also_in","label_conflict","nearest","distance","pcos_bits","overlap","train_bits")} for r in rows])


def groups(rows):
    out = []
    for source in SOURCES:
        subset = [r for r in rows if r["source"]==source]
        out.append(summary(source, subset))
        if source=="Original":
            for split in ("train","val","test"):
                out.append(summary("Unique "+split,[r for r in subset if r["split"]==split and not r["duplicate_of"]
                                                   and r["conflict"]=="False"], True))
        for field in ("overlap","label"):
            for v in sorted({r[field] for r in subset}):
                out.append(summary(f"{source} / {field} / {v}",[r for r in subset if r[field]==v]))
        clean = [r for r in subset if not r.get("also_in") and not r.get("duplicate_of")
                 and not r.get("label_conflict") and r["overlap"]=="unresolved" and r.get("distance",0)>10]
        if clean:
            out.append(summary(source+" / isolated hashes only",clean))
    out.append(summary("Phase 2C subset",[r for r in rows if r["review"]=="include"]))
    out.append(summary("Manual low resolution",[r for r in rows if r.get("category")=="5"]))
    out.append(summary("Accepted with quality flags",[r for r in rows if r.get("quality")=="flag"]))
    return out

def demonstrate(rows):
    selected = []
    used = set()
    manual = [r for r in rows if r.get("category")]
    test = [r for r in rows if r["source"]=="Original" and r["split"]=="test" and not r["duplicate_of"]]

    def choose(tag, pool, check):
        options = [r for r in pool if r["sha256"] not in used and check(r)]
        r = min(options, key=lambda x:(int(x["aligned_marks"]), x["id"]))
        used.add(r["sha256"])
        path = F[11] / (f"{len(selected)+1:02}_" + tag + (BASE / r["file"]).suffix)
        preserve(path, (BASE / r["file"]).read_bytes())
        selected.append(dict(case=path.name, **r))

    for tag, category in [("General_normal","1"),("Visible","2"),("General_abnormal","3"),
                          ("Aspect_ratio","4"),("Quality_flag","5")]:
        choose(tag, manual, lambda r:r["category"]==category)
    choose("Multiple_candidates", manual, lambda r:int(r.get("viewer") or 0)>=4)
    choose("Few_candidates", manual, lambda r:r.get("viewer") in ("0","1"))
    choose("Too_small", rows, lambda r:r["source"]=="PCOSGen" and r["status"]=="rejected")
    choose("Unsupported", manual, lambda r:r["label"]=="blank")
    choose("Gradient", manual, lambda r:r["label"]=="gradient")
    for tag, decision in [("False_positive","incorrect"),("Indeterminate","indeterminate"),
                          ("Folder_agreement","correct"),("Another_error","incorrect")]:
        choose(tag, test, lambda r:r["decision"]==decision)
    for tag, label in [("Telkom_normal","normal"),("Telkom_pco","pco")]:
        choose(tag, rows, lambda r:r["source"]=="Telkom" and r["label"]==label)
    for tag, category in [("Other_normal","1"),("Other_visible","2"),("Other_abnormal","3"),("Low_resolution","5")]:
        choose(tag, manual, lambda r:r["category"]==category)
    guide = ["# First 20 uploads", "", "Private teaching examples selected after inference. Never estimate performance from these examples. Check each image for identifying text before showing it. Do not save it in history.",
             "", "Open the local app and replace the single upload for each row. Compare the source label with the band. Inspect the quality flags and candidate tab. A band is a model output only. Visible refers to image appearance. Abnormal does not specify a condition. Folder agreement applies only to Original.", "",
             "|Upload|Source and label|Actual output|What to discuss|","|---|---|---|---|"]
    for r in selected:
        value = (f"{float(r['score']):.2f} {r['band']} / {r['viewer']} viewer candidates"
                 if r["status"]=="accepted" else "Rejected")
        point = r.get("reason") or r.get("warnings") or r["decision"]
        if r["source"]=="Unsupported" and r["status"]=="accepted":
            point = "The checks cannot establish that this is ultrasound."
        if r["decision"]=="incorrect":
            point = "False positive against the folder label. Check low resolution."
        guide.append(f"|{r['case']}|{r['source']} {r['general']} {r['label']}|{value}|{point}|")
    preserve(F[11] / "Guide.md", "\n".join(guide).encode())
    write(OUT / "demo.csv", selected)


def enriched():
    rows = collect()
    compare_sources(rows)
    screen = {r["id"]:r for r in read(OUT / "overlay.csv")}
    manual = {r["id"]:r for r in frozen("answers")}
    for r in rows:
        r.update(screen.get(r["id"], {}))
        if r["id"] in manual:
            r.update({k:manual[r["id"]][k] for k in ("category","manual","blind")})
        if r["status"]=="excluded":
            r["overlap"]="not screened"
        if r["source"]=="Unsupported":
            r["overlap"]="control"
    return rows

def register(rows, stats):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils import get_column_letter
    from openpyxl.formatting.rule import CellIsRule
    from io import BytesIO

    wb = Workbook(write_only=True)
    def sheet(name, entries, keys=None):
        keys = keys or list(dict.fromkeys(k for r in entries for k in r))
        ws = wb.create_sheet(name)
        ws.freeze_panes = "C2"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.sheet_properties.tabColor = "00776E" if name != "Incorrect Predictions" else "C66031"
        ws.row_dimensions[1].height = 36
        ws.auto_filter.ref = f"A1:{get_column_letter(len(keys))}{1+len(entries)}"
        header = []
        for i,k in enumerate(keys,1):
            col = get_column_letter(i)
            ws.column_dimensions[col].width = 50 if k in ("file","original","notes","reason","warnings","URL","Constraint","meaning","general","manual") else max(17,min(35,len(k)+5))
            c = WriteOnlyCell(ws, k.replace("_"," ").title())
            c.font = Font(name="Calibri",bold=True,color="FFFFFF")
            c.fill = PatternFill("solid",fgColor="14384B")
            c.alignment = Alignment(vertical="center",wrap_text=True)
            header.append(c)
            if k in ("decision","status","band","overlay","overlap") and entries:
                for v,color in [("incorrect","FFD7D0"),("rejected","FFCFBC"),("MODERATE","FFE6AB"),
                                ("correct","C7EFE8"),("possible","FFE6AB"),("exact train","FFD7D0")]:
                    ws.conditional_formatting.add(f"{col}2:{col}{len(entries)+1}", CellIsRule(operator="equal",
                         formula=[f'"{v}"'],fill=PatternFill("solid",fgColor=color)))
        ws.append(header)
        for n,r in enumerate(entries,2):
            line = []
            for k in keys:
                v = r.get(k)
                if k=="filename":
                    v = r.get("file","").split("/")[-1]
                if k=="analysis_count":
                    v = f'=COUNTIF(\'Automated Results\'!B:B,A{n})'
                if k in ("score","seconds","width","height","brightness","contrast","scoring","viewer","train_bits","sharpness","dark_edge","bright_edge") and v:
                    v = round(float(v),6)
                if isinstance(v,str) and v.startswith(("=","+","-","@")) and k!="analysis_count":
                    v = "'" + v
                if isinstance(v,float) and k in ("Accuracy","Recall","F1","Precision","Specificity","Rejection rate","Moderate / accepted","Decisive / submitted"):
                    v = WriteOnlyCell(ws, v)
                    v.number_format = "0.00%"
                line.append(v)
            ws.append(line)

    sheet("Dataset Sources",[dict(source=k,notes=v[0],meaning=v[1],URL=v[2],analysis_count=None) for k,v in SOURCES.items()])
    core = "id source filename label general meaning split overlap train_bits group width height".split()
    sheet("Image Inventory",rows,core+"origin original file sha256 duplicate_of also_in label_conflict nearest distance pcos_bits review brightness contrast sharpness dark_edge bright_edge overlay".split())
    manual = sorted([r for r in rows if r.get("blind")],key=lambda r:r["blind"])
    sheet("Manual Testing",manual,["blind","manual","manual_verification","notes","category"]+core+["quality","overlay","score","band","decision"])
    cols = "id source filename status score band interpretation decision quality warnings reason scoring viewer seconds reuse model label general split overlap file".split()
    sheet("Automated Results",rows,cols)
    sheet("Performance Summary",stats)
    sheet("Incorrect Predictions",[r for r in rows if r["decision"]=="incorrect"],cols+["brightness","contrast","width","height","overlay"])
    sheet("Rejected Images",[r for r in rows if r["status"]!="accepted"],cols)
    limits = [
        "Private use only. Inspect all images for identifiers before display. No screenshot sharing.",
        "Only unique Original split rows are eligible for internal folder agreement. Reference copies repeat test rows.",
        "Accuracy, precision, recall, specificity and F1 exclude moderate outputs. AUROC includes all accepted scores.",
        "Other rows describe behavior only. Summary populations overlap. Never add the rows together.",
        "Hospital general field holds patient record wording only. Frame anatomy and individual labels are unknown.",
        "Telkom is linked to PCOSGen. XAI repeats Kaggle and PCOSGen images. No verified independent PCOS test.",
        "Manual folders 3 and 4 mean nonspecific abnormality and aspect ratio variation. Scanner identity is unknown.",
        "Possible overlay indicates aligned bright marks. Unresolved is not privacy clearance.",
        "Reused timings refer to the first identical input. Excluded rows never reached the model.",
        "Training overlap uses MD5 and perceptual distance. Unresolved does not mean a different patient.",
        "See docs/PHASE_4_5.md for annotation reliability and the local protocols."
    ]
    sheet("Dataset Limitations",[{"Item":i,"Constraint":x} for i,x in enumerate(limits,1)])
    buffer = BytesIO()
    wb.save(buffer)
    path = BASE / "OvaNet_Validation_Register.xlsx"
    if path.exists():
        raise FileExistsError("Preserve the register and manual entries. Choose a fresh export location.")
    preserve(path,buffer.getvalue())


if __name__ == "__main__":
    rows = enriched()
    demonstrate(rows)
    stats = groups(rows)
    write(OUT / "summary.csv",stats)
    write(OUT / "checksums.csv",[dict(file=p.name,sha256=digest(p.read_bytes())) for p in
          [OLD / "train.zip", OLD / "test.zip", NEW / "Original.zip", NEW / "Hospital.zip", NEW / "XAI.zip"]])
    register(rows,stats)
