"""Snapshot-only ReportLab exports. No database or model access."""
from datetime import datetime
from io import BytesIO
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate,
                               Spacer, Table, TableStyle)

from ovanet.assessment import LABELS, VIEWS, comparison, snapshot

INK, TEAL, MUTED = "#122D43", "#006F70", "#425F73"
PALE, RULE, AMBER = "#E8F5F3", "#CDDCE3", "#A34316"
WIDTH = 490
REFERENCES = [
    ("2023 International Evidence-based Guideline for PCOS", "https://doi.org/10.1210/clinem/dgad463"),
    ("Adolescent-specific guideline recommendations", "https://pmc.ncbi.nlm.nih.gov/articles/PMC11899933/"),
]


def fmt(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def text(value, size=10, color=INK, bold=False, after=5, keep=False):
    safe = escape(re.sub(r"[\x00-\x1f]", " ", fmt(value)))
    return Paragraph(safe, ParagraphStyle("report", fontName="Helvetica-Bold" if bold else "Helvetica",
                     fontSize=size, leading=size * 1.32, textColor=colors.HexColor(color),
                     spaceAfter=after, keepWithNext=keep, allowOrphans=0, allowWidows=0))


def heading(title):
    p = text(title, 14, TEAL, True, 7, True)
    p.style.spaceBefore = 10
    return p


def grid(headers, rows, widths):
    content = [[text(h, 9, "#FFFFFF", True, 0) for h in headers]]
    for row in rows:
        content.append([item if isinstance(item, Flowable) else text(item, 9, after=0) for item in row])
    return Table(content, colWidths=widths, repeatRows=1, style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F1F6F8"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor(RULE))]))


class SignedBar(Flowable):
    def __init__(self, fraction):
        super().__init__()
        self.width, self.height, self.fraction = 108, 12, fraction

    def draw(self):
        c = self.canv
        c.setStrokeColor(colors.HexColor(RULE))
        c.line(54, 0, 54, 12)
        c.setFillColor(colors.HexColor(TEAL if self.fraction >= 0 else AMBER))
        c.rect(54, 2, 53 * self.fraction, 8, fill=1, stroke=0)


def stamp(s):
    return datetime.fromisoformat(s["created"]).strftime("%d %b %Y  %H:%M:%S UTC")


def render(story, ref, title):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=46, rightMargin=46, topMargin=79,
                            bottomMargin=59, title=title, author="OvaNet AI")
    def page(c, doc):
        c.saveState()
        c.setFillColor(colors.HexColor(TEAL))
        c.rect(0, 835, A4[0], 7, fill=1, stroke=0)
        c.roundRect(52, 779, 27, 27, 8, stroke=0, fill=1)
        c.setStrokeColor(colors.white)
        c.setLineWidth(1.4)
        c.arc(55.5, 782.5, 75.5, 802.5, 42, 330)
        c.arc(59.5, 786.5, 71.5, 798.5, 62, 290)
        c.setFillColor(colors.HexColor("#D4FF78"))
        c.circle(65.5, 792.5, 1.8, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(88, 787, "OvaNet AI")
        c.setFont("Helvetica-Bold", 9)
        c.drawRightString(542, 796, "RESEARCH PROTOTYPE   /   ULTRASOUND")
        c.setFillColor(colors.HexColor(MUTED))
        c.setFont("Helvetica", 9)
        c.drawRightString(542, 782, ref)
        c.setStrokeColor(colors.HexColor(RULE))
        c.setLineWidth(.6)
        for y in [768, 47]:
            c.line(52, y, 542, y)
        c.drawString(52, 30, "Research use only   /   No clinical validation   /   Not a diagnosis")
        c.drawRightString(542, 30, f"Page {doc.page}")
        c.restoreState()
    doc.build(story, onFirstPage=page, onLaterPages=page)
    return buffer.getvalue()


def picture(data, width, height):
    if not data:
        return text("Image unavailable", color=MUTED)
    return Image(BytesIO(data), width=width, height=height, kind="proportional")


def gallery(pictures):
    # Fixed slots constrain the image, never its aspect ratio.
    cells = []
    for name, (label, caption) in VIEWS.items():
        cells.append([picture(pictures.get(name), 216, 139), Spacer(1, 4),
                      text(label, 10, INK, True, 2), text(caption, 9, MUTED, after=0)])
    cells.append([text("Reading the overlays", 12, TEAL, True),
                  text("The viewer uses a separate detector. Spots are candidates, not confirmed follicles."),
                  text("Processed views use a square grid. Pixel measurements cannot establish physical size. "
                       "Fewer than three spots yield no graph links.")])
    return Table([cells[i:i+2] for i in range(0, 6, 2)], colWidths=[245, 245],
                 style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), .5, colors.HexColor(RULE)),
                    ("BACKGROUND", (1, 2), (1, 2), colors.HexColor(PALE)),
                    ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))


def report(s, pictures=None):
    f = s["quality"]
    story = [text("Research assessment report", 24, bold=True),
             text(stamp(s) + "   /   " + s["ref"], color=MUTED), Spacer(1, 8)]
    stripe = Table([[text(f"{s['score']:.0f} / 100", 24, TEAL, True, 0),
                     text(s["band"] + " band", 14, INK, True, 0),
                     text("Quality checks passed" if f["ok"] else "Quality flags present", 11, INK, True, 0)]],
                   colWidths=[150, 140, 200], style=TableStyle([
                       ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PALE)),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                       ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
    story += [stripe, Spacer(1, 8), text("Scores are experimental model outputs, not clinical probabilities. "
              "Higher values mean a closer match to the positive training label. Bands are model thresholds."),
              text("Quality checks cannot verify anatomy or modality.", 9, MUTED)]
    story.extend(text(w, 9, AMBER) for w in s["warnings"])
    story += [heading("Analysis record"),
              grid(["Configuration", "Recorded value"], [
                  ("Model version", s["model"]), ("Preprocessing", s["preprocessing"]),
                  ("Scoring detector", s["scoring"]), ("Viewer detector", s["viewer"]),
                  ("Scoring candidates", s["scoring_count"]), *s["measures"].items()], [200, 290]),
              Spacer(1, 7), text("The historical scoring detector and the viewer use different area and brightness "
              "thresholds. The viewer also checks local contrast. Their counts may differ.", 9, MUTED)]
    if not pictures:
        story += [heading("Visual evidence unavailable"),
                  text("Images were not retained or are unavailable. This report uses stored measurements only. "
                       "The original views cannot be regenerated from these numbers.")]
    story.append(heading("Limitations"))
    story.extend(text(item, 9, MUTED, after=3) for item in s["limitations"])
    if pictures:
        story += [PageBreak(), text("Ultrasound evidence", 22, bold=True),
                  text("Viewer detector " + fmt(s["viewer"]) + "   /   Experimental overlays", color=MUTED),
                  Spacer(1, 6), gallery(pictures)]
    story += [PageBreak(), text("Model inputs and associations", 22, bold=True),
              text("The first five inputs describe brightness and texture. The remaining inputs describe "
                   "candidate patterns from the scoring detector. Distances are relative to the scan radius."),
              text("Amber extends left for a negative term. Teal extends right for a positive term. "
                   "Bar lengths are relative to the strongest absolute term.", 9, MUTED)]
    scale = max((abs(r[2]) for r in s["inputs"]), default=0) or 1
    rows = [(LABELS.get(k, k), v, f"{term:+.4f}", SignedBar(term / scale)) for k, v, term in s["inputs"]]
    story.append(grid(["Scoring feature", "Value", "Signed term", "Relative magnitude"], rows,
                      [194, 76, 90, 130]) if rows else text("Feature terms unavailable."))
    story += [heading("Relative contribution by family"),
              grid(["Family", "Share of absolute net contributions"],
                   [(k.replace("follicle", "candidate").title(), f"{v:.1%}")
                    for k, v in s["family"].items() if k not in ("cnn", "gnn")], [194, 296]),
              Spacer(1, 7), text("Each signed term is a standardized value times the average fitted coefficient. "
              "Terms omit intercepts and calibration and do not sum to the score. Opposing terms can cancel. "
              "These associations cannot establish cause or confidence.", 9, MUTED)]
    if s["scoring_count"] < 3:
        story.append(text("Below three scoring candidates, non-count graph inputs default to zero.", 9, AMBER))
    if s["clinical"]:
        cl = s["clinical"]
        story += [PageBreak(), text("Independent clinical checklist", 22, bold=True),
                  text("Reported history only. Unknown answers remain unknown. The image score never uses this information."),
                  grid(["History at assessment", "Response"], cl["fields"].items(), [330, 160]),
                  heading("Professional review")]
        story.extend(text(note) for note in cl["notes"])
    story.append(heading("Clinical references"))
    for title, url in REFERENCES:
        story.append(text(title + "  |  " + url, 8, MUTED))
    return render(story, s["ref"], "OvaNet AI research assessment")


def generate_pdf_report(result, patient_label="Anonymous", *, display_count=None):
    """Compatibility entry point for standalone image results. Omit patient identifiers."""
    return report(snapshot(result, display_count=display_count))


def comparison_report(a, b, left=None, right=None):
    mismatch, rows = comparison(a, b)
    story = [text("Assessment comparison", 23, bold=True),
             text("Anonymous records may belong to different people. Differences do not establish "
                  "clinical improvement or deterioration. Scores are experimental."),
             grid(["Record", "A", "B"], [
                  ("Reference", a["ref"], b["ref"]), ("Time", stamp(a), stamp(b)),
                  ("Model", a["model"], b["model"]), ("Preprocessing", a["preprocessing"], b["preprocessing"]),
                  ("Scoring detector", a["scoring"], b["scoring"]),
                  ("Viewer detector", a["viewer"], b["viewer"]), ("Band", a["band"], b["band"])],
                  [108, 191, 191]), heading("Measurements")]
    if mismatch:
        story.append(text("Differences withheld. Incompatible or unknown " + ", ".join(mismatch), 10, AMBER, True))
    else:
        story.append(text("Differences are B minus A. Relative distances use scan radius units.", 9, MUTED))
    for terms in (False, True):
        if terms:
            story += [PageBreak(), text("Feature associations", 22, bold=True),
                      text("Signed coefficient terms are model associations, not probability changes or causes.")]
        section = [(name.removeprefix("Term / "), x, y, "N/A" if delta is None else f"{delta:+.4g}")
                   for name, x, y, delta in rows if name.startswith("Term / ") == terms]
        if section:
            story.append(grid(["Feature", "A", "B", "B minus A"], section, [208, 93, 93, 96]))
    if left or right:
        story += [PageBreak(), text("Saved views", 22, bold=True),
                  grid(["A   /   " + a["ref"], "B   /   " + b["ref"]],
                       [(picture((left or {}).get(k), 216, 100), picture((right or {}).get(k), 216, 100))
                        for k in VIEWS], [245, 245]),
                  text("Views from top to bottom include original, enhanced, scan region, candidates and graph. "
                       "Viewer marks are unverified and uncalibrated.", 9, MUTED)]
    else:
        story.append(text("Neither record has retained images."))
    return render(story, a["ref"] + "   /   " + b["ref"], "OvaNet AI comparison")
