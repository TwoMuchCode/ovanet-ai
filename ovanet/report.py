"""
ovanet/report.py

PDF export of a single analysis result: risk score, key features, coefficient-based
family attribution, and disclaimers. Uses ReportLab.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from datetime import datetime
import re
import io
from xml.sax.saxutils import escape


def generate_pdf_report(result, patient_label: str = "Anonymous", *, display_count=None) -> bytes:
    """
    result: AnalysisResult from ovanet.pipeline.analyze()
    Returns PDF bytes (can be written to file or served directly in Streamlit).
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=colors.HexColor("#7c3aed"))
    disclaimer_style = ParagraphStyle("Disclaimer", parent=styles["Normal"], textColor=colors.red, fontSize=9)

    elements = []

    elements.append(Paragraph("OvaNet AI — Experimental Image Report", title_style))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
    reference = escape(re.sub(r"[\x00-\x1f]", " ", patient_label)[:100])
    elements.append(Paragraph(f"Reference: {reference}", styles["Normal"]))
    elements.append(Spacer(1, 14))

    elements.append(Paragraph(
        "⚠️ DECISION-SUPPORT RESEARCH PROTOTYPE. NOT A DIAGNOSIS. NOT CLINICALLY VALIDATED. "
        "NOT A MEDICAL DEVICE. This report requires professional review.",
        disclaimer_style
    ))
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Model output", styles["Heading2"]))
    risk_data = [
        ["Model score", f"{result.fusion.risk_score:.0f} / 100"],
        ["Model band", result.fusion.band],
        ["Model Version", result.fusion.model_version],
        ["Scoring detector", result.detector_version],
        ["Scoring candidates", str(result.graph.n)],
    ]
    if display_count is not None:
        risk_data.append(["Viewer candidates (e9d9555)", str(display_count)])
    risk_table = Table(risk_data, colWidths=[2.2 * inch, 3 * inch])
    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(risk_table)
    for warning in result.warnings:
        elements.append(Paragraph(escape(str(warning)), styles["Normal"]))
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Radiomics Features (F_k)", styles["Heading2"]))
    rad_data = [
        ["Feature", "Value"],
        ["Mean", f"{result.radiomics.mean:.4f}"],
        ["Std", f"{result.radiomics.std:.4f}"],
        ["Entropy", f"{result.radiomics.entropy:.4f}"],
        ["GLCM Contrast", f"{result.radiomics.glcm_contrast:.4f}"],
        ["GLCM Homogeneity", f"{result.radiomics.glcm_homogeneity:.4f}"],
    ]
    rad_table = Table(rad_data, colWidths=[2.5 * inch, 2 * inch])
    rad_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7c3aed")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ]))
    elements.append(rad_table)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Model inputs from the scoring detector", styles["Heading2"]))
    graph_data = [["Statistic", "Value"]]
    for k, v in result.graph.stats.items():
        graph_data.append([k.replace("n_follicles", "candidate_count").replace("follicle", "candidate").replace("_", " ").title(), f"{v:.3f}"])
    graph_table = Table(graph_data, colWidths=[2.8 * inch, 1.7 * inch])
    graph_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7c3aed")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    elements.append(graph_table)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Feature-Family Attribution", styles["Heading2"]))
    attr_data = [["Family", "Relative share"]] + [
        ["Candidates" if k == "follicle" else k.title(), f"{v:.1%}"] for k, v in result.fusion.family_attribution.items() if k not in ("cnn", "gnn")
    ]
    attr_table = Table(attr_data, colWidths=[2.8 * inch, 1.7 * inch])
    attr_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7c3aed")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    elements.append(attr_table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Known Limitations", styles["Heading2"]))
    limitations = (
        "Legacy Fusion V2 scores are experimental outputs, not clinical probabilities. "
        "Image dimensions alone separated the original dataset labels. The mask estimates a "
        "scan region, not an ovary outline. Candidate spots are unverified. The viewer uses "
        "a separate detector from historical scoring. With fewer than three scoring candidates, "
        "spatial inputs other than count default to zero. Family shares use absolute net "
        "coefficient contributions and do not show causation. The checklist is independent."
    )
    elements.append(Paragraph(limitations, styles["Normal"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.read()
