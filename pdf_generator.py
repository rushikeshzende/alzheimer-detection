from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.barcode import qr
from datetime import datetime
import uuid


# --------------------------
# QR CODE FLOWABLE
# --------------------------
def make_qr(text: str, size: int = 70) -> Drawing:
    code = qr.QrCodeWidget(text)
    bounds = code.getBounds()
    w = bounds[2] - bounds[0]
    h = bounds[3] - bounds[1]
    d = Drawing(size, size, transform=[size / w, 0, 0, size / h, 0, 0])
    d.add(code)
    return d


# --------------------------
# PAGE DECORATION
# --------------------------
PAGE_WIDTH, PAGE_HEIGHT = A4


def draw_watermark(canvas):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 40)
    canvas.setFillColor(colors.lightgrey)
    canvas.rotate(30)
    canvas.drawString(80, 100, "CONFIDENTIAL — MEDICAL REPORT")
    canvas.restoreState()


def draw_grid(canvas):
    """Light grey DICOM-style grid for technical pages."""
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#e5e7eb"))
    canvas.setLineWidth(0.25)

    # vertical lines
    step = 40
    for x in range(40, int(PAGE_WIDTH) - 40, step):
        canvas.line(x, 60, x, PAGE_HEIGHT - 80)

    # horizontal lines
    for y in range(60, int(PAGE_HEIGHT) - 80, step):
        canvas.line(40, y, PAGE_WIDTH - 40, y)

    canvas.restoreState()


def decorated_page(canvas, doc):
    """
    Draws:
    - Dark header bar on all pages
    - Footer on all pages
    - Watermark on all pages
    - Grid background only on pages >= 3 (technical pages)
    """
    canvas.saveState()

    # Dark header bar
    canvas.setFillColor(colors.HexColor("#020617"))
    canvas.rect(0, PAGE_HEIGHT - 50, PAGE_WIDTH, 50, fill=1, stroke=0)

    # Header text
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(40, PAGE_HEIGHT - 30, "Alzheimer MRI Diagnostic Report")

    canvas.setFont("Helvetica", 8.5)
    canvas.drawRightString(
        PAGE_WIDTH - 40,
        PAGE_HEIGHT - 30,
        f"Generated: {datetime.now().strftime('%d %b %Y • %H:%M')}",
    )

    # Footer line
    canvas.setStrokeColor(colors.lightgrey)
    canvas.setLineWidth(0.5)
    canvas.line(40, 50, PAGE_WIDTH - 40, 50)

    # Footer text
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.black)
    canvas.drawString(40, 38, "Awareness Assist™ — AI Diagnostic Module")
    canvas.drawRightString(
        PAGE_WIDTH - 40,
        38,
        f"Page {doc.page} • For clinician interpretation only",
    )

    canvas.restoreState()

    # Watermark across page
    draw_watermark(canvas)

    # Technical pages: add DICOM-style grid
    if doc.page >= 3:
        draw_grid(canvas)


# --------------------------
# MAIN PDF GENERATOR (v4)
# --------------------------
def generate_pdf(*, image_path, gradcam_path, prediction, confidence, output_path):
    """
    PDF v4:
    - Page 1: Clinical Summary (prediction, confidence, MRI, Grad-CAM++, explanation, sign-off, QR)
    - Page 2: Imaging Details ONLY (no model info)
    - Page 3: Technical Appendix (model, pipeline, explainability)
    - Page 4: Explainability Guide
    - Page 5: System Metadata
    """
    styles = getSampleStyleSheet()

    title = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        alignment=TA_CENTER,
        fontSize=20,
        spaceAfter=14,
    )

    h1 = ParagraphStyle(
        "h1",
        parent=styles["Heading1"],
        fontSize=16,
        spaceBefore=10,
        spaceAfter=8,
        alignment=TA_LEFT,
    )

    h2 = ParagraphStyle(
        "h2",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=10,
        spaceAfter=6,
        textColor="#0f172a",
    )

    h3 = ParagraphStyle(
        "h3",
        parent=styles["Heading3"],
        fontSize=11.5,
        spaceBefore=6,
        spaceAfter=4,
        textColor="#111827",
    )

    normal = ParagraphStyle(
        "normal",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=14,
    )

    small = ParagraphStyle(
        "small",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        textColor="#4b5563",
    )

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=80,
        bottomMargin=65,
    )

    story = []
    report_id = str(uuid.uuid4())[:8]

    # ==========================================================
    # PAGE 1 — SUMMARY + PREDICTION
    # ==========================================================
    story.append(Paragraph("Clinical Summary", title))
    story.append(Spacer(1, 4))

    # Prediction/Confidence table
    pred_data = [
        ["Prediction", prediction],
        ["Confidence", f"{confidence * 100:.2f}%"],
    ]
    pred_table = Table(pred_data, colWidths=[150, 300])
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10.5),
            ]
        )
    )
    story.append(pred_table)
    story.append(Spacer(1, 14))

    # MRI & Grad-CAM images stacked
    story.append(Paragraph("MRI Scan", h2))
    story.append(
        RLImage(
            image_path,
            width=4.0 * inch,
            height=4.0 * inch,
            kind="proportional",
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("Grad-CAM++ Heatmap", h2))
    story.append(
        RLImage(
            gradcam_path,
            width=4.0 * inch,
            height=4.0 * inch,
            kind="proportional",
        )
    )
    story.append(Spacer(1, 14))

    # Short explanation
    story.append(Paragraph("Interpretation Summary", h2))
    story.append(
        Paragraph(
            """
            The Grad-CAM++ heatmap highlights MRI regions that most strongly influenced
            the system’s prediction. Warmer colors indicate higher relevance to the
            decision process. This visual aid should be interpreted by a qualified
            clinician in the context of the full clinical picture.
            """,
            normal,
        )
    )
    story.append(Spacer(1, 14))

    # Clinician sign-off
    story.append(Paragraph("Clinician Sign-Off", h2))
    sign_table = Table(
        [
            ["Name:", ""],
            ["Signature:", ""],
            ["Date:", ""],
        ],
        colWidths=[120, 330],
    )
    sign_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ]
        )
    )
    story.append(sign_table)
    story.append(Spacer(1, 10))

    # Report ID + QR
    meta_row = Table(
        [
            [
                Paragraph(f"<b>Report ID:</b> {report_id}", small),
                make_qr(f"Alzheimer MRI Report • ID: {report_id}", size=55),
            ]
        ],
        colWidths=[300, 80],
    )
    meta_row.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(Spacer(1, 4))
    story.append(meta_row)

    story.append(PageBreak())

    # ==========================================================
    # PAGE 2 — IMAGING DETAILS ONLY (NO MODEL INFO)
    # ==========================================================
    story.append(Paragraph("Imaging Details", title))
    story.append(Spacer(1, 10))

    details_data = [
        ["Image Resolution", "224 × 224"],
        ["Modality", "Brain MRI (Axial View)"],
        ["Color Space", "RGB"],
        ["Heatmap Type", "Grad-CAM++"],
        ["Field of View", "Standard clinical slice (example)"],
    ]
    details_table = Table(details_data, colWidths=[180, 280])
    details_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(details_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Heatmap Interpretation", h2))
    story.append(
        Paragraph(
            """
            Brighter or warmer regions on the Grad-CAM++ heatmap represent spatial
            zones where pixel patterns contributed more strongly to the system’s
            internal activations. These highlighted areas can be inspected for
            neuroanatomical correlation and potential pathology, always alongside
            other clinical findings.
            """,
            normal,
        )
    )
    story.append(Spacer(1, 16))

    story.append(Paragraph("Notes", h2))
    notes_table = Table(
        [[""]],
        colWidths=[460],
        rowHeights=[120],
    )
    notes_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
            ]
        )
    )
    story.append(notes_table)
    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<i>Use this page as a record of imaging-specific observations and "
            "slice-level commentary. No model or training details are exposed here.</i>",
            small,
        )
    )

    story.append(PageBreak())

    # ==========================================================
    # PAGE 3 — TECHNICAL APPENDIX
    # ==========================================================
    story.append(Paragraph("Technical Appendix", h1))
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            """
            This appendix summarizes the underlying AI system used to generate
            the predictions and visual explanations shown previously. It is intended
            for technical and research review rather than direct clinical decision-making.
            """,
            normal,
        )
    )
    story.append(Spacer(1, 10))

    tech_table_data = [
        ["Component", "Details"],
        ["Model Architecture", "ResNet-18 backbone with 4-class classification head"],
        ["Input Size", "224 × 224, 3-channel RGB, normalized (ImageNet-style)"],
        [
            "Output Classes",
            "MildDemented, ModerateDemented, NonDemented, VeryMildDemented",
        ],
        [
            "Explainability Method",
            "Grad-CAM++ applied to the final convolutional block.",
        ],
        [
            "Output Artefacts",
            "Per-class probability vector and corresponding saliency heatmap.",
        ],
    ]

    tech_table = Table(tech_table_data, colWidths=[170, 340])
    tech_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
            ]
        )
    )
    story.append(tech_table)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Usage Guidance", h3))
    story.append(
        Paragraph(
            """
            • The model is designed as a decision-support tool and is not a standalone
              diagnostic instrument.<br/>
            • Predictions should always be confirmed with clinical examination, patient
              history, and other imaging modalities as needed.<br/>
            • Model behavior may vary outside of the data distribution it was trained on.
            """,
            normal,
        )
    )

    story.append(PageBreak())

    # ==========================================================
    # PAGE 4 — EXPLAINABILITY GUIDE
    # ==========================================================
    story.append(Paragraph("Explainability Guide – Grad-CAM++", h1))
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            """
            Grad-CAM++ is a gradient-based explanation technique that highlights
            image regions most influential for a given class prediction. Below is
            a conceptual, non-mathematical overview of how it operates.
            """,
            normal,
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("High-Level Steps", h2))
    story.append(
        Paragraph(
            """
            1. The MRI is passed through the convolutional layers of the network to
               obtain feature maps.<br/>
            2. Gradients of the target class score are computed with respect to these
               feature maps.<br/>
            3. Grad-CAM++ refines the weighting of each feature map using higher-order
               gradient terms, improving localization over standard Grad-CAM.<br/>
            4. The weighted combination of feature maps is upsampled to the input
               resolution to form the heatmap.<br/>
            5. The heatmap is overlayed on the original MRI to visualize focus regions.
            """,
            normal,
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("Interpretation Notes", h2))
    story.append(
        Paragraph(
            """
            • Saliency highlights correlation, not causation.<br/>
            • Bright regions show where the network “looked” more, but not necessarily
              why pathology is present.<br/>
            • Comparing multiple scans and stages over time can provide trends
              complementary to clinician assessment.
            """,
            normal,
        )
    )

    story.append(PageBreak())

    # ==========================================================
    # PAGE 5 — SYSTEM METADATA
    # ==========================================================
    story.append(Paragraph("System Metadata", h1))
    story.append(Spacer(1, 10))

    meta_table_data = [
        ["Report ID", report_id],
        ["Generated On", datetime.now().strftime("%d %b %Y • %H:%M:%S")],
        ["XAI Engine", "Awareness Assist™ – Grad-CAM++ Module"],
        ["Model Family", "ResNet-18 CNN"],
        ["Deployment Mode", "Local / On-device"],
        ["PDF Layout Version", "v4 (Hybrid Clinical + Technical)"],
    ]

    meta_table = Table(meta_table_data, colWidths=[170, 340])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f9fafb")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 16))

    story.append(
        Paragraph(
            """
            <i>This metadata section is intended for engineering, research, and audit
            traceability. It should normally not be included in patient-facing
            documentation unless explicitly required.</i>
            """,
            small,
        )
    )

    # -----------------------------------------
    # Build PDF with decorated pages
    # -----------------------------------------
    doc.build(
        story,
        onFirstPage=decorated_page,
        onLaterPages=decorated_page,
    )

    return output_path
