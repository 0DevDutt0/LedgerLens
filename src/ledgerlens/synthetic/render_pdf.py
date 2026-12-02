"""Text-layer PDF renderer (reportlab). Uses the same layout as the raster pages.

rl_config.invariant = 1 gives repeatable bytes (fixed timestamps and IDs). It is a process-wide
setting, which is fine for a generator that only ever wants reproducible output.
"""

from __future__ import annotations

from io import BytesIO

from reportlab import rl_config
from reportlab.pdfgen import canvas

from ledgerlens.synthetic.fonts import pdf_font_name, register_fonts
from ledgerlens.synthetic.layout import LayoutResult


def render_pdf(layout: LayoutResult) -> bytes:
    register_fonts()
    rl_config.invariant = 1
    buffer = BytesIO()
    first = layout.pages[0]
    pdf = canvas.Canvas(buffer, pagesize=(first.width_pt, first.height_pt))
    for page in layout.pages:
        for run in page.runs:
            pdf.setFont(pdf_font_name(run.family, run.bold), run.size)
            pdf.drawString(run.x, page.height_pt - run.baseline, run.text)
        for rule in page.rules:
            pdf.line(rule.x0, page.height_pt - rule.y0, rule.x1, page.height_pt - rule.y1)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()
