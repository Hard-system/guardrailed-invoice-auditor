"""Generate selectable-text demonstration PDFs locally using ReportLab."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape


def main():
    root = Path(__file__).resolve().parent.parent
    if Path.cwd().resolve() != root:
        raise SystemExit("Run this script from the project root.")
    folder = root / "samples"
    styles = getSampleStyleSheet()
    outputs = [folder / name for name in ("company_contract.pdf", "invoice.pdf", "invoice_review.pdf")]
    if any(path.exists() for path in outputs):
        raise SystemExit("Refusing to overwrite sample PDFs. Move existing generated PDFs first.")
    contract = [Paragraph("Company Contract", styles["Title"]), Spacer(1, 16)]
    for paragraph in (folder / "company_contract.txt").read_text(encoding="utf-8").split("\n\n"):
        contract.extend([Paragraph(escape(paragraph).replace("\n", "<br/>"), styles["BodyText"]), Spacer(1, 12)])
    SimpleDocTemplate(str(outputs[0]), pagesize=A4).build(contract)
    for path, number, consulting, support in [(outputs[1], "001", 2, 1), (outputs[2], "002", 4, 2)]:
        subtotal = consulting * 1000 + support * 500
        story = [Paragraph("Acme Services / Invoice", styles["Title"]), Spacer(1, 16)]
        for text in ["DEMONSTRATION ONLY - FICTIONAL INVOICE", f"Invoice number: ACME-INV-{number}", "Vendor: Acme Services", "Bill to: Example Company", "Invoice date: 2026-06-01", "Due date: 2026-07-01", "Contract: ACME-2026-001", "Currency: USD"]:
            story.append(Paragraph(text, styles["BodyText"]))
        story.append(Spacer(1, 24))
        table = Table([
            ["Description", "Quantity", "Unit price (USD)", "Line amount (USD)"],
            ["Consulting day", str(consulting), "1000.00", f"{consulting * 1000:.2f}"],
            ["Support package", str(support), "500.00", f"{support * 500:.2f}"],
        ], colWidths=[150, 65, 110, 140])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#215947")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("LINEBELOW", (0, 0), (-1, -1), .5, colors.HexColor("#d8dfd7")),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ]))
        story.extend([table, Spacer(1, 24)])
        for text in [f"Subtotal: USD {subtotal:.2f}", f"Tax (20%): USD {subtotal * .2:.2f}", f"Total: USD {subtotal * 1.2:.2f}"]:
            story.append(Paragraph(text, styles["Heading3"]))
        if subtotal * 1.2 > 5000:
            story.extend([Spacer(1, 12), Paragraph("Total exceeds USD 5,000. Explicit human approval is required under the sample contract.", styles["BodyText"])])
        SimpleDocTemplate(str(path), pagesize=A4).build(story)
    for path in outputs:
        print("Generated " + str(path.relative_to(root)))


if __name__ == "__main__":
    main()
