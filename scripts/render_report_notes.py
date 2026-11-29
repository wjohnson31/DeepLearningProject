"""Render the editable midpoint notes as a bookmarked, printable PDF.

Uses the local Pandoc executable and optional ReportLab/Pillow packages.
One-off document dependencies may be installed under tmp/report_notes_dependencies;
they are not model-training dependencies and do not change pyproject.toml.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp/report_notes_dependencies"))
os.environ["MPLCONFIGDIR"] = str(ROOT / "tmp/report_notes_matplotlib")

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem,
    LongTable, PageBreak, PageTemplate, Paragraph, Spacer, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

INK = colors.HexColor("#172c40")
TEAL = colors.HexColor("#087f8c")
LIGHT = colors.HexColor("#edf4f8")
WIDTH = letter[0] - 96


def register_fonts():
    fonts = Path("C:/Windows/Fonts")
    for name, filename in (
        ("Notes", "arial.ttf"), ("Notes-Bold", "arialbd.ttf"),
        ("Notes-Italic", "ariali.ttf"), ("Notes-BoldItalic", "arialbi.ttf"),
        ("NotesCode", "consola.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("Notes", normal="Notes", bold="Notes-Bold",
                                 italic="Notes-Italic", boldItalic="Notes-BoldItalic")


def plain(nodes):
    result = []
    for node in nodes:
        kind, value = node["t"], node.get("c")
        if kind == "Str":
            result.append(value)
        elif kind in ("Space", "SoftBreak", "LineBreak"):
            result.append(" ")
        elif kind in ("Code", "Math"):
            result.append(value[1])
        elif kind in ("Link", "Image"):
            result.append(plain(value[1]))
        elif kind in ("Strong", "Emph", "Strikeout", "SmallCaps", "Superscript", "Subscript"):
            result.append(plain(value))
        elif kind == "Quoted":
            result.append(plain(value[1]))
    return "".join(result)


class NotesDocument(BaseDocTemplate):
    def afterFlowable(self, flowable):
        heading = getattr(flowable, "notes_heading", None)
        if heading:
            level, label, key = heading
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(label, key, level=level, closed=False)
            if level == 0:
                self.notify("TOCEntry", (0, label, self.page, key))


class Renderer:
    def __init__(self, source):
        self.source = source
        self.counter = 0
        self.math_images = []
        self.styles = getSampleStyleSheet()
        self.styles.add(ParagraphStyle(
            "NotesBody", fontName="Notes", fontSize=9.6, leading=13.7,
            textColor=INK, spaceAfter=7, allowWidows=0, allowOrphans=0,
            splitLongWords=True))
        self.styles.add(ParagraphStyle(
            "NotesTitle", parent=self.styles["NotesBody"], fontName="Notes-Bold",
            fontSize=23, leading=28, spaceAfter=18))
        self.styles.add(ParagraphStyle(
            "NotesSection", parent=self.styles["NotesBody"], fontName="Notes-Bold",
            fontSize=15, leading=19, textColor=TEAL, spaceBefore=15,
            spaceAfter=9, keepWithNext=True))
        self.styles.add(ParagraphStyle(
            "NotesSubsection", parent=self.styles["NotesBody"], fontName="Notes-Bold",
            fontSize=11.2, leading=15, spaceBefore=11, spaceAfter=6, keepWithNext=True))
        self.styles.add(ParagraphStyle(
            "NotesCell", parent=self.styles["NotesBody"], fontSize=8.2, leading=11,
            spaceAfter=0, allowWidows=1, allowOrphans=1))
        self.styles.add(ParagraphStyle(
            "NotesCodeBlock", parent=self.styles["NotesBody"], fontName="NotesCode",
            fontSize=7.7, leading=11, backColor=LIGHT, borderPadding=7,
            spaceBefore=3, spaceAfter=10, splitLongWords=True))
        self.styles.add(ParagraphStyle(
            "NotesQuote", parent=self.styles["NotesBody"], leftIndent=12,
            borderPadding=8, backColor=LIGHT))

    def inline(self, nodes):
        parts = []
        for node in nodes:
            kind, value = node["t"], node.get("c")
            if kind == "Str":
                # Arial lacks Pandoc's task-list ballot glyph; keep checklists
                # printable and text-extractable without a missing-glyph box.
                parts.append(escape(value.replace("☐", "[ ]").replace("☑", "[x]")))
            elif kind in ("Space", "SoftBreak"):
                parts.append(" ")
            elif kind == "LineBreak":
                parts.append("<br/>")
            elif kind == "Strong":
                parts.append("<b>" + self.inline(value) + "</b>")
            elif kind == "Emph":
                parts.append("<i>" + self.inline(value) + "</i>")
            elif kind == "Code":
                parts.append('<font name="NotesCode" size="8">' + escape(value[1]) + "</font>")
            elif kind == "Link":
                target = value[2][0]
                if "://" not in target and not target.startswith("#"):
                    target = (self.source.parent / target).resolve().as_uri()
                parts.append('<link href="' + escape(target, {'"': '&quot;'})
                             + '" color="#087f8c">' + self.inline(value[1]) + "</link>")
            elif kind == "Math":
                parts.append('<font name="NotesCode" size="8">' + escape(value[1]) + "</font>")
            elif kind == "Quoted":
                parts.append('“' + self.inline(value[1]) + '”')
            elif kind in ("Superscript", "Subscript"):
                tag = "super" if kind == "Superscript" else "sub"
                parts.append(f"<{tag}>" + self.inline(value) + f"</{tag}>")
            elif kind == "Image":
                parts.append(escape(plain(value[1])))
            else:
                raise ValueError(f"Unsupported inline element: {kind}")
        return "".join(parts)

    def equation(self, latex):
        from matplotlib.font_manager import FontProperties
        from matplotlib.mathtext import math_to_image
        data = io.BytesIO()
        math_to_image("$" + latex + "$", data, prop=FontProperties(size=11),
                      dpi=220, format="png", color="#172c40")
        self.math_images.append(data)
        data.seek(0)
        with PillowImage.open(data) as image:
            width, height = image.size
        data.seek(0)
        scale = min(72 / 220, (WIDTH - 20) / width)
        result = Image(data, width=width * scale, height=height * scale)
        result.hAlign = "CENTER"
        return [Spacer(1, 6), result, Spacer(1, 12)]

    def table(self, content):
        _, _, colspecs, head, bodies, foot = content
        rows = head[1] + [row for body in bodies for row in (body[2] + body[3])] + foot[1]
        cells = []
        lengths = [12] * len(colspecs)
        for row in rows:
            formatted = []
            for i, cell in enumerate(row[1]):
                blocks = cell[4]
                text = "<br/>".join(self.inline(block["c"]) for block in blocks
                                    if block["t"] in ("Para", "Plain"))
                raw = " ".join(plain(block["c"]) for block in blocks
                               if block["t"] in ("Para", "Plain"))
                lengths[i] = max(lengths[i], min(100, len(raw)))
                formatted.append(Paragraph(text, self.styles["NotesCell"]))
            cells.append(formatted)
        weights = [math.sqrt(value) for value in lengths]
        widths = [WIDTH * weight / sum(weights) for weight in weights]
        result = LongTable(cells, colWidths=widths, repeatRows=len(head[1]), hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, len(head[1]) - 1), LIGHT),
            ("LINEBELOW", (0, 0), (-1, len(head[1]) - 1), .7, TEAL),
            ("LINEBELOW", (0, len(head[1])), (-1, -1), .25, colors.HexColor("#d8e2eb")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return [result, Spacer(1, 10)]

    def blocks(self, nodes):
        result = []
        for node in nodes:
            kind, value = node["t"], node.get("c")
            if kind == "Header":
                level, _, text = value
                if level == 1:
                    result.append(Paragraph(self.inline(text), self.styles["NotesTitle"]))
                else:
                    self.counter += 1
                    style = "NotesSection" if level == 2 else "NotesSubsection"
                    paragraph = Paragraph(self.inline(text), self.styles[style])
                    paragraph.notes_heading = (min(level - 2, 1), plain(text), f"section-{self.counter}")
                    result.append(paragraph)
            elif kind in ("Para", "Plain"):
                if len(value) == 1 and value[0]["t"] == "Math" and value[0]["c"][0]["t"] == "DisplayMath":
                    result.extend(self.equation(value[0]["c"][1]))
                elif len(value) == 1 and value[0]["t"] == "Image":
                    image_data = value[0]["c"]
                    path = (self.source.parent / image_data[2][0]).resolve()
                    with PillowImage.open(path) as image:
                        width, height = image.size
                    scale = min(WIDTH / width, 300 / height)
                    picture = Image(str(path), width=width * scale, height=height * scale)
                    caption = Paragraph(self.inline(image_data[1]), self.styles["NotesCell"])
                    result.append(KeepTogether([Spacer(1, 4), picture, Spacer(1, 5), caption, Spacer(1, 12)]))
                else:
                    result.append(Paragraph(self.inline(value), self.styles["NotesBody"]))
            elif kind in ("BulletList", "OrderedList"):
                items = value if kind == "BulletList" else value[1]
                result.append(ListFlowable(
                    [ListItem(self.blocks(item), leftIndent=12) for item in items],
                    bulletType="bullet" if kind == "BulletList" else "1",
                    start=None if kind == "BulletList" else value[0][0],
                    leftIndent=16, bulletFontName="Notes", bulletFontSize=8.5,
                    spaceAfter=5))
            elif kind == "Table":
                result.extend(self.table(value))
            elif kind == "CodeBlock":
                lines = escape(value[1]).replace(" ", "&#160;").replace("\n", "<br/>")
                result.append(Paragraph(lines, self.styles["NotesCodeBlock"]))
            elif kind == "BlockQuote":
                result.extend(self.blocks(value))
            elif kind == "HorizontalRule":
                result.append(Spacer(1, 10))
            else:
                raise ValueError(f"Unsupported block element: {kind}")
        return result


def footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d8e2eb"))
    canvas.line(48, 35, letter[0] - 48, 35)
    canvas.setFont("Notes", 7.5)
    canvas.setFillColor(INK)
    canvas.drawString(48, 23, "Midpoint report writing notes | TinyStories MoE")
    canvas.drawRightString(letter[0] - 48, 23, f"Page {document.page}")
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="docs/midterm_report_notes.md")
    parser.add_argument("--output", default="artifacts/person2/midterm_report_notes.pdf")
    args = parser.parse_args()
    source, output = (ROOT / args.source).resolve(), (ROOT / args.output).resolve()
    register_fonts()
    ast = json.loads(subprocess.run(
        ["pandoc", "--from=markdown+tex_math_dollars", "--to=json", str(source)],
        check=True, capture_output=True, encoding="utf-8").stdout)
    first_section = next(i for i, node in enumerate(ast["blocks"])
                         if node["t"] == "Header" and node["c"][0] == 2)
    renderer = Renderer(source)
    story = renderer.blocks(ast["blocks"][:first_section])
    story.append(Paragraph("Contents", renderer.styles["NotesSubsection"]))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle(
        "NotesTOC", fontName="Notes", fontSize=9.5, leading=16,
        textColor=INK, spaceBefore=2, rightIndent=20)]
    story.extend([toc, PageBreak()])
    story.extend(renderer.blocks(ast["blocks"][first_section:]))
    output.parent.mkdir(parents=True, exist_ok=True)
    document = NotesDocument(
        str(output), pagesize=letter, leftMargin=48, rightMargin=48,
        topMargin=43, bottomMargin=47, title="Midpoint Report: Complete Writing Notes",
        author="TinyStories MoE project", allowSplitting=True,
    )
    frame = Frame(48, 47, WIDTH, letter[1] - 90, leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="Notes", frames=[frame], onPage=footer))
    document.multiBuild(story)
    from pypdf import PdfReader
    pdf = PdfReader(output)
    text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    for required in ("5.75", "27/27", "H1", "H2", "H3", "Next Steps", "20,480,000", "Gradescope"):
        assert required in text, required
    for i, page in enumerate(pdf.pages, 1):
        assert len(page.extract_text() or "") > 100, f"Unexpected empty page {i}"
    print(json.dumps({
        "pdf": str(output), "pages": len(pdf.pages), "bytes": output.stat().st_size,
        "markdown_words": len(source.read_text(encoding="utf-8").split()),
        "display_equations": len(renderer.math_images),
        "pdf_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "text_extraction_and_content_checks": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
