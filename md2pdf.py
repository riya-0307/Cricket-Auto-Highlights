"""Minimal Markdown -> PDF (reportlab): headings, paragraphs, **bold**, `code`, bullets, numbered lists,
pipe tables, fenced code blocks, images ![cap](path), horizontal rules.  usage: python md2pdf.py in.md out.pdf"""
import re, sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle, HRFlowable)
src, dst = Path(sys.argv[1]), sys.argv[2]
INK, MUTED, ACC, RULE, HEAD = colors.HexColor("#1d2330"), colors.HexColor("#5b6475"), colors.HexColor("#1f5fbf"), colors.HexColor("#d5dae3"), colors.HexColor("#eef2f8")
ss = getSampleStyleSheet()
S = {
    "body": ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=5),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=INK, spaceAfter=8, spaceBefore=4),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=ACC, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=8, spaceAfter=4),
    "cell": ParagraphStyle("c", fontName="Helvetica", fontSize=7.8, leading=10, textColor=INK, alignment=TA_LEFT),
    "cellh": ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=7.8, leading=10, textColor=INK),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=6.6, leading=8, textColor=INK, backColor=HEAD, borderPadding=4),
    "cap": ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8, leading=10, textColor=MUTED, spaceAfter=8),
}
def inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"`([^`]+)`", r"<font face='Courier' color='#1f5fbf'>\1</font>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<link href='\2' color='#1f5fbf'>\1</link>", t)
    return t
W = A4[0] - 30 * mm
lines = src.read_text().splitlines(); out = []; i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith("```"):
        j = i + 1
        while j < len(lines) and not lines[j].startswith("```"): j += 1
        out.append(Preformatted("\n".join(lines[i + 1:j]), S["code"])); out.append(Spacer(1, 6)); i = j + 1; continue
    if re.match(r"^\s*\|", l):
        rows = []
        while i < len(lines) and re.match(r"^\s*\|", lines[i]):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c): rows.append(cells)
            i += 1
        n = max(len(r) for r in rows); rows = [r + [""] * (n - len(r)) for r in rows]
        lens = [max(max(len(r[k]) for r in rows), 9) for k in range(n)]; tot = sum(min(x, 60) + 4 for x in lens)
        cw = [W * (min(x, 60) + 4) / tot for x in lens]
        data = [[Paragraph(inline(c), S["cellh" if r == 0 else "cell"]) for c in row] for r, row in enumerate(rows)]
        tb = Table(data, colWidths=cw, repeatRows=1)
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                                ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        out.append(tb); out.append(Spacer(1, 7)); continue
    m = re.match(r"^!\[(.*?)\]\((.+?)\)", l)
    if m:
        p = (src.parent / m.group(2)).resolve(); im = Image(str(p)); r = im.imageHeight / im.imageWidth
        w = min(W, im.imageWidth * 0.75); im.drawWidth, im.drawHeight = w, w * r
        out.append(KeepTogether([im, Paragraph(inline(m.group(1)), S["cap"])])); i += 1; continue
    if re.match(r"^\s*[-*] ", l) or re.match(r"^\s*\d+\. ", l):
        num = bool(re.match(r"^\s*\d+\. ", l)); items = []
        while i < len(lines) and (re.match(r"^\s*[-*] ", lines[i]) or re.match(r"^\s*\d+\. ", lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
            t = re.sub(r"^\s*([-*]|\d+\.) ", "", lines[i])
            if lines[i].startswith("  ") and not re.match(r"^\s*([-*]|\d+\.) ", lines[i]) and items: items[-1] += " " + t.strip()
            else: items.append(t)
            i += 1
        out.append(ListFlowable([ListItem(Paragraph(inline(t), S["body"]), leftIndent=12) for t in items],
                                bulletType="1" if num else "bullet", start="1" if num else None, leftIndent=12, bulletFontSize=7))
        continue
    if l.startswith("# "): out.append(Paragraph(inline(l[2:]), S["h1"]))
    elif l.startswith("## "): out.append(Paragraph(inline(l[3:]), S["h2"]))
    elif l.startswith("### "): out.append(Paragraph(inline(l[4:]), S["h3"]))
    elif l.strip() == "---": out.append(HRFlowable(width="100%", color=RULE, thickness=0.6, spaceBefore=4, spaceAfter=6))
    elif l.strip() == "<pagebreak>": out.append(PageBreak())
    elif l.strip():
        para = [l]
        while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||```|!\[|\s*[-*] |\s*\d+\. |---|<pagebreak>)", lines[i + 1]):
            i += 1; para.append(lines[i])
        out.append(Paragraph(inline(" ".join(para)), S["body"]))
    i += 1
title = next((x[2:] for x in lines if x.startswith("# ")), src.stem)
def deco(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUTED)
    c.drawString(15 * mm, 10 * mm, title[:90]); c.drawRightString(A4[0] - 15 * mm, 10 * mm, f"page {d.page}"); c.restoreState()
SimpleDocTemplate(dst, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                  title=title, author="Frame Classifier project").build(out, onFirstPage=deco, onLaterPages=deco)
print("wrote", dst)
