"""Build Theory_Assignment_4.pdf and .docx from Theory_Assignment_4.html.
Usage: .venv/bin/python build.py   (needs weasyprint, python-docx, pypdf)
Missing figures in figures/ are shown as dashed boxes of the same height."""
import re, sys
from html.parser import HTMLParser
from pathlib import Path

D = Path(__file__).parent
SRC = D / "Theory_Assignment_4.html"


def resolved_html():
    h = SRC.read_text(encoding="utf-8")
    def fix(m):
        f, n = m.group(1), m.group(2)
        if (D / "figures" / f).exists():
            return m.group(0)
        return f'<div class="fig" data-file="{f}">Figure {n}: insert {f}</div>'
    return re.sub(r'<div class="fig" data-file="([^"]+)"><img [^>]*alt="Figure (\d)[^>]*></div>', fix, h)


def build_pdf():
    from weasyprint import HTML
    out = D / "Theory_Assignment_4.pdf"
    HTML(string=resolved_html(), base_url=str(D)).write_pdf(str(out))
    from pypdf import PdfReader
    n = len(PdfReader(str(out)).pages)
    print("PDF pages:", n)
    if n > 3:
        print("WARNING: more than 3 pages")


class P(HTMLParser):
    def __init__(s):
        super().__init__(); s.blocks = []; s.cur = None; s.fmt = []; s.row = None; s.tbl = None; s.cell = None; s.inbody = False
    def handle_starttag(s, t, a):
        a = dict(a)
        if t == "body": s.inbody = True
        if t in ("h1", "h2", "p"): s.cur = (t, a.get("class", ""), [])
        elif t == "table": s.tbl = []
        elif t == "tr": s.row = []
        elif t in ("td", "th"): s.cell = (t, [])
        elif t in ("b", "span"):
            s.fmt.append("b" if t == "b" else ("ph" if "ph" in a.get("class", "") else ""))
        elif t == "img": s.blocks.append(("img", a.get("src"), a.get("alt")))
    def handle_endtag(s, t):
        if t in ("h1", "h2", "p") and s.cur:
            s.blocks.append(s.cur); s.cur = None
        elif t in ("td", "th"):
            s.row.append(s.cell); s.cell = None
        elif t == "tr": s.tbl.append(s.row)
        elif t == "table": s.blocks.append(("table", s.tbl)); s.tbl = None
        elif t in ("b", "span"): s.fmt.pop()
    def handle_data(s, d):
        tgt = s.cell[1] if s.cell else (s.cur[2] if s.cur else None)
        if tgt is not None and d.strip() != "" or (tgt is not None and d == " "):
            tgt.append((d, tuple(x for x in s.fmt if x)))


def build_docx():
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_COLOR_INDEX
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    p = P(); p.feed(SRC.read_text(encoding="utf-8"))
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2)
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
    st.paragraph_format.space_after = Pt(3); st.paragraph_format.space_before = Pt(0)

    def runs(par, items, size=None):
        for txt, f in items:
            r = par.add_run(txt)
            if size: r.font.size = Pt(size)
            if "b" in f: r.bold = True
            if "ph" in f: r.font.highlight_color = WD_COLOR_INDEX.YELLOW

    fig_done = False
    for b in p.blocks:
        k = b[0]
        if k in ("h1", "h2", "p"):
            par = doc.add_paragraph(); runs(par, b[2], 12 if k == "h1" else (10.5 if k == "h2" else 8.5 if b[1] == "cap" else None))
            if k != "p" :
                for r in par.runs: r.bold = True
        elif k == "table":
            rows = b[1]; t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
            for i, row in enumerate(rows):
                for j, (ct, items) in enumerate(row):
                    c = t.cell(i, j); par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(0)
                    runs(par, items, 8)
                    if ct == "th":
                        for r in par.runs: r.bold = True
                        sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E6E6E6")
                        c._tc.get_or_add_tcPr().append(sh)
        elif k == "img":
            if not fig_done:
                t = doc.add_table(rows=2, cols=2); fig_done = True; p.figtbl = t; p.fi = 0
            col = p.fi; p.fi += 1
            path = D / b[1]
            c = p.figtbl.cell(0, col).paragraphs[0]
            if path.exists():
                c.add_run().add_picture(str(path), width=Cm(8.3))
            else:
                c.add_run(re.sub(r"^Figure (\d): insert", r"Figure \1: insert", b[2])).font.highlight_color = WD_COLOR_INDEX.YELLOW
                c.add_run("\n\n\n\n")
            cap = "Figure %d. %s" % (col + 1, ["Validation QWK, accuracy and missed referable cases for all experiments.", "Grad-CAM of the five largest test errors."][col])
            q = p.figtbl.cell(1, col).paragraphs[0]; q.add_run(cap).font.size = Pt(8)
    doc.save(str(D / "Theory_Assignment_4.docx"))
    print("DOCX written")


if __name__ == "__main__":
    build_pdf(); build_docx()
