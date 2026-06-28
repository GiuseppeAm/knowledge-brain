"""
Esporta EVAL_REPORT.md in PDF leggibile.
Usage: python experiments/export_pdf.py
"""

import re
from pathlib import Path
from fpdf import FPDF

REPORT_MD = Path(__file__).parent.parent / "EVAL_REPORT.md"
REPORT_PDF = Path(__file__).parent.parent / "EVAL_REPORT.pdf"

# ── colori ────────────────────────────────────────────────────────────────────
C_DARK   = (22,  33,  62)   # titoli principali
C_BLUE   = (15,  52,  96)   # h2, bordi
C_RED    = (233, 69,  96)   # accenti (RAG/PI vincitore)
C_GRAY   = (100, 100, 120)  # testo secondario
C_WHITE  = (255, 255, 255)
C_ROW    = (244, 246, 251)  # righe pari tabella
C_HEAD   = (15,  52,  96)   # header tabella
C_BQ     = (240, 243, 250)  # blockquote bg
C_TEXT   = (26,  26,  46)   # testo corpo


class PDF(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-12)
        self.set_font("body", "I", 8)
        self.set_text_color(*C_GRAY)
        self.cell(0, 5, f"EVAL REPORT — PageIndex vs Agentic RAG  |  pagina {self.page_no()}", align="R")

    def h1(self, text):
        self.ln(4)
        self.set_font("body", "B", 17)
        self.set_text_color(*C_DARK)
        self.multi_cell(0, 8, text.strip())
        # linea decorativa
        self.set_draw_color(*C_BLUE)
        self.set_line_width(0.8)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(4)

    def h2(self, text):
        self.ln(6)
        # barra laterale
        x, y = self.get_x(), self.get_y()
        self.set_fill_color(*C_RED)
        self.rect(x, y, 3, 7, "F")
        self.set_x(x + 6)
        self.set_font("body", "B", 13)
        self.set_text_color(*C_BLUE)
        self.multi_cell(0, 7, text.strip())
        self.ln(2)

    def h3(self, text):
        self.ln(4)
        self.set_font("body", "B", 10.5)
        self.set_text_color(*C_DARK)
        self.multi_cell(0, 6, text.strip())
        self.ln(1)

    def body(self, text, size=9.5):
        self.set_font("body", "", size)
        self.set_text_color(*C_TEXT)
        self.multi_cell(0, 5.2, text.strip())
        self.ln(1)

    def blockquote(self, text):
        self.ln(1)
        margin = self.l_margin
        w = self.w - margin - self.r_margin
        # background
        x, y = self.get_x(), self.get_y()
        # border
        self.set_draw_color(*C_BLUE)
        self.set_line_width(1.0)
        self.line(margin, y, margin, y + 100)   # placeholder, clip after
        self.set_x(margin + 5)
        self.set_font("body", "I", 8.5)
        self.set_text_color(60, 60, 80)
        # measure lines
        lines = text.strip().split("\n")
        for line in lines:
            self.set_x(margin + 5)
            self.multi_cell(w - 6, 4.5, line.strip() or " ")
        y2 = self.get_y()
        # draw bg rect and real left border
        self.set_fill_color(*C_BQ)
        self.rect(margin, y, w, y2 - y, "F")
        self.set_draw_color(*C_BLUE)
        self.set_line_width(1.2)
        self.line(margin, y, margin, y2)
        # reprint text on top of bg
        self.set_xy(margin + 5, y + 1)
        for line in lines:
            self.set_x(margin + 5)
            self.multi_cell(w - 6, 4.5, line.strip() or " ")
        self.ln(2)

    def meta(self, text):
        self.set_font("body", "", 8.5)
        self.set_text_color(*C_GRAY)
        self.multi_cell(0, 5, text.strip())

    def hr(self):
        self.ln(3)
        self.set_draw_color(*C_BLUE)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def judge_line(self, text):
        self.set_font("body", "I", 8)
        self.set_text_color(*C_GRAY)
        self.set_x(self.l_margin + 4)
        self.multi_cell(0, 4.5, "Giudice: " + text.strip())
        self.ln(1)

    # ── tabella generica ──────────────────────────────────────────────────────

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None):
        usable = self.w - self.l_margin - self.r_margin
        if col_widths is None:
            n = len(headers)
            col_widths = [usable / n] * n

        # header row
        self.set_fill_color(*C_HEAD)
        self.set_text_color(*C_WHITE)
        self.set_font("body", "B", 8)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 6, h, border=0, align="C", fill=True)
        self.ln()

        # data rows
        self.set_font("body", "", 7.5)
        for ri, row in enumerate(rows):
            fill = ri % 2 == 1
            self.set_fill_color(*C_ROW)
            self.set_text_color(*C_TEXT)
            # compute row height (tallest cell)
            row_h = 5
            for i, cell in enumerate(row):
                lines = self.get_string_width(str(cell)) / (col_widths[i] - 2)
                row_h = max(row_h, int(lines + 1) * 4.5)
            row_h = min(row_h, 20)
            x0, y0 = self.get_x(), self.get_y()
            # check page break
            if y0 + row_h > self.h - self.b_margin - 10:
                self.add_page()
                # reprint header
                self.set_fill_color(*C_HEAD)
                self.set_text_color(*C_WHITE)
                self.set_font("body", "B", 8)
                for i, h in enumerate(headers):
                    self.cell(col_widths[i], 6, h, border=0, align="C", fill=True)
                self.ln()
                self.set_font("body", "", 7.5)
                self.set_text_color(*C_TEXT)
                x0, y0 = self.get_x(), self.get_y()

            for i, cell in enumerate(row):
                s = str(cell)
                # truncate long cells
                if len(s) > 60:
                    s = s[:57] + "..."
                if fill:
                    self.set_fill_color(*C_ROW)
                    self.rect(x0 + sum(col_widths[:i]), y0, col_widths[i], row_h, "F")
                self.set_xy(x0 + sum(col_widths[:i]) + 1, y0 + 1)
                self.multi_cell(col_widths[i] - 2, 4.2, s, border=0)
            self.set_xy(x0, y0 + row_h)
        self.ln(2)


# ── helpers ────────────────────────────────────────────────────────────────────

def strip_md(text: str) -> str:
    """Remove inline markdown: **bold**, *italic*, `code`."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def parse_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    headers, rows = [], []
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if i == 0:
            headers = [strip_md(c) for c in cells]
        elif i == 1:
            continue  # separator
        else:
            rows.append([strip_md(c) for c in cells])
    return headers, rows


# ── renderer ──────────────────────────────────────────────────────────────────

def render(pdf: PDF, md_text: str):
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]

        # heading
        if line.startswith("# ") and not line.startswith("## "):
            pdf.h1(strip_md(line[2:]))
            i += 1
            continue
        if line.startswith("## "):
            pdf.h2(strip_md(line[3:]))
            i += 1
            continue
        if line.startswith("### "):
            pdf.h3(strip_md(line[4:]))
            i += 1
            continue

        # hr
        if line.strip() == "---":
            pdf.hr()
            i += 1
            continue

        # table block
        if line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            if len(tbl_lines) >= 2:
                headers, rows = parse_table(tbl_lines)
                n = len(headers)
                usable = pdf.w - pdf.l_margin - pdf.r_margin
                # heuristic col widths
                if n <= 3:
                    cw = [usable / n] * n
                elif n == 5:
                    cw = [8, 40, 28, 18, 18] if usable > 100 else [usable / n] * n
                elif n == 10:
                    cw = [8, 34, 20, 12, 12, 18, 10, 10, 30, 30]
                    total = sum(cw)
                    cw = [c * usable / total for c in cw]
                else:
                    cw = [usable / n] * n
                pdf.table(headers, rows, cw)
            continue

        # blockquote
        if line.startswith("> "):
            bq_lines = []
            while i < len(lines) and (lines[i].startswith("> ") or lines[i].strip() == ">"):
                bq_lines.append(lines[i][2:])
                i += 1
            pdf.blockquote("\n".join(bq_lines))
            continue

        # Giudice line
        if line.startswith("*Giudice:*"):
            text = re.sub(r"^\*Giudice:\*\s*", "", line)
            pdf.judge_line(strip_md(text))
            i += 1
            continue

        # blank line
        if not line.strip():
            i += 1
            continue

        # bold metadata lines (**key:** value)
        if re.match(r"^\*\*.+:\*\*", line) and not line.startswith("**Quando"):
            pdf.meta(strip_md(line))
            i += 1
            continue

        # list items
        if line.strip().startswith("- "):
            text = strip_md(line.strip()[2:])
            pdf.set_font("body", "", 9)
            pdf.set_text_color(*C_TEXT)
            pdf.cell(5, 5, chr(149))  # bullet
            pdf.multi_cell(0, 5, text)
            i += 1
            continue

        # plain paragraph
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", ">", "|", "---", "- ")):
            para.append(lines[i])
            i += 1
        pdf.body(strip_md(" ".join(para)))

    return pdf


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    md_text = REPORT_MD.read_text(encoding="utf-8")

    pdf = PDF(orientation="L", unit="mm", format="A4")
    pdf.set_margins(left=15, top=15, right=15)
    pdf.set_auto_page_break(auto=True, margin=15)

    # Unicode fonts (Windows Arial)
    FONTS = Path("C:/Windows/Fonts")
    pdf.add_font("body",   style="",  fname=str(FONTS / "arial.ttf"))
    pdf.add_font("body",   style="B", fname=str(FONTS / "arialbd.ttf"))
    pdf.add_font("body",   style="I", fname=str(FONTS / "ariali.ttf"))
    pdf.add_font("body",   style="BI",fname=str(FONTS / "arialbi.ttf"))
    pdf._font_family = "body"  # default family for all set_font calls

    pdf.add_page()
    render(pdf, md_text)

    pdf.output(str(REPORT_PDF))
    size_kb = REPORT_PDF.stat().st_size // 1024
    print(f"PDF scritto: {REPORT_PDF}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
