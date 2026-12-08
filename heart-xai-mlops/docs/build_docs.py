"""Génère le rapport (PDF A4) et la présentation (PDF 16:9 + PPTX) à partir des sources HTML/Markdown.

    python docs/build_docs.py            # rapport + présentation
    python docs/build_docs.py --report   # rapport seul
    python docs/build_docs.py --slides   # présentation seule

Chaîne : Markdown -> HTML (gabarit + CSS d'impression) -> PDF via le moteur
Chromium de Microsoft Edge / Google Chrome en mode headless. La table des
matières est paginée en deux passes (repérage des titres dans le PDF avec
PyMuPDF). Les figures sont copiées depuis ``artifacts/`` et
``monitoring/reports/study/`` afin que ``docs/`` soit autonome.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
ASSETS = DOCS / "assets"
OUT = DOCS / "dist"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/usr/bin/chromium", "/usr/bin/google-chrome",
]
FIGURE_SOURCES = [ROOT / "artifacts" / "figures", ROOT / "monitoring" / "reports" / "study", ROOT / "monitoring" / "reports"]


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    raise SystemExit("Aucun navigateur Chromium trouvé (Edge/Chrome) pour l'export PDF.")


def copy_figures() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for src in FIGURE_SOURCES:
        if src.exists():
            for png in src.glob("*.png"):
                shutil.copy2(png, ASSETS / png.name)


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        cmd = [browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
               f"--user-data-dir={profile}", "--run-all-compositor-stages-before-draw",
               "--virtual-time-budget=10000", f"--print-to-pdf={pdf_path}", html_path.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    if not pdf_path.exists():
        raise SystemExit(f"Export PDF échoué : {pdf_path}")


def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text).lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return re.sub(r"[\s]+", "-", text).strip("-")


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def build_report() -> Path:
    import markdown

    src = (DOCS / "rapport" / "rapport.md").read_text(encoding="utf-8")
    body = markdown.markdown(src, extensions=["tables", "attr_list", "md_in_html", "fenced_code", "footnotes",
                                              "sane_lists", "toc"],
                             extension_configs={"toc": {"slugify": lambda t, sep: slugify(t)}})
    headings = re.findall(r'<h([12]) id="([^"]+)">(.*?)</h\1>', body)
    template = (DOCS / "rapport" / "template.html").read_text(encoding="utf-8")
    css = (DOCS / "rapport" / "report.css").read_text(encoding="utf-8")

    def render(pages: dict[str, int]) -> str:
        items = []
        for level, hid, text in headings:
            if hid in ("table-des-matieres",):
                continue
            label = re.sub(r"<[^>]+>", "", text)
            page = pages.get(hid, "")
            items.append(f'<li class="toc-l{level}"><a href="#{hid}"><span>{label}</span>'
                         f'<span class="dots"></span><span class="pg">{page}</span></a></li>')
        toc = "<ul class=\"toc\">" + "\n".join(items) + "</ul>"
        return template.replace("{{CSS}}", css).replace("{{TOC}}", toc).replace("{{BODY}}", body)

    OUT.mkdir(parents=True, exist_ok=True)
    html_path = DOCS / "rapport" / "rapport.html"
    pdf_path = OUT / "Rapport_MLOps_XAI_Risque_Cardiaque.pdf"
    html_path.write_text(render({}), encoding="utf-8")
    print_pdf(html_path, pdf_path)

    # 2e passe : numéros de page de la table des matières
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(pdf_path)
        texts = [doc[i].get_text() for i in range(len(doc))]
        doc.close()
        pages = {}
        start = 2  # ignorer couverture + sommaire
        for level, hid, text in headings:
            label = html.unescape(re.sub(r"<[^>]+>", "", text)).strip()
            probe = label[:40]
            for i in range(start, len(texts)):
                if probe in texts[i].replace("\n", " "):
                    pages[hid] = i + 1
                    start = i
                    break
        html_path.write_text(render(pages), encoding="utf-8")
        print_pdf(html_path, pdf_path)
    except ImportError:
        print("PyMuPDF absent : sommaire sans numéros de page.")
    print(f"Rapport -> {pdf_path}")
    return pdf_path


# --------------------------------------------------------------------------- #
# Présentation
# --------------------------------------------------------------------------- #
def build_slides() -> Path:
    html_path = DOCS / "presentation" / "slides.html"
    pdf_path = OUT / "Presentation_MLOps_XAI_Risque_Cardiaque.pdf"
    print_pdf(html_path, pdf_path)
    print(f"Présentation PDF -> {pdf_path}")
    try:
        import fitz
        from pptx import Presentation
        from pptx.util import Emu

        notes = {}
        notes_file = DOCS / "presentation" / "notes.md"
        if notes_file.exists():
            for block in re.split(r"^## ", notes_file.read_text(encoding="utf-8"), flags=re.M)[1:]:
                head, _, text = block.partition("\n")
                m = re.match(r"(\d+)", head.strip())
                if m:
                    notes[int(m.group(1))] = text.strip()

        titles = [html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
                  for t in re.findall(r"<h1[^>]*>(.*?)</h1>", html_path.read_text(encoding="utf-8"), flags=re.S)]
        img_dir = OUT / "slides_png"
        shutil.rmtree(img_dir, ignore_errors=True)
        img_dir.mkdir(parents=True)
        doc = fitz.open(pdf_path)
        prs = Presentation()
        prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 16:9 (13,333 x 7,5 in)
        blank = prs.slide_layouts[6]
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=200)
            png = img_dir / f"slide-{i:02d}.png"
            pix.save(png)
            slide = prs.slides.add_slide(blank)
            pic = slide.shapes.add_picture(str(png), 0, 0, width=prs.slide_width, height=prs.slide_height)
            pic.name = f"Diapositive {i}"
            title = titles[i - 1] if i <= len(titles) else f"Diapositive {i}"
            pic._element.nvPicPr.cNvPr.set("descr", f"Diapositive {i} : {title}")
            if i in notes:
                slide.notes_slide.notes_text_frame.text = notes[i]
        doc.close()
        pptx_path = OUT / "Presentation_MLOps_XAI_Risque_Cardiaque.pptx"
        prs.save(pptx_path)
        print(f"Présentation PPTX -> {pptx_path}")
    except ImportError as exc:
        print(f"PPTX non généré ({exc})")
    return pdf_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--slides", action="store_true")
    args = parser.parse_args(argv)
    both = not (args.report or args.slides)
    copy_figures()
    if args.report or both:
        build_report()
    if args.slides or both:
        build_slides()
    return 0


if __name__ == "__main__":
    sys.exit(main())
