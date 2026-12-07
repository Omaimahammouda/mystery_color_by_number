"""Mise en page : PDF vectoriel (chiffres + palette) et aperçu PNG."""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import mm
from engine import DPI, line_image, font_px, solution_image

PAGES = {"A4": (210 * mm, 297 * mm), "US Letter / KDP 8.5x11": (8.5 * 72, 11 * 72)}
MARGIN = 12 * mm
PAL_H = 20 * mm


def picture_box_px(page):
    pw, ph = PAGES[page]
    w = pw - 2 * MARGIN
    h = ph - 2 * MARGIN - PAL_H
    return int(w / 72 * DPI), int(h / 72 * DPI)


def _pal_rows(k):
    return 1 if k <= 12 else 2


def _draw_palette_pdf(c, palette, pw, y_top):
    k = len(palette)
    rows = _pal_rows(k)
    per = int(np.ceil(k / rows))
    sw = 7.5 * mm if rows == 1 else 6.5 * mm
    gap = 4.2 * mm
    unit = sw + gap + 4 * mm
    for r in range(rows):
        items = list(range(r * per, min(k, (r + 1) * per)))
        total = len(items) * unit
        x = (pw - total) / 2 + 4 * mm
        y = y_top - (r + 1) * (sw + 2.5 * mm)
        for i in items:
            rr, gg, bb = [v / 255 for v in palette[i]]
            c.setFillColorRGB(0.2, 0.2, 0.2)
            c.setFont("Helvetica-Bold", 9)
            c.drawRightString(x - 1.2 * mm, y + sw / 2 - 3, str(i + 1))
            c.setFillColorRGB(rr, gg, bb)
            c.setStrokeColorRGB(0.55, 0.55, 0.55)
            c.setLineWidth(0.4)
            c.roundRect(x, y, sw, sw, 1.2 * mm, stroke=1, fill=1)
            x += unit


TXT = {
    "FR": dict(test="Test des couleurs", test_sub="Essaie chaque crayon ou feutre ici avant de commencer.",
               sol="Solutions", motif="Motif", how="Comment colorier",
               tips=["Repère le numéro dans chaque zone.",
                     "Colorie la zone avec la couleur du même numéro (palette en bas de page).",
                     "Avance zone par zone : l'image apparaît peu à peu.",
                     "Glisse une feuille sous la page si tu utilises des feutres.",
                     "Les solutions en couleur sont à la fin du livre."]),
    "EN": dict(test="Color test", test_sub="Try each pencil or marker here before you start.",
               sol="Solutions", motif="Picture", how="How to color",
               tips=["Find the number in each area.",
                     "Color it with the matching numbered color (palette at the bottom of the page).",
                     "Work area by area: the picture slowly appears.",
                     "Slip a sheet under the page if you use markers.",
                     "The colored solutions are at the end of the book."]),
}


def _page_no(c, pw, n):
    c.setFillColorRGB(0.45, 0.45, 0.45)
    c.setFont("Helvetica", 8)
    c.drawCentredString(pw / 2, 6 * mm, str(n))


def _intro_page(c, pw, ph, palette, txt, title):
    y = ph - 30 * mm
    if title:
        c.setFillColorRGB(0.12, 0.12, 0.12)
        c.setFont("Helvetica-Bold", 24)
        c.drawCentredString(pw / 2, y, title)
        y -= 16 * mm
    c.setFillColorRGB(0.15, 0.15, 0.15)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(MARGIN + 8 * mm, y, txt["how"])
    y -= 9 * mm
    c.setFont("Helvetica", 11)
    for i, tip in enumerate(txt["tips"], 1):
        c.drawString(MARGIN + 8 * mm, y, f"{i}.  {tip}")
        y -= 7.5 * mm
    y -= 10 * mm
    c.setFont("Helvetica-Bold", 15)
    c.drawString(MARGIN + 8 * mm, y, txt["test"])
    y -= 6.5 * mm
    c.setFont("Helvetica", 10)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.drawString(MARGIN + 8 * mm, y, txt["test_sub"])
    y -= 8 * mm
    cols = 6
    bw = (pw - 2 * MARGIN - 16 * mm) / cols
    bh = 16 * mm
    for i, rgb in enumerate(palette):
        r, k = divmod(i, cols)
        x = MARGIN + 8 * mm + k * bw
        yy = y - (r + 1) * (bh + 4 * mm)
        c.setStrokeColorRGB(0.6, 0.6, 0.6)
        c.setLineWidth(0.6)
        c.rect(x + 2 * mm, yy, bw - 4 * mm, bh, stroke=1, fill=0)
        rr, gg, bb = [v / 255 for v in rgb]
        c.setFillColorRGB(rr, gg, bb)
        c.roundRect(x + 3 * mm, yy + bh - 7 * mm, 6 * mm, 6 * mm, 1 * mm, stroke=0, fill=1)
        c.setFillColorRGB(0.2, 0.2, 0.2)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(x + 10.5 * mm, yy + bh - 5.5 * mm, str(i + 1))


def build_pdf(results, page="A4", line_w=3, line_gray=70, num_gray=0.33, with_solution=True,
              title=None, lang="FR", blank_backs=False, intro=True, page_numbers=True):
    txt = TXT[lang]
    pw, ph = PAGES[page]
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(pw, ph))
    if title:
        c.setTitle(title)
    s = 72.0 / DPI
    pn = [1]

    def end_page(number=True):
        if page_numbers and number:
            _page_no(c, pw, pn[0])
        c.showPage()
        pn[0] += 1

    def blank():
        if blank_backs:
            c.showPage()
            pn[0] += 1

    if intro:
        allpal = max((r["palette"] for r in results), key=len)
        _intro_page(c, pw, ph, allpal, txt, title)
        end_page(False)
        blank()
    for res in results:
        W, H = res["W"], res["H"]
        iw, ih = W * s, H * s
        x0 = (pw - iw) / 2
        y0 = PAL_H + MARGIN + (ph - 2 * MARGIN - PAL_H - ih) / 2
        lines = Image.fromarray(line_image(res, line_w, line_gray), "L")
        c.drawImage(ImageReader(lines), x0, y0, iw, ih)
        c.setStrokeColorRGB(0.3, 0.3, 0.3)
        c.setLineWidth(0.9)
        c.rect(x0, y0, iw, ih, stroke=1, fill=0)
        c.setFillColorRGB(num_gray, num_gray, num_gray)
        for i in range(len(res["xs"])):
            fs = font_px(res, i) * s
            c.setFont("Helvetica", fs)
            c.drawCentredString(x0 + res["xs"][i] * s, y0 + (H - res["ys"][i]) * s - fs * 0.36,
                                str(int(res["col"][i]) + 1))
        _draw_palette_pdf(c, res["palette"], pw, PAL_H + MARGIN - 2 * mm)
        end_page()
        blank()
    if with_solution:
        per = 4
        gw = (pw - 2 * MARGIN - 8 * mm) / 2
        gh = (ph - 2 * MARGIN - 22 * mm) / 2
        for p0 in range(0, len(results), per):
            c.setFillColorRGB(0.12, 0.12, 0.12)
            c.setFont("Helvetica-Bold", 16)
            c.drawCentredString(pw / 2, ph - MARGIN - 6 * mm, txt["sol"])
            for j, res in enumerate(results[p0:p0 + per]):
                r, k = divmod(j, 2)
                sol = Image.fromarray(solution_image(res))
                sol.thumbnail((1200, 1200))
                sc = min(gw / sol.width, (gh - 8 * mm) / sol.height)
                w, h = sol.width * sc, sol.height * sc
                cx = MARGIN + k * (gw + 8 * mm) + gw / 2
                top = ph - MARGIN - 16 * mm - r * gh
                c.drawImage(ImageReader(sol), cx - w / 2, top - h, w, h)
                c.setFillColorRGB(0.3, 0.3, 0.3)
                c.setFont("Helvetica", 9)
                c.drawCentredString(cx, top - h - 4.5 * mm, f"{txt['motif']} {p0 + j + 1}")
            end_page()
    c.save()
    return buf.getvalue()


def preview_png(res, line_w=3, line_gray=70, num_gray=85, scale=1.0):
    """Aperçu raster de la page (traits + chiffres) pour l'app."""
    img = Image.fromarray(line_image(res, line_w, line_gray), "L").convert("RGB")
    d = ImageDraw.Draw(img)
    cache = {}
    for i in range(len(res["xs"])):
        fs = int(round(font_px(res, i)))
        if fs not in cache:
            try:
                cache[fs] = ImageFont.truetype("DejaVuSans.ttf", fs)
            except OSError:
                cache[fs] = ImageFont.load_default(size=fs)
        d.text((int(res["xs"][i]), int(res["ys"][i])), str(int(res["col"][i]) + 1),
               fill=(num_gray,) * 3, font=cache[fs], anchor="mm")
    if scale != 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return img
