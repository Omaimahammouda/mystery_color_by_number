"""Pages pleines (300 dpi) : « To Color » et « Solution », assemblées en PDF KDP et en ZIP PNG."""
import io
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from engine import DPI, line_image, font_px, solution_image

# Formats KDP (pouces) ; marge de 0,85 po de chaque côté -> 8,5x11 = zone de contenu 6,8 x 9,3 po
BOOK_SIZES = {"8.5x11": (8.5, 11.0), "8x10": (8.0, 10.0), "8.5x8.5": (8.5, 8.5)}
MARGIN_IN = 0.85
PAL_IN = 0.72          # hauteur de la bande palette

SOLUTION_WORD = {"FR": "Solution", "EN": "Solution", "DE": "Lösung", "ES": "Solución", "IT": "Soluzione"}


def _px(inches):
    return int(round(inches * DPI))


def page_px(book):
    w, h = BOOK_SIZES[book]
    return _px(w), _px(h)


def picture_box_px(book):
    w, h = BOOK_SIZES[book]
    return _px(w - 2 * MARGIN_IN), _px(h - 2 * MARGIN_IN - PAL_IN)


def _font(size, bold=False):
    names = (["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
             ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _palette_strip(d, palette, x0, y0, w, h):
    k = len(palette)
    rows = 1 if k <= 12 else 2
    per = int(np.ceil(k / rows))
    sw = min(78, int(h / rows) - 22)
    unit = min(sw + 100, w // per)
    f = _font(int(sw * 0.5), bold=True)
    for r in range(rows):
        items = list(range(r * per, min(k, (r + 1) * per)))
        total = len(items) * unit
        x = x0 + (w - total) // 2 + (unit - sw) // 2 + int(sw * 0.35)
        y = y0 + (h - rows * (sw + 18)) // 2 + r * (sw + 18) + 9
        for i in items:
            d.text((x - 10, y + sw // 2), str(i + 1), fill=(25, 25, 25), font=f, anchor="rm")
            d.rounded_rectangle([x, y, x + sw, y + sw], 10, fill=tuple(int(v) for v in palette[i]),
                                outline=(120, 120, 120), width=2)
            x += unit


def _layout(res, book):
    PW, PH = page_px(book)
    m = _px(MARGIN_IN)
    pal_h = _px(PAL_IN)
    box_w, box_h = PW - 2 * m, PH - 2 * m - pal_h
    x0 = m + (box_w - res["W"]) // 2
    y0 = m + (box_h - res["H"]) // 2
    return PW, PH, m, pal_h, x0, y0


def to_color_page(res, book="8.5x11", line_w=3):
    PW, PH, m, pal_h, x0, y0 = _layout(res, book)
    page = Image.new("RGB", (PW, PH), "white")
    page.paste(Image.fromarray(line_image(res, line_w, 45), "L").convert("RGB"), (x0, y0))
    d = ImageDraw.Draw(page)
    d.rectangle([x0, y0, x0 + res["W"] - 1, y0 + res["H"] - 1], outline=(40, 40, 40), width=4)
    cache = {}
    for i in range(len(res["xs"])):
        fs = int(round(font_px(res, i)))
        if fs not in cache:
            cache[fs] = _font(fs)
        d.text((x0 + int(res["xs"][i]), y0 + int(res["ys"][i])), str(int(res["col"][i]) + 1),
               fill=(60, 60, 60), font=cache[fs], anchor="mm")
    _palette_strip(d, res["palette"], m, PH - m - pal_h, PW - 2 * m, pal_h)
    return page


def solution_page(res, book="8.5x11", lang="FR"):
    PW, PH, m, pal_h, x0, y0 = _layout(res, book)
    page = Image.new("RGB", (PW, PH), "white")
    page.paste(Image.fromarray(solution_image(res)), (x0, y0))
    d = ImageDraw.Draw(page)
    d.rectangle([x0, y0, x0 + res["W"] - 1, y0 + res["H"] - 1], outline=(40, 40, 40), width=4)
    d.text((PW // 2, m // 2 + 20), SOLUTION_WORD[lang], fill=(30, 30, 30), font=_font(60, bold=True), anchor="mm")
    _palette_strip(d, res["palette"], m, PH - m - pal_h, PW - 2 * m, pal_h)
    return page


def build_outputs(results, names, book="8.5x11", line_w=3, lang="FR", with_solution=True, title=None,
                  progress=None):
    """PDF KDP (une page entière par image + solution si demandé) et ZIP PNG 300 dpi."""
    w_in, h_in = BOOK_SIZES[book]
    pdf_buf, zip_buf = io.BytesIO(), io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=(w_in * 72, h_in * 72))
    c.setTitle(title or "Color by Number")
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (res, name) in enumerate(zip(results, names), 1):
            stem = f"{i:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.rsplit(".", 1)[0])
            pages = [("to_color", to_color_page(res, book, line_w))]
            if with_solution:
                pages.append(("solution", solution_page(res, book, lang)))
            for suffix, pg in pages:
                c.drawImage(ImageReader(pg), 0, 0, w_in * 72, h_in * 72)
                c.showPage()
                b = io.BytesIO()
                pg.save(b, "PNG", dpi=(DPI, DPI), optimize=False)
                z.writestr(f"{stem}_{suffix}.png", b.getvalue())
            if progress:
                progress(i)
    c.save()
    return pdf_buf.getvalue(), zip_buf.getvalue()


def preview(img, max_px=900):
    p = img.copy()
    p.thumbnail((max_px, int(max_px * 1.3)))
    return p
