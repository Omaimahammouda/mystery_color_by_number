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
MARGIN_IN = 1.5 / 2.54     # 1,5 cm à gauche, à droite et en haut
BOTTOM_IN = 1.2 / 2.54     # 1,2 cm en bas (sous la palette) : reste bien au-dessus du minimum KDP (0,64 cm)
ROW_IN = 0.42              # hauteur d'une rangée de la palette
PER_ROW = 12


def pal_rows(k):
    return int(np.ceil(k / PER_ROW))


def pal_in(rows):
    return rows * ROW_IN + 0.08

SOLUTION_WORD = {"FR": "Solution", "EN": "Solution", "DE": "Lösung", "ES": "Solución", "IT": "Soluzione"}


def _px(inches):
    return int(round(inches * DPI))


def page_px(book):
    w, h = BOOK_SIZES[book]
    return _px(w), _px(h)


def picture_box_px(book, k_max=24):
    w, h = BOOK_SIZES[book]
    return _px(w - 2 * MARGIN_IN), _px(h - MARGIN_IN - BOTTOM_IN - pal_in(pal_rows(k_max)))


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
    """Palette centrée : grandes cases arrondies, numéro en gras au centre (blanc sur foncé, noir sur clair)."""
    k = len(palette)
    rows = pal_rows(k)
    sw = _px(0.34)
    gap = _px(0.17)
    row_h = _px(ROW_IN)
    f = _font(int(sw * 0.46), bold=True)
    top = y0 + (h - rows * row_h) // 2
    per = int(np.ceil(k / rows))            # rangées équilibrées (ex. 14 couleurs = 7 + 7)
    for r in range(rows):
        items = list(range(r * per, min(k, (r + 1) * per)))
        total = len(items) * sw + (len(items) - 1) * gap
        x = x0 + (w - total) // 2
        y = top + r * row_h + (row_h - sw) // 2
        for i in items:
            c = tuple(int(v) for v in palette[i])
            d.rounded_rectangle([x, y, x + sw, y + sw], int(sw * 0.22), fill=c, outline=(110, 110, 110), width=3)
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            tc = (255, 255, 255) if lum < 140 else (20, 20, 20)
            txt = str(i + 1)
            l, t, rr, b = d.textbbox((0, 0), txt, font=f)
            d.text((x + sw / 2 - (l + rr) / 2, y + sw / 2 - (t + b) / 2), txt, fill=tc, font=f)
            x += sw + gap


def _layout(res, book):
    PW, PH = page_px(book)
    m = _px(MARGIN_IN)
    pal_h = _px(pal_in(res.get("pal_rows", pal_rows(len(res["palette"])))))
    bm = _px(BOTTOM_IN)
    box_w, box_h = PW - 2 * m, PH - m - bm - pal_h
    x0 = m + (box_w - res["W"]) // 2
    y0 = m + (box_h - res["H"]) // 2
    return PW, PH, m, pal_h, x0, y0


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def to_color_page(res, book="8.5x11", line_color="#3A3A3A", num_color="#333333"):
    PW, PH, m, pal_h, x0, y0 = _layout(res, book)
    lc, nc = hex_rgb(line_color), hex_rgb(num_color)
    page = Image.new("RGB", (PW, PH), "white")
    page.paste(Image.fromarray(line_image(res, res["line_px"], lc), "RGB"), (x0, y0))
    d = ImageDraw.Draw(page)
    bw = max(2, res["line_px"])
    d.rectangle([x0 - bw // 2, y0 - bw // 2, x0 + res["W"] - 1 + bw // 2, y0 + res["H"] - 1 + bw // 2],
                outline=lc, width=bw)
    cache = {}
    for i in range(len(res["xs"])):
        fs = max(1, int(font_px(res, i)))          # arrondi vers le bas : jamais plus grand que l'espace libre
        if fs not in cache:
            cache[fs] = _font(fs)
        txt = str(int(res["col"][i]) + 1)
        l, t, r, b = d.textbbox((0, 0), txt, font=cache[fs])
        cx, cy = x0 + float(res["xs"][i]), y0 + float(res["ys"][i])
        d.text((cx - (l + r) / 2, cy - (t + b) / 2), txt, fill=nc, font=cache[fs])
    _palette_strip(d, res["palette"], m, PH - _px(BOTTOM_IN) - pal_h, PW - 2 * m, pal_h)
    return page


def solution_page(res, book="8.5x11", lang="FR"):
    PW, PH, m, pal_h, x0, y0 = _layout(res, book)
    page = Image.new("RGB", (PW, PH), "white")
    page.paste(Image.fromarray(solution_image(res)), (x0, y0))
    d = ImageDraw.Draw(page)
    d.rectangle([x0, y0, x0 + res["W"] - 1, y0 + res["H"] - 1], outline=(40, 40, 40), width=4)
    # mot « Solution » traduit : dans la marge haute s'il y a la place, sinon sous la palette (reste ≥ 0,25 po du bord)
    f = _font(46, bold=True)
    d.text((PW // 2, max(_px(0.36), y0 // 2 + _px(0.05))), SOLUTION_WORD[lang], fill=(30, 30, 30), font=f, anchor="mm")
    _palette_strip(d, res["palette"], m, PH - _px(BOTTOM_IN) - pal_h, PW - 2 * m, pal_h)
    return page


def build_outputs(results, names, book="8.5x11", line_color="#3A3A3A", num_color="#333333", lang="FR",
                  with_solution=True, title=None, progress=None):
    """PDF KDP (une page entière par image + solution si demandé) et ZIP PNG 300 dpi."""
    w_in, h_in = BOOK_SIZES[book]
    pdf_buf, zip_buf = io.BytesIO(), io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=(w_in * 72, h_in * 72))
    c.setTitle(title or "Color by Number")
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (res, name) in enumerate(zip(results, names), 1):
            stem = f"{i:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.rsplit(".", 1)[0])
            pages = [("to_color", to_color_page(res, book, line_color, num_color))]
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
