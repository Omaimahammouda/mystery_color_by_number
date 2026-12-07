"""Mise en page KDP : PDF vectoriel (chiffres + palette), pages PNG, aperçu."""
import io
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import mm, inch
from engine import DPI, line_image, font_px, solution_image
from i18n import BOOK

# Amazon KDP : page 8,5 x 11 pouces, zone de contenu 6,8 x 9,3 pouces centrée, sans fond perdu
PW, PH = 8.5 * inch, 11 * inch
BOX_W, BOX_H = 6.8 * inch, 9.3 * inch
BX, BY = (PW - BOX_W) / 2, (PH - BOX_H) / 2
PAL_H = 17 * mm


def picture_box_px():
    return int(BOX_W / 72 * DPI), int((BOX_H - PAL_H) / 72 * DPI)


def _rows(k):
    return 1 if k <= 12 else 2


def _palette(c, palette):
    k = len(palette)
    rows = _rows(k)
    per = int(np.ceil(k / rows))
    sw = 6.6 * mm if rows == 1 else 5.6 * mm
    unit = sw + 7.6 * mm
    for r in range(rows):
        items = list(range(r * per, min(k, (r + 1) * per)))
        x = BX + (BOX_W - len(items) * unit) / 2 + 5.4 * mm
        y = BY + PAL_H - 3 * mm - (r + 1) * (sw + 1.8 * mm)
        for i in items:
            c.setFillColorRGB(0.15, 0.15, 0.15)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawRightString(x - 1.2 * mm, y + sw / 2 - 3, str(i + 1))
            c.setFillColorRGB(*[v / 255 for v in palette[i]])
            c.setStrokeColorRGB(0.5, 0.5, 0.5)
            c.setLineWidth(0.4)
            c.roundRect(x, y, sw, sw, 1 * mm, stroke=1, fill=1)
            x += unit


def _page_no(c, n):
    c.setFillColorRGB(0.45, 0.45, 0.45)
    c.setFont("Helvetica", 8)
    c.drawCentredString(PW / 2, BY / 2, str(n))


def _intro(c, txt, title):
    y = BY + BOX_H - 10 * mm
    if title:
        c.setFillColorRGB(0.1, 0.1, 0.1)
        size = 26
        while c.stringWidth(title, "Helvetica-Bold", size) > BOX_W and size > 12:
            size -= 1
        c.setFont("Helvetica-Bold", size)
        c.drawCentredString(PW / 2, y, title)
        y -= 18 * mm
    c.setFillColorRGB(0.12, 0.12, 0.12)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(BX, y, txt["how"])
    y -= 9 * mm
    c.setFont("Helvetica", 11)
    for i, tip in enumerate(txt["tips"], 1):
        c.drawString(BX, y, f"{i}.  {tip}")
        y -= 7.5 * mm
    y -= 10 * mm
    c.setFont("Helvetica-Bold", 15)
    c.drawString(BX, y, txt["test"])
    y -= 6.5 * mm
    c.setFont("Helvetica", 10)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.drawString(BX, y, txt["test_sub"])
    y -= 6 * mm
    cols, gap = 6, 3 * mm
    bw = (BOX_W - (cols - 1) * gap) / cols
    bh = 15 * mm
    c.setStrokeColorRGB(0.55, 0.55, 0.55)
    c.setLineWidth(0.6)
    rows = int((y - BY) // (bh + gap))
    for r in range(min(rows, 5)):
        for k in range(cols):
            c.roundRect(BX + k * (bw + gap), y - (r + 1) * (bh + gap) + gap, bw, bh, 1.5 * mm, stroke=1, fill=0)


def _place(res):
    s = 72.0 / DPI
    iw, ih = res["W"] * s, res["H"] * s
    ah = BOX_H - PAL_H
    return BX + (BOX_W - iw) / 2, BY + PAL_H + (ah - ih) / 2, iw, ih


def build_pdf(results, line_w=3, line_gray=60, lang="FR", title=None,
              blank_backs=True, with_solution=True):
    txt = BOOK[lang]
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(PW, PH))
    c.setTitle(title or "Color by Number")
    s = 72.0 / DPI
    n = [1]

    def next_page(number=True):
        if number:
            _page_no(c, n[0])
        c.showPage()
        n[0] += 1

    def back():
        if blank_backs:
            c.showPage()
            n[0] += 1

    _intro(c, txt, title)
    next_page(False)
    back()
    for res in results:
        x0, y0, iw, ih = _place(res)
        lines = Image.fromarray(line_image(res, line_w, line_gray), "L")
        c.drawImage(ImageReader(lines), x0, y0, iw, ih)
        c.setStrokeColorRGB(0.25, 0.25, 0.25)
        c.setLineWidth(0.9)
        c.rect(x0, y0, iw, ih, stroke=1, fill=0)
        c.setFillColorRGB(0.3, 0.3, 0.3)
        H = res["H"]
        for i in range(len(res["xs"])):
            fs = font_px(res, i) * s
            c.setFont("Helvetica", fs)
            c.drawCentredString(x0 + res["xs"][i] * s, y0 + (H - res["ys"][i]) * s - fs * 0.36,
                                str(int(res["col"][i]) + 1))
        _palette(c, res["palette"])
        next_page()
        back()
    if with_solution:
        gw = (BOX_W - 8 * mm) / 2
        gh = (BOX_H - 14 * mm) / 2
        for p0 in range(0, len(results), 4):
            c.setFillColorRGB(0.1, 0.1, 0.1)
            c.setFont("Helvetica-Bold", 16)
            c.drawCentredString(PW / 2, BY + BOX_H - 6 * mm, txt["sol"])
            for j, res in enumerate(results[p0:p0 + 4]):
                r, k = divmod(j, 2)
                sol = Image.fromarray(solution_image(res))
                sol.thumbnail((1400, 1400))
                sc = min(gw / sol.width, (gh - 8 * mm) / sol.height)
                w, h = sol.width * sc, sol.height * sc
                cx = BX + k * (gw + 8 * mm) + gw / 2
                top = BY + BOX_H - 14 * mm - r * gh
                c.drawImage(ImageReader(sol), cx - w / 2, top - h, w, h)
                c.setFillColorRGB(0.3, 0.3, 0.3)
                c.setFont("Helvetica", 9)
                c.drawCentredString(cx, top - h - 4.5 * mm, f"{txt['motif']} {p0 + j + 1}")
            next_page()
    c.save()
    return buf.getvalue()


def _font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def page_png(res, line_w=3, line_gray=60, scale=1.0):
    """Page à colorier en PNG (300 dpi) avec chiffres et palette, pour Etsy ou un aperçu."""
    W, H = res["W"], res["H"]
    pal = res["palette"]
    k = len(pal)
    rows = _rows(k)
    sw = 70 if rows == 1 else 58
    pad = 40
    strip = rows * (sw + 24) + pad
    img = Image.new("RGB", (W, H + strip), "white")
    img.paste(Image.fromarray(line_image(res, line_w, line_gray), "L").convert("RGB"), (0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - 1, H - 1], outline=(64, 64, 64), width=3)
    cache = {}
    for i in range(len(res["xs"])):
        fs = int(round(font_px(res, i)))
        if fs not in cache:
            cache[fs] = _font(fs)
        d.text((int(res["xs"][i]), int(res["ys"][i])), str(int(res["col"][i]) + 1),
               fill=(77, 77, 77), font=cache[fs], anchor="mm")
    per = int(np.ceil(k / rows))
    unit = min(sw + 90, (W - 40) // per)
    f = _font(34)
    for r in range(rows):
        items = list(range(r * per, min(k, (r + 1) * per)))
        x = (W - len(items) * unit) // 2 + (unit - sw) // 2 + 20
        y = H + pad + r * (sw + 24)
        for i in items:
            d.text((x - 12, y + sw // 2), str(i + 1), fill=(30, 30, 30), font=f, anchor="rm")
            d.rounded_rectangle([x, y, x + sw, y + sw], 10, fill=tuple(int(v) for v in pal[i]),
                                outline=(128, 128, 128), width=2)
            x += unit
    if scale != 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return img


def build_zip(results, names, line_w=3, line_gray=60):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (res, name) in enumerate(zip(results, names), 1):
            stem = f"{i:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.rsplit(".", 1)[0])
            b = io.BytesIO()
            page_png(res, line_w, line_gray).save(b, "PNG", dpi=(DPI, DPI))
            z.writestr(f"{stem}_page.png", b.getvalue())
            b = io.BytesIO()
            Image.fromarray(solution_image(res)).save(b, "PNG", dpi=(DPI, DPI))
            z.writestr(f"{stem}_solution.png", b.getvalue())
    return buf.getvalue()
