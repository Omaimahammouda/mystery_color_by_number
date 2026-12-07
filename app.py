import io
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from engine import process
from render import PAGES, picture_box_px, build_pdf, preview_png
from engine import solution_image

st.set_page_config(page_title="Mystery Color by Number", page_icon="🎨", layout="wide")

T = {
    "FR": dict(
        title="🎨 Coloriage mystère par numéros",
        sub="Transforme tes images en pages « Malen nach Zahlen » prêtes à imprimer (KDP, Etsy…).",
        up="Images (JPG / PNG) — plusieurs possibles", level="Niveau de détail",
        levels={"simple": "Simple (8 couleurs)", "moyen": "Moyen (12 couleurs)",
                "detaille": "Détaillé (16 couleurs)", "expert": "Expert (22 couleurs)"},
        style="Style", mystery="Mystère (fragments)", classic="Classique (zones)",
        page="Format de page", lw="Épaisseur des traits", lws=["Fin", "Moyen", "Épais"],
        dark="Couleur des traits", darks=["Gris clair", "Gris foncé", "Noir"],
        sol="Pages solutions en couleur (4 par page)", var="Variante (change les fragments)",
        go="Générer", dl="⬇️ Télécharger le PDF", prev="Aperçu", color="Solution",
        wait="Génération en cours…", empty="Ajoute une ou plusieurs images pour commencer.",
        ntitle="Titre du livre (optionnel)", zones="zones", cols="couleurs",
        intro="Page d'intro + test des couleurs", backs="Verso blanc (anti-bavure feutres, KDP)",
        pnum="Numéros de page", rot="Pivoter les images paysage (page pleine)"),
    "EN": dict(
        title="🎨 Mystery Color by Number",
        sub="Turn your images into print-ready color-by-number pages (KDP, Etsy…).",
        up="Images (JPG / PNG) — multiple allowed", level="Detail level",
        levels={"simple": "Simple (8 colors)", "moyen": "Medium (12 colors)",
                "detaille": "Detailed (16 colors)", "expert": "Expert (22 colors)"},
        style="Style", mystery="Mystery (fragments)", classic="Classic (areas)",
        page="Page size", lw="Line thickness", lws=["Thin", "Medium", "Bold"],
        dark="Line color", darks=["Light gray", "Dark gray", "Black"],
        sol="Colored solution pages (4 per page)", var="Variant (changes fragments)",
        go="Generate", dl="⬇️ Download PDF", prev="Preview", color="Solution",
        wait="Generating…", empty="Upload one or more images to start.",
        ntitle="Book title (optional)", zones="areas", cols="colors",
        intro="Intro page + color test", backs="Blank backs (marker bleed, KDP)",
        pnum="Page numbers", rot="Rotate landscape images (full page)"),
}

lang = st.sidebar.radio("Language / Langue", ["FR", "EN"], horizontal=True)
t = T[lang]
st.title(t["title"])
st.caption(t["sub"])

with st.sidebar:
    level = st.selectbox(t["level"], list(t["levels"]), index=1, format_func=lambda k: t["levels"][k])
    style = st.radio(t["style"], [t["mystery"], t["classic"]])
    page = st.selectbox(t["page"], list(PAGES))
    lw = st.select_slider(t["lw"], t["lws"], value=t["lws"][1])
    dark = st.select_slider(t["dark"], t["darks"], value=t["darks"][1])
    seed = st.number_input(t["var"], 0, 999, 0)
    with_sol = st.checkbox(t["sol"], value=True)
    intro = st.checkbox(t["intro"], value=True)
    backs = st.checkbox(t["backs"], value=True)
    pnum = st.checkbox(t["pnum"], value=True)
    rot = st.checkbox(t["rot"], value=True)
    book_title = st.text_input(t["ntitle"])

LW = {0: 2, 1: 3, 2: 5}[t["lws"].index(lw)]
GRAY = {0: 120, 1: 60, 2: 0}[t["darks"].index(dark)]
mystery = style == t["mystery"]

files = st.file_uploader(t["up"], type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)


@st.cache_data(show_spinner=False, max_entries=12)
def run(data: bytes, page, level, mystery, seed, rot):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if rot and img.width > img.height * 1.1:
        img = img.rotate(90, expand=True)
    return process(img, *picture_box_px(page), level=level, mystery=mystery, seed=int(seed))


if not files:
    st.info(t["empty"])
    st.stop()

results = []
with st.spinner(t["wait"]):
    for f in files:
        results.append(run(f.getvalue(), page, level, mystery, seed, rot))

pdf = build_pdf(results, page=page, line_w=LW, line_gray=GRAY,
                with_solution=with_sol, title=book_title or None, lang=lang,
                blank_backs=backs, intro=intro, page_numbers=pnum)
name = (book_title.strip().replace(" ", "_") or "color_by_number") + ".pdf"
st.download_button(t["dl"], pdf, file_name=name, mime="application/pdf", type="primary")

for f, res in zip(files, results):
    st.subheader(f.name)
    st.caption(f"{len(res['xs'])} {t['zones']} · {len(res['palette'])} {t['cols']}")
    c1, c2 = st.columns(2)
    c1.image(preview_png(res, LW, GRAY, scale=0.5), caption=t["prev"], width="stretch")
    c2.image(solution_image(res), caption=t["color"], width="stretch")
    sw = "".join(
        f"<div style='display:inline-flex;align-items:center;margin:4px 10px 4px 0'>"
        f"<b style='margin-right:4px'>{i + 1}</b>"
        f"<span style='width:26px;height:26px;border-radius:5px;border:1px solid #999;"
        f"background:rgb({r},{g},{b})'></span></div>"
        for i, (r, g, b) in enumerate(np.asarray(res["palette"]).tolist()))
    st.markdown(sw, unsafe_allow_html=True)
