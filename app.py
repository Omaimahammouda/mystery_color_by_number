"""
Mystery Color by Number — Interface Streamlit (même présentation que Color by Number)
Lance avec : streamlit run app.py
"""
import io
import gc
import hashlib
import importlib
import os
import streamlit as st
from PIL import Image, ImageOps
import engine
import render
import auth

# Toujours la dernière version du moteur après une mise à jour (pas d'ancien code gardé en mémoire)
importlib.reload(engine)
importlib.reload(render)
from engine import process
from render import BOOK_SIZES, picture_box_px, pal_rows, build_outputs, to_color_page, solution_page, preview

_here = os.path.dirname(os.path.abspath(__file__))
ENGINE_VERSION = hashlib.md5(b"".join(open(os.path.join(_here, f), "rb").read()
                                      for f in ("engine.py", "render.py"))).hexdigest()

language = "EN"

st.set_page_config(page_title="Mystery Color by Number", page_icon="🎨", layout="wide")
st.markdown("""
<style>
.block-container { padding-top: 1.5rem; }
.stSelectbox label, .stSlider label, .stToggle label, .stRadio label { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("user", None)

# Auto-connexion depuis le jeton dans l'URL (survit aux actualisations / F5)
if not ss.user:
    _t = st.query_params.get("t")
    if _t:
        ss.user = auth.verify_token(_t)


def show_login():
    st.title("🎨 Mystery Color by Number")
    if not auth.users():
        st.error("Aucun compte n'est configuré. Ajoute les comptes dans les Secrets de l'application.")
        return
    st.markdown("### 🔐 Connexion")
    email = st.text_input("Email", key="login_email")
    pwd = st.text_input("Mot de passe", type="password", key="login_pwd")
    if st.button("Se connecter", type="primary", width="stretch"):
        u = auth.login(email, pwd)
        if u:
            ss.user = u
            st.query_params["t"] = auth.make_token(u["email"])
            st.rerun()
        else:
            st.error("Email ou mot de passe incorrect")
    st.caption("Pas de compte ? Contacte l'administrateur pour qu'il t'en crée un.")


if not ss.user:
    show_login()
    st.stop()

st.title("🎨 Mystery Color by Number")
st.caption("Upload a photo → get a KDP-ready PDF mystery coloring book")

with st.sidebar:
    st.caption(f"👤 {ss.user['email']}")
    if st.button("🚪 Déconnexion", width="stretch"):
        st.query_params.clear()
        ss.user = None
        st.rerun()
    st.divider()
    st.header("⚙️ Settings")
    st.subheader("Book Size (inches)")
    book_size = st.radio("book_size", list(BOOK_SIZES), horizontal=True, label_visibility="collapsed")
    st.divider()
    st.subheader("Grid Size")
    grid_preset = st.radio("grid_preset", ["Expert", "Detailed", "Medium", "Simple"], index=2, horizontal=True,
                           label_visibility="collapsed",
                           help="Expert = petites zones, beaucoup de détails · Simple = grandes zones, facile")
    st.divider()
    st.subheader("Style")
    style = st.radio("style", ["mystery", "classic"], index=0, label_visibility="collapsed",
                     format_func=lambda x: {"mystery": "🧩 Mystery (fragments)",
                                            "classic": "🖌️ Classic (zones)"}[x])
    st.divider()
    st.subheader("Number of Colors")
    color_mode = st.radio("color_mode", ["auto", "exact"], index=0, label_visibility="collapsed",
                          format_func=lambda x: {"auto": "🔍 Auto : détecter et fusionner les couleurs proches",
                                                 "exact": "🎯 Exact : le nombre choisi"}[x])
    n_colors = st.selectbox("n_colors", [8, 10, 12, 16, 20, 24, 32], index=5, label_visibility="collapsed",
                            format_func=lambda x: f"{x} Colors")
    st.caption("Auto = au maximum ce nombre, sans jamais deux couleurs presque identiques. "
               "Exact = exactement ce nombre (si l'image a assez de couleurs différentes).")
    st.divider()
    st.subheader("✏️ Lines")
    line_mm = st.slider("Line width (mm)", 0.15, 0.50, 0.30, 0.05,
                        help="Épaisseur réelle des traits sur le livre imprimé")
    line_color = st.color_picker("Line color", "#3A3A3A")
    keep_ink = st.toggle("Keep black outlines of the drawing", value=True,
                         help="ON = les fins traits noirs du dessin (bouche, yeux, contours) sont imprimés comme des lignes")
    st.divider()
    st.subheader("🔢 Numbers")
    num_pt = st.slider("Number size (pt)", 5.0, 12.0, 9.0, 0.5,
                       help="Chaque numéro tient entier dans sa zone : aucun trait ne le touche.")
    num_color = st.color_picker("Number color", "#000000")
    st.divider()
    st.subheader("Solution")
    with_solution = st.toggle("Add the solution page", value=True,
                              help="ON = une page solution en couleur après chaque page à colorier")
    st.divider()
    book_title = st.text_input("Book Title", "My Color by Number")

NUM_PT = float(num_pt)
LINE_PX = max(1, int(round(line_mm / 25.4 * 300)))
ss.setdefault("seeds", {})


@st.cache_data(show_spinner=False, max_entries=24)
def run(data: bytes, book, n_colors, level, mystery, seed, num_pt, line_px, keep_ink, exact, version):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    bw, bh = picture_box_px(book, n_colors)
    if (img.width > img.height * 1.1) and bh > bw:   # paysage sur page portrait : pivoté pour remplir
        img = img.rotate(90, expand=True)
    res = process(img, bw, bh, n_colors=n_colors, level=level, mystery=mystery, seed=seed,
                  num_pt=num_pt, line_px=line_px, keep_ink=keep_ink, exact=exact)
    res["pal_rows"] = pal_rows(n_colors)
    return res


tab_names = ["🎨 Generator", "👑 Admin"] if ss.user["admin"] else ["🎨 Generator"]
tabs = st.tabs(tab_names)

with tabs[0]:
    uploaded_files = st.file_uploader("📂 Upload your photo(s) — up to 20",
                                      type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    if uploaded_files:
        uploaded_files = uploaded_files[:20]
        n_imgs = len(uploaded_files)
        st.info(f"📸 {n_imgs} image(s) uploaded")
        preview_cols = st.columns(min(n_imgs, 5))
        for i, uf in enumerate(uploaded_files[:5]):
            with preview_cols[i]:
                st.image(uf.getvalue(), caption=uf.name, width="stretch")
        if n_imgs > 5:
            st.caption(f"... and {n_imgs - 5} more")
        st.markdown(f"""
**Settings applied to all images:**
Book `{book_size}` · Grid `{grid_preset}` · Style `{style}` · Colors `{n_colors} ({color_mode})` · Solution `{"on" if with_solution else "off"}`
""")
        seeds = [ss.seeds.get(f.name, 0) for f in uploaded_files]
        key = (tuple((f.name, f.size) for f in uploaded_files), book_size, grid_preset, style, n_colors,
               line_mm, line_color, keep_ink, num_pt, num_color, color_mode, with_solution, book_title, tuple(seeds))
        label = "🚀 Generate" if n_imgs == 1 else f"🚀 Generate 1 PDF with all {n_imgs} images"
        clicked = st.button(label, type="primary", width="stretch")
        if clicked or ss.pop("autogen", False):
            progress = st.progress(0, text="Processing image...")
            results = []
            for i, uf in enumerate(uploaded_files):
                progress.progress(int(i / n_imgs * 70), text=f"Processing {uf.name} ({i + 1}/{n_imgs})...")
                results.append(run(uf.getvalue(), book_size, n_colors, grid_preset, style == "mystery",
                                   seeds[i], NUM_PT, LINE_PX, keep_ink, color_mode == "exact", ENGINE_VERSION))
            progress.progress(75, text="Generating PDF...")
            pdf, zp = build_outputs(results, [f.name for f in uploaded_files], book=book_size,
                                    line_color=line_color, num_color=num_color,
                                    lang=language, with_solution=with_solution, title=book_title,
                                    progress=lambda k: progress.progress(75 + int(k / n_imgs * 24),
                                                                         text="Generating PDF..."))
            thumbs = []
            for res, uf in zip(results, uploaded_files):
                full = to_color_page(res, book_size, line_color, num_color)
                cx, cy = full.width // 2, int(full.height * 0.42)
                zoom = full.crop((cx - 650, cy - 420, cx + 650, cy + 420))     # taille réelle (100 %)
                tc = preview(full, 1600)
                so = preview(solution_page(res, book_size, language), 1600) if with_solution else None
                thumbs.append((uf.name, tc, so, len(res["palette"]), len(res["xs"]), zoom))
            progress.progress(100, text="Done!")
            ss.out = dict(key=key, pdf=pdf, zip=zp, thumbs=thumbs, n=n_imgs)
            del results
            gc.collect()

        out = ss.get("out")
        if out and out["key"] == key:
            n_pages = out["n"] * (2 if with_solution else 1)
            st.success(f"✅ PDF ready: {out['n']} image(s), {n_pages} page(s)")
            fname = "".join(ch if ch.isalnum() else "_" for ch in (book_title.strip() or "Color_by_Number"))
            st.download_button(f"📥 Download PDF (KDP-ready, {n_pages} pages)", data=out["pdf"],
                               file_name=f"{fname}_ColorByNumber.pdf", mime="application/pdf",
                               type="primary", width="stretch")
            st.download_button("🖼️ Download PNG (zip)", data=out["zip"], file_name=f"{fname}_PNG.zip",
                               mime="application/zip", width="stretch")
            for name, tc, so, nc, nz, zoom in out["thumbs"]:
                st.divider()
                h1, h2 = st.columns([3, 1])
                h1.markdown(f"**{name}** · {nc} colors · {nz} zones")
                if h2.button("🔀 Re-cut", key=f"recut_{name}", width="stretch",
                             help="Nouveau découpage pour cette image (les autres ne changent pas)"):
                    ss.seeds[name] = ss.seeds.get(name, 0) + 1
                    ss.autogen = True
                    st.rerun()
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("🖤 To Color (B&W)")
                    st.image(tc, width="stretch")
                with c2:
                    if so is not None:
                        st.subheader("🎨 Solution (Colored)")
                        st.image(so, width="stretch")
                st.caption("🔍 Zoom 100 % (taille réelle à l'impression) — l'aperçu ci-dessus est réduit à l'écran, "
                           "clique dessus pour l'agrandir")
                st.image(zoom, width="stretch")
    else:
        st.info("👆 Upload one or more photos to get started")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("**1. Upload photo(s)**\nOne or many")
        with c2:
            st.markdown("**2. Set options**\nSize, grid, colors")
        with c3:
            st.markdown("**3. Generate**\nOne click")
        with c4:
            st.markdown("**4. Download**\nPDF or PNG")

if ss.user["admin"]:
    with tabs[1]:
        st.subheader("👑 Account Management")
        st.caption("Create and manage user accounts. Only you (admin) can access this.")
        st.markdown("### ➕ Create a new user account")
        ac1, ac2 = st.columns(2)
        with ac1:
            new_email = st.text_input("User email", key="admin_new_email")
        with ac2:
            new_pwd = st.text_input("Password (min. 6 chars)", type="password", key="admin_new_pwd")
        new_admin = st.toggle("Admin", value=False)
        if st.button("Create account", type="primary"):
            em = new_email.strip().lower()
            if "@" not in em or "." not in em.split("@")[-1]:
                st.error("Email invalide")
            elif len(new_pwd) < 6:
                st.error("Le mot de passe doit faire au moins 6 caractères")
            elif em in auth.users():
                st.error("Cet email est déjà inscrit")
            else:
                st.code(auth.secrets_block(em, new_pwd, new_admin), language="toml")
                st.info("Copie ce bloc dans Streamlit Cloud → Settings → Secrets, puis Save. "
                        "Le compte fonctionne une minute après.")
        st.divider()
        st.markdown("### 👥 Existing accounts")
        users = auth.users()
        st.caption(f"{len(users)} account(s)")
        for em, u in users.items():
            badge = " 👑 (admin)" if u["admin"] else ""
            st.write(f"📧 {em}{badge}")
