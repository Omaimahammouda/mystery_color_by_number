import io
import streamlit as st
from PIL import Image, ImageOps
from engine import process, solution_image
from render import picture_box_px, build_pdf, build_zip, page_png
from i18n import LANGS, UI
import auth

st.set_page_config(page_title="Mystery Color by Number", page_icon="🎨", layout="wide")

ss = st.session_state
ss.setdefault("lang", "FR")
ss.setdefault("user", None)
ss.setdefault("seeds", {})

with st.sidebar:
    ss.lang = st.selectbox("🌐", list(LANGS), index=list(LANGS).index(ss.lang),
                           format_func=lambda k: LANGS[k], label_visibility="collapsed")
t = UI[ss.lang]

# ---------- Connexion ----------
if not ss.user:
    st.title("🎨 " + t["title"])
    if not auth.users():
        st.error(t["no_users"])
        st.stop()
    with st.form("login"):
        st.subheader(t["login"])
        em = st.text_input(t["email"])
        pw = st.text_input(t["password"], type="password")
        if st.form_submit_button(t["signin"], type="primary"):
            u = auth.login(em, pw)
            if u:
                ss.user = u
                st.rerun()
            else:
                st.error(t["bad_login"])
    st.stop()

with st.sidebar:
    st.caption(f"{ss.user['email']} · {t['role_admin'] if ss.user['admin'] else t['role_user']}")
    if st.button(t["logout"]):
        ss.user = None
        st.rerun()

st.title("🎨 " + t["title"])
st.caption(t["sub"])

tabs = st.tabs([t["tab_make"], t["tab_admin"]] if ss.user["admin"] else [t["tab_make"]])


@st.cache_data(show_spinner=False, max_entries=12)
def run(data: bytes, level, mystery, seed):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if img.width > img.height * 1.1:          # paysage : pivoté pour remplir la page
        img = img.rotate(90, expand=True)
    return process(img, *picture_box_px(), level=level, mystery=mystery, seed=int(seed))


# ---------- Créer un livre ----------
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    level = c1.selectbox(t["level"], list(t["levels"]), index=1, format_func=lambda k: t["levels"][k])
    style = c2.radio(t["style"], [t["mystery"], t["classic"]], horizontal=True)
    lw = c3.select_slider(t["lw"], t["lws"], value=t["lws"][1])
    title = st.text_input(t["book_title"])
    o1, o2 = st.columns(2)
    backs = o1.checkbox(t["backs"], value=True)
    with_sol = o2.checkbox(t["sol"], value=True)
    st.caption("📐 " + t["kdp_ok"] + "  \n💡 " + t["tip"])

    files = st.file_uploader(t["up"], type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    LW = {0: 2, 1: 3, 2: 5}[t["lws"].index(lw)]
    mystery = style == t["mystery"]

    if not files:
        st.info(t["empty"])
    else:
        results = []
        with st.spinner(t["wait"]):
            for f in files:
                results.append(run(f.getvalue(), level, mystery, ss.seeds.get(f.name, 0)))

        if st.button(t["make"], type="primary"):
            with st.spinner(t["wait"]):
                ss.pdf = build_pdf(results, line_w=LW, lang=ss.lang, title=title.strip() or None,
                                   blank_backs=backs, with_solution=with_sol)
                ss.zip = build_zip(results, [f.name for f in files], line_w=LW)
        if ss.get("pdf"):
            base = "".join(ch if ch.isalnum() else "_" for ch in (title.strip() or "color_by_number"))
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ " + t["dl_pdf"], ss.pdf, f"{base}_KDP.pdf", "application/pdf", type="primary")
            d2.download_button("⬇️ " + t["dl_zip"], ss.zip, f"{base}_pages.zip", "application/zip")

        for i, (f, res) in enumerate(zip(files, results), 1):
            st.divider()
            h1, h2 = st.columns([4, 1])
            h1.subheader(f"{t['page']} {i} · {f.name}")
            h1.caption(f"{len(res['xs'])} {t['zones']} · {len(res['palette'])} {t['cols']}")
            if h2.button("🔀 " + t["regen"], key=f"rg{i}"):
                ss.seeds[f.name] = ss.seeds.get(f.name, 0) + 1
                ss.pop("pdf", None)
                st.rerun()
            p1, p2 = st.columns(2)
            p1.image(page_png(res, LW, scale=0.35), caption=t["prev"], width="stretch")
            p2.image(solution_image(res), caption=t["color"], width="stretch")

# ---------- Administration ----------
if ss.user["admin"]:
    with tabs[1]:
        st.subheader(t["users"])
        for em, u in auth.users().items():
            st.write(f"• {em} — {t['role_admin'] if u['admin'] else t['role_user']}")
        st.subheader(t["add_user"])
        with st.form("add"):
            ne = st.text_input(t["new_email"])
            npw = st.text_input(t["new_pwd"], type="password")
            na = st.checkbox(t["is_admin"])
            if st.form_submit_button(t["gen_block"]):
                if "@" not in ne or "." not in ne.split("@")[-1]:
                    st.error(t["bad_email"])
                elif len(npw) < 6:
                    st.error(t["pwd_short"])
                else:
                    st.code(auth.secrets_block(ne, npw, na), language="toml")
                    st.caption(t["paste_help"])
