"""Moteur Color-by-Number « mystère » : image -> régions numérotées + palette."""
import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree
from skimage.measure import label as sk_label
from skimage.color import rgb2lab, lab2rgb, deltaE_ciede2000

# Niveaux de détail : couleurs, taille des fragments (px @300dpi), police mini (pt)
# Niveau de détail : taille des fragments (px @300 dpi) et taille mini des chiffres (pt)
LEVELS = {
    # cell : taille des fragments ; detail_pt : numéro mini dans une zone fine ; dots : petits détails foncés gardés ;
    # de : écart mini entre deux couleurs (plus petit = plus de nuances gardées)
    # les petits détails foncés (fenêtres...) sont gardés à TOUS les niveaux
    "Simple":   dict(cell=74, detail_pt=4.5, dots=1.0, de=10.0),   # zones plus grandes, moins de nuances
    "Medium":   dict(cell=60, detail_pt=4.5, dots=1.2, de=8.0),
    "Detailed": dict(cell=47, detail_pt=3.5, dots=1.4, de=7.0),    # densité des livres concurrents
    "Expert":   dict(cell=40, detail_pt=3.2, dots=1.8, de=5.5),    # encore plus fin, toutes les nuances
}
# Demi-diagonale du cadre d'un numéro (police DejaVu Sans), en fraction de la taille de police
HALF_DIAG = {1: 0.50, 2: 0.74}
INK = 0               # identifiant réservé aux traits noirs du dessin
DETAIL_MIN_PT = 4.0  # taille mini d'un numéro dans une zone de détail
SHRINK_MIN = 0.70     # une zone fine (lettre, œil...) peut avoir un numéro réduit jusqu'à 70 % plutôt que disparaître


def need_radius(n_digits, font_px, line_px):
    """Rayon libre nécessaire pour qu'un numéro tienne entier, sans toucher aucun trait."""
    return HALF_DIAG[n_digits] * font_px + line_px / 2.0 + 4.0
DPI = 300
MIN_DE = 7.0   # écart minimum (CIEDE2000) entre deux couleurs de la palette : aucun doublon


def _fit(img, box_w, box_h):
    w, h = img.size
    s = min(box_w / w, box_h / h)
    return max(1, int(w * s)), max(1, int(h * s))


def _cover(img, box_w, box_h, max_crop=0.22):
    """Comme les concurrents : l'image remplit tout le cadre rectangulaire (recadrage centré léger).
    Si le recadrage enlèverait trop de l'image, on garde l'image entière."""
    w, h = img.size
    ra, rb = w / h, box_w / box_h
    if ra > rb:
        nw = int(round(h * rb))
        if 1 - nw / w > max_crop:
            return img
        x0 = (w - nw) // 2
        return img.crop((x0, 0, x0 + nw, h))
    nh = int(round(w / rb))
    if 1 - nh / h > max_crop:
        return img
    y0 = (h - nh) // 2
    return img.crop((0, y0, w, y0 + nh))


def _nearest(X, C, chunk=60000):
    """Indice du centre le plus proche, par morceaux (mémoire limitée sur Streamlit Cloud)."""
    X = np.asarray(X, np.float32); C = np.asarray(C, np.float32)
    out = np.empty(len(X), np.int32)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = ((X[i:i + chunk, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return out


def _quantize(img_rgb, k, seed=0, min_de=None):
    min_de = MIN_DE if min_de is None else min_de
    """Palette fidèle : beaucoup de couleurs d'abord, puis fusion des plus proches.
    Les petites couleurs vives (bouche rouge, yeux...) survivent ; les quasi-doublons sont fusionnés."""
    h, w = img_rgb.shape[:2]
    s = 720 / max(h, w)
    small0 = cv2.resize(img_rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.pyrMeanShiftFiltering(small0, 6, 14)
    lab = rgb2lab(small).reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(seed)
    samp = lab[rng.choice(len(lab), min(40000, len(lab)), replace=False)]
    k0 = min(max(48, k + 16), len(np.unique(np.round(samp), axis=0)))
    km = KMeans(n_clusters=k0, n_init=2, random_state=seed).fit(samp)
    C = km.cluster_centers_.copy()
    lbl = _nearest(lab, C)
    n = np.bincount(lbl, minlength=len(C)).astype(float)
    tot = n.sum()
    centers = [C[i] for i in range(len(C)) if n[i] > 0]
    counts = [n[i] for i in range(len(C)) if n[i] > 0]
    # couleurs minuscules (bruit < 0,05 %) : absorbées tout de suite
    i = 0
    while i < len(centers):
        if counts[i] / tot < 0.0005 and len(centers) > 1:
            dd = [np.inf if j == i else np.linalg.norm(centers[i] - centers[j]) for j in range(len(centers))]
            j = int(np.argmin(dd))
            centers[j] = (centers[j] * counts[j] + centers[i] * counts[i]) / (counts[j] + counts[i])
            counts[j] += counts[i]
            del centers[i], counts[i]
        else:
            i += 1

    def de(a, b):
        return float(deltaE_ciede2000(a[None, :], b[None, :])[0])

    while len(centers) > 1:
        m = len(centers)
        pairs = [(a, b, de(centers[a], centers[b])) for a in range(m) for b in range(a + 1, m)]
        bi, bj, min_de_pair = min(pairs, key=lambda p: p[2])
        if min_de_pair >= min_de:
            if m <= k:
                break
            # trop de couleurs : on fusionne d'abord les grandes zones proches, jamais les petites couleurs vives
            bi, bj, _ = min(pairs, key=lambda p: p[2] * (min(counts[p[0]], counts[p[1]]) / tot) ** 0.05)
        ca, cb = counts[bi], counts[bj]
        centers[bi] = (centers[bi] * ca + centers[bj] * cb) / (ca + cb)
        counts[bi] = ca + cb
        del centers[bj], counts[bj]
    centers = np.array(centers)
    lab_lbl = _nearest(lab, centers).reshape(small.shape[:2])
    kk = len(centers)
    order = np.argsort(-centers[:, 0])            # 1 = la plus claire
    remap = np.empty(kk, int)
    remap[order] = np.arange(kk)
    lab_lbl = remap[lab_lbl]
    centers = centers[order]
    best = np.full(lab_lbl.shape, -1.0, np.float32)
    clean = np.zeros_like(lab_lbl)
    for c in range(kk):
        m = cv2.GaussianBlur((lab_lbl == c).astype(np.float32), (0, 0), 1.0)
        u = m > best
        best[u] = m[u]
        clean[u] = c
    # couleurs exactes de l'image : pour chaque couleur, la teinte réelle la plus fréquente (pas une moyenne ternie)
    rgb = np.clip(lab2rgb(centers[None, :, :])[0] * 255 + 0.5, 0, 255).astype(np.uint8)
    src = small0.reshape(-1, 3)
    flat = lab_lbl.ravel()
    for c in range(kk):
        px = src[flat == c]
        if len(px) < 20:
            continue
        q = (px // 6).astype(np.int32)
        key = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
        vals, cnt = np.unique(key, return_counts=True)
        top = px[key == vals[np.argmax(cnt)]]
        rgb[c] = np.median(top, axis=0).astype(np.uint8)
    return clean, rgb


def _smooth_upscale(lbl, k, W, H, sigma):
    """Agrandit la carte de labels avec des bords courbes et lisses (argmax de masques flous)."""
    best = np.full((H, W), -1.0, np.float32)
    out = np.zeros((H, W), np.int16)
    for c in range(k):
        m = (lbl == c).astype(np.float32)
        if not m.any():
            continue
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), sigma)
        upd = m > best
        best[upd] = m[upd]
        out[upd] = c
    return out


def _cells(W, H, cell, seed=0, rgb=None, elong=1.45):
    """Découpage « coups de pinceau » comme les livres concurrents : zones allongées dans le sens du dessin
    (poils, contours), bords courbes, formes organiques. Zones plates : formes arrondies irrégulières."""
    s = 0.5
    w2, h2 = max(2, int(W * s)), max(2, int(H * s))
    c2 = cell * s
    rng = np.random.default_rng(seed + 1)
    if rgb is not None:
        g = cv2.cvtColor(cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        sig = c2 * 0.7
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig)
        th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
        coh = np.clip(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6), 0, 1) ** 1.5
    else:
        th = np.zeros((h2, w2), np.float32)
        coh = np.zeros((h2, w2), np.float32)
    gn = max(2, int(max(w2, h2) / (c2 * 4)))
    th_soft = cv2.resize(rng.uniform(-np.pi, np.pi, (gn, gn)).astype(np.float32), (w2, h2), interpolation=cv2.INTER_CUBIC)
    th = np.where(coh > 0.2, th, th_soft)
    e = 1.0 + (elong - 1.0) * np.clip(coh, 0.12, 1.0)
    pts = []
    for j, y in enumerate(np.arange(c2 / 2, h2 + c2, c2 * 0.88)):
        off = c2 * 0.45 if j % 2 else 0
        for x in np.arange(c2 / 2 + off - c2, w2 + c2, c2):
            pts.append((x + rng.uniform(-.38, .38) * c2, y + rng.uniform(-.38, .38) * c2))
    pts = np.array(pts)
    tree = cKDTree(pts)
    gw = max(2, int(max(w2, h2) / (c2 * 1.4)))
    nx = cv2.resize(rng.standard_normal((gw, gw)).astype(np.float32), (w2, h2), interpolation=cv2.INTER_CUBIC) * c2 * 0.22
    ny = cv2.resize(rng.standard_normal((gw, gw)).astype(np.float32), (w2, h2), interpolation=cv2.INTER_CUBIC) * c2 * 0.22
    out = np.empty((h2, w2), np.int32)
    xx = np.arange(w2, dtype=np.float32)
    step = max(1, 250000 // w2)
    for y0 in range(0, h2, step):
        y1 = min(h2, y0 + step)
        yy = np.arange(y0, y1, dtype=np.float32)
        X = (xx[None, :] + nx[y0:y1]).ravel()
        Y = (yy[:, None] + ny[y0:y1]).ravel()
        _, idx = tree.query(np.column_stack([X, Y]), k=8, workers=-1)
        dx = pts[idx, 0] - X[:, None]
        dy = pts[idx, 1] - Y[:, None]
        c = np.cos(th[y0:y1]).ravel()[:, None]
        sn = np.sin(th[y0:y1]).ravel()[:, None]
        u = dx * c + dy * sn
        v = -dx * sn + dy * c
        ev = e[y0:y1].ravel()[:, None]
        d = (u * ev) ** 2 + (v / ev) ** 2
        out[y0:y1] = idx[np.arange(len(idx)), d.argmin(1)].reshape(y1 - y0, w2)
    out = cv2.medianBlur(out.astype(np.uint16), 5).astype(np.int32)       # bords propres
    return cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _adjacency(reg, n):
    # seulement les pixels de frontière (peu de mémoire sur Streamlit Cloud)
    mh = reg[:, 1:] != reg[:, :-1]
    mv = reg[1:, :] != reg[:-1, :]
    a = np.concatenate([reg[:, 1:][mh], reg[1:, :][mv]]).astype(np.int64)
    b = np.concatenate([reg[:, :-1][mh], reg[:-1, :][mv]]).astype(np.int64)
    del mh, mv
    key = np.concatenate([a * n + b, b * n + a])
    u, cnt = np.unique(key, return_counts=True)
    src, dst = u // n, u % n
    nbrs = [dict() for _ in range(n)]
    for s, d, c in zip(src.tolist(), dst.tolist(), cnt.tolist()):
        nbrs[s][d] = c
    return nbrs


def _merge(reg, col, small_mask, protect=None, lab=None):
    """Fusionne les petites zones : d'abord avec une voisine de même couleur, sinon avec la couleur voisine la plus proche.
    Une zone protégée (son numéro tient en taille réduite) ne change jamais de couleur : lettres, yeux, détails restent."""
    n = int(reg.max()) + 1
    area = np.bincount(reg.ravel(), minlength=n)
    keep = protect if protect is not None else np.zeros(n, bool)
    nbrs = _adjacency(reg, n)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    area0 = area.copy()
    for r in np.argsort(area):
        if r == INK or not small_mask[r] or find(r) != r:
            continue
        if area[r] != area0[r]:      # a déjà grossi (morceaux réunis) : réévaluée à la passe suivante
            continue
        best, bscore = None, -1
        if keep[r] and not any(find(nb) not in (r, INK) and col[find(nb)] == col[r] for nb in nbrs[r]):
            continue
        for nb, ln in nbrs[r].items():
            q = find(nb)
            if q == r or q == INK:
                continue
            if col[q] == col[r]:
                score = 10 ** 9 + ln
            elif lab is not None:     # couleur voisine la plus proche d'abord : l'image reste fidèle
                score = ln / (1.0 + float(np.linalg.norm(lab[col[q]] - lab[col[r]])) ** 2)
            else:
                score = ln
            if score > bscore:
                best, bscore = q, score
        if best is None:
            continue
        parent[r] = best
        area[best] += area[r]
        for nb, ln in nbrs[r].items():
            nbrs[best][nb] = nbrs[best].get(nb, 0) + ln
    roots = np.array([find(i) for i in range(n)])
    uniq, newid = np.unique(roots, return_inverse=True)
    return newid[reg].astype(np.int32), col[uniq]


def _open(reg, col, rr):
    """Supprime les passages étroits et les fines lanières : une partie plus fine que les traits
    paraîtrait fermée et sans numéro. Chaque pixel reprend la zone « solide » la plus proche.
    Les traits noirs du dessin (label 0) restent tels quels."""
    from scipy.ndimage import distance_transform_edt
    ink = reg == INK
    b = _boundary(reg) | ink
    b[0, :] = b[-1, :] = True
    b[:, 0] = b[:, -1] = True
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    core = dist > rr
    if not core.any():
        return reg, col
    iy, ix = distance_transform_edt(~core, return_distances=False, return_indices=True)
    lab = reg[iy, ix]
    del iy, ix, dist, core, b
    lab[ink] = INK
    return _relabel(lab, col)


def _relabel(lab, col):
    """Composantes connexes ; l'encre garde l'identifiant 0, les zones 1..n."""
    comb = lab.astype(np.int32)
    comb[lab == INK] = -1
    new = sk_label(comb, background=-1, connectivity=1).astype(np.int32)   # encre -> 0
    del comb
    n = int(new.max()) + 1
    ncol = np.zeros(n, np.int16)
    ncol[new.ravel()] = col[lab.ravel()]
    ncol[INK] = col[INK]
    return new, ncol


def _boundary(reg):
    b = np.zeros(reg.shape, bool)
    d = reg[:, 1:] != reg[:, :-1]
    b[:, 1:] |= d
    d = reg[1:, :] != reg[:-1, :]
    b[1:, :] |= d
    return b


def _label_points(reg):
    """Pour chaque zone : le point le plus éloigné de tout trait, et ce rayon libre (tableaux indexés par zone)."""
    b = _boundary(reg) | (reg == INK)
    b[0, :] = b[-1, :] = True
    b[:, 0] = b[:, -1] = True
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    n = int(reg.max()) + 1
    flat_r, flat_d = reg.ravel(), dist.ravel()
    order = np.lexsort((flat_d, flat_r))
    sr = flat_r[order]
    last = np.r_[np.nonzero(np.diff(sr))[0], len(sr) - 1]
    idx = order[last]
    ids = sr[last]
    xs = np.zeros(n, int)
    ys = np.zeros(n, int)
    rad = np.full(n, np.inf)
    yy, xx = np.divmod(idx, reg.shape[1])
    xs[ids], ys[ids], rad[ids] = xx, yy, flat_d[idx]
    rad[INK] = np.inf
    return xs, ys, rad, b


def _dark_details(col_map, palette, W, scale=1.0):
    """Tout petits détails plus foncés que leur entourage (fenêtres, portes, hublots...) : trop petits pour un
    numéro lisible, ils sont imprimés comme de petites marques pleines au lieu de disparaître."""
    L = rgb2lab(palette[None, :, :].astype(np.float64) / 255.0)[0][:, 0]
    comp = sk_label(col_map.astype(np.int32) + 1, background=0, connectivity=1)
    n = int(comp.max()) + 1
    area = np.bincount(comp.ravel(), minlength=n)
    amax = (W / 2200.0) ** 2 * 900 * scale               # ~ 1,5 mm² sur la page (plus en Expert)
    cand = (area >= 12) & (area <= amax)
    if not cand.any():
        return np.zeros(col_map.shape, bool)
    m = cand[comp]
    ring = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~m
    Lpix = L[col_map]
    inner = np.bincount(comp.ravel(), weights=(Lpix * m).ravel(), minlength=n) / np.maximum(area, 1)
    # luminosité moyenne de l'entourage de chaque petit détail
    lab_r = cv2.dilate((comp * m).astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int64)
    rs = np.bincount(lab_r[ring].ravel(), weights=Lpix[ring].ravel(), minlength=n)
    rc = np.bincount(lab_r[ring].ravel(), minlength=n)
    outer = rs / np.maximum(rc, 1)
    keep = cand & (rc > 0) & (outer - inner >= 18)
    # seulement des formes compactes (fenêtre, hublot, porte) : pas des morceaux de contour allongés
    from scipy.ndimage import find_objects
    sl = find_objects(comp)
    for i in np.nonzero(keep)[0]:
        if i == 0 or i - 1 >= len(sl) or sl[i - 1] is None:
            keep[i] = False
            continue
        ys, xs = sl[i - 1]
        hh, ww = ys.stop - ys.start, xs.stop - xs.start
        fill = area[i] / float(hh * ww)
        if fill < 0.45 or max(hh, ww) > 3.5 * max(1, min(hh, ww)):
            keep[i] = False
    return keep[comp]


def _full_labels(arr, palette, W, H):
    """Chaque pixel de l'image en pleine résolution reçoit la couleur de palette la plus proche :
    les formes suivent exactement le dessin d'origine. Lissage léger pour des bords nets sans liserés."""
    rgbW = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA)
    rgbW = cv2.bilateralFilter(rgbW, 7, 30, 5)
    labW = cv2.cvtColor(rgbW, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    labP = cv2.cvtColor(palette[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    lbl = np.empty(len(labW), np.int16)
    lbl[:] = _nearest(labW, labP)
    return _smooth_upscale(lbl.reshape(H, W), len(palette), W, H, 1.8)


def _restore_details(arr, col_map, palette, W, H, cell):
    """Petits détails (yeux, pupilles, reflets, fenêtres, lettres fines) que la réduction des couleurs à basse
    résolution a effacés : on les retrouve sur l'image en pleine résolution et on les remet."""
    rgbW = cv2.medianBlur(cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA), 5)
    labW = cv2.cvtColor(rgbW, cv2.COLOR_RGB2LAB).astype(np.float32)
    labP = cv2.cvtColor(palette[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    flat = labW.reshape(-1, 3)
    lblF = np.empty(len(flat), np.int16)
    for i in range(0, len(flat), 400000):
        ch = flat[i:i + 400000]
        lblF[i:i + 400000] = ((ch[:, None, :] - labP[None]) ** 2).sum(-1).argmin(1)
    lblF = _smooth_upscale(lblF.reshape(H, W), len(palette), W, H, 1.6)
    diff = lblF != col_map
    comp = sk_label(np.where(diff, lblF.astype(np.int32) + 1, 0), background=0, connectivity=1)
    n = int(comp.max()) + 1
    if n <= 1:
        return col_map
    area = np.bincount(comp.ravel(), minlength=n)
    from scipy.ndimage import find_objects
    sl = find_objects(comp)
    amin = (W / 2200.0) ** 2 * 120
    amax = cell * cell * 2.0
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if sl[i - 1] is None or not (amin <= area[i] <= amax):
            continue
        ys, xs = sl[i - 1]
        hh, ww = ys.stop - ys.start, xs.stop - xs.start
        if area[i] / float(hh * ww) >= 0.35 and min(hh, ww) >= 7:
            keep[i] = True
    m = keep[comp]
    return np.where(m, lblF, col_map).astype(col_map.dtype)


def _dark_spots(arr, W, H, scale=1.0):
    """Petites fenêtres / ouvertures sombres repérées directement sur l'image d'origine (avant réduction des
    couleurs, qui les efface souvent)."""
    g = cv2.cvtColor(cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    win = int(W / 2200.0 * 61) | 1
    bg = cv2.medianBlur(g.astype(np.uint8), min(win, 255) | 1).astype(np.float32)
    m = ((bg - g) > 40).astype(np.uint8)          # nettement plus foncé que son voisinage (échelle 0-255)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    amin = (W / 2200.0) ** 2 * 20
    amax = (W / 2200.0) ** 2 * 900 * scale
    a = st[:, cv2.CC_STAT_AREA]; w_ = st[:, cv2.CC_STAT_WIDTH]; h_ = st[:, cv2.CC_STAT_HEIGHT]
    fill = a / np.maximum(w_ * h_, 1)
    keep = (a >= amin) & (a <= amax) & (fill >= 0.45) & (np.maximum(w_, h_) <= 4 * np.maximum(np.minimum(w_, h_), 1))
    keep[0] = False
    return keep[lb]


def _ink_mask(arr, W, H):
    """Vrais traits noirs du dessin seulement (contour de la bouche, des yeux...) : noir neutre, fin et allongé.
    Les zones simplement foncées et colorées (bleu nuit, vert sapin...) restent des zones à colorier."""
    rgb = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    L, A, B = lab[:, :, 0], lab[:, :, 1] - 128, lab[:, :, 2] - 128
    dark = (((L < 62) & (np.hypot(A, B) < 22)) | (L < 40)).astype(np.uint8)   # noir, ou très foncé (mât, cadres)
    ks = max(9, int(round(W / 180)))
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    thick = cv2.dilate(thick, np.ones((3, 3), np.uint8))
    thin = (dark & (1 - thick)).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(thin, 8)
    keep = np.zeros(n, bool)
    if n > 1:
        w, h, a = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
        span = np.maximum(w, h)
        keep[1:] = (span >= max(40, W * 0.018)) & (a <= span * ks * 1.2)   # long et fin = un vrai trait
    m = keep[lbl]
    # bords lissés : les zones voisines ont des contours propres, sans « poils »
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.2) > 0.5


def process(img: Image.Image, box_w_px: int, box_h_px: int, n_colors=16, level="Medium", mystery=True,
            seed=0, num_pt=6.5, line_px=4, keep_ink=True, exact=False):
    """exact=False : couleurs détectées, les teintes presque identiques sont fusionnées (jamais de doublon).
    exact=True : on vise exactement n_colors couleurs sur la page."""
    if not exact:
        return _process_once(img, box_w_px, box_h_px, n_colors, level, mystery, seed, num_pt, line_px, keep_ink,
                             LEVELS[level]["de"])
    k_try, best = n_colors, None
    for _ in range(4):
        r = _process_once(img, box_w_px, box_h_px, k_try, level, mystery, seed, num_pt, line_px, keep_ink, 2.0)
        f = len(r["palette"])
        if best is None or abs(f - n_colors) < abs(len(best["palette"]) - n_colors) or (
                f <= n_colors and len(best["palette"]) > n_colors):
            best = r
        if f == n_colors:
            break
        k_try = max(2, k_try + (n_colors - f))
        if k_try > 64:
            break
    return best


def _process_once(img, box_w_px, box_h_px, n_colors, level, mystery, seed, num_pt, line_px, keep_ink, min_de):
    p = dict(LEVELS[level], k=n_colors)
    img = img.convert("RGB")            # image entière : jamais de recadrage (titres, bords gardés)
    W, H = _fit(img, box_w_px, box_h_px)
    arr = np.array(img)
    lbl_small, palette = _quantize(arr, p["k"], seed, min_de)
    k = len(palette)
    sigma = max(2.0, W / lbl_small.shape[1] * 2.2)
    col_map = _full_labels(arr, palette, W, H)   # formes exactes de l'image (yeux, pupilles, reflets, texte)
    ink = _ink_mask(arr, W, H) if keep_ink else np.zeros((H, W), bool)
    dotm = np.zeros((H, W), bool)
    if p["dots"] > 0:
        dd = _dark_details(col_map, palette, W, p["dots"]) | _dark_spots(arr, W, H, p["dots"])
        dd &= ~ink
        if dd.any():
            # couleur de chaque petit détail = couleur de palette la plus proche de sa couleur réelle
            rgbW = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA).astype(np.float64)
            ncd0, lcd0 = cv2.connectedComponents(dd.astype(np.uint8), connectivity=8)
            cnt = np.bincount(lcd0.ravel(), minlength=ncd0).astype(np.float64)
            mean = np.stack([np.bincount(lcd0.ravel(), weights=rgbW[..., c].ravel(), minlength=ncd0) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
            labp = rgb2lab(palette[None].astype(np.float64) / 255.0)[0]
            labm = rgb2lab(np.clip(mean, 0, 255)[None] / 255.0)[0]
            best = np.argmin(((labm[:, None, :] - labp[None]) ** 2).sum(-1), 1)
            col_map = np.where(dd, best[lcd0], col_map).astype(col_map.dtype)
        if keep_ink:
            ink |= dd       # petites fenêtres trop petites pour un numéro : dessinées en contour fin
        else:
            # style concurrent : fenêtres / petits détails foncés = petites cases numérotées, agrandies juste
            # assez pour qu'un numéro y tienne (jamais de surface noire imprimée)
            fmin = min(p["detail_pt"], num_pt) * DPI / 72.0
            r_need = need_radius(2, fmin, line_px)
            if dd.any():
                dist = cv2.distanceTransform(dd.astype(np.uint8), cv2.DIST_L2, 3)
                ncd, lcd = cv2.connectedComponents(dd.astype(np.uint8), connectivity=8)
                rin = np.zeros(ncd, np.float32)
                np.maximum.at(rin, lcd.ravel(), dist.ravel())
                grow = min(3, int(np.ceil(max(0.0, r_need - float(np.median(rin[1:]))))) + 1)
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
                lab_d = cv2.dilate(np.where(dd, col_map.astype(np.int32) + 1, 0).astype(np.uint16), ker)
                dotm = lab_d > 0
                col_map = np.where(dotm, lab_d.astype(np.int32) - 1, col_map).astype(col_map.dtype)
                del dist, lcd, lab_d

    if mystery:
        rgb_full = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA)
        cells = _cells(W, H, p["cell"], seed, rgb=rgb_full, elong=1.2)
        # les petites formes (fenêtres, petits motifs, yeux) restent entières : pas de fragments mystère dessus
        comp = sk_label(col_map.astype(np.int32) + 1, background=0, connectivity=1)
        carea = np.bincount(comp.ravel())
        small_comp = carea[comp] < (p["cell"] ** 2) * 1.2
        cells = np.where(small_comp, -1, cells)
        comb = col_map.astype(np.int64) * (int(cells.max()) + 2) + (cells + 1)
    else:
        comb = col_map.astype(np.int64)
    comb[ink] = -1
    if mystery:
        del rgb_full, cells, comp, carea, small_comp
    reg = sk_label(comb, background=-1, connectivity=1).astype(np.int32)    # encre -> 0, zones 1..n
    del comb
    import gc as _gc; _gc.collect()
    n = int(reg.max()) + 1
    col = np.zeros(n, np.int16)
    col[reg.ravel()] = col_map.ravel()
    col[INK] = k                                                               # pseudo-couleur « encre »

    fpx = num_pt * DPI / 72.0
    lab = rgb2lab(palette[None, :, :].astype(np.float64) / 255.0)[0]
    lab = np.vstack([lab, [[0.0, 0.0, 0.0]]])
    # place nécessaire selon le nombre réel de chiffres du numéro de chaque couleur (1-9 : un chiffre)
    ndc = np.array([1 if c + 1 <= 9 else 2 for c in range(k + 1)])
    needc = np.array([need_radius(int(d), fpx, line_px) for d in ndc])
    # détails fins (lettres, fenêtres, yeux) : numéro réduit jusqu'à la taille mini plutôt que de perdre le détail
    needminc = np.minimum(needc, [need_radius(int(d), min(p["detail_pt"], num_pt) * DPI / 72.0, line_px) for d in ndc])
    dark = np.zeros(k + 1, bool)
    dark[:k] = lab[:k, 0] < 22          # couleurs quasi noires (L* < 22)
    dark[k] = False
    minareac = np.pi * needc ** 2 * 1.3
    area = np.bincount(reg.ravel(), minlength=n)
    _x, _y, rad0, _b = _label_points(reg)
    # petits morceaux très foncés et isolés (pupille coupée par un reflet...) -> imprimés en noir
    dt = np.zeros(len(col), bool)
    if dt.any():
        reg, col = _to_ink(reg, col, dt)
        _x, _y, rad0, _b = _label_points(reg)
    area = np.bincount(reg.ravel(), minlength=int(reg.max()) + 1)
    def _isdot(reg_):
        a_ = np.bincount(reg_.ravel(), minlength=int(reg_.max()) + 1)
        d_ = np.bincount(reg_.ravel(), weights=dotm.ravel().astype(np.float64), minlength=len(a_))
        o = d_ / np.maximum(a_, 1) > 0.6
        o[INK] = False
        return o
    reg, col = _merge(reg, col, area < minareac[col], protect=(rad0 >= needminc[col]) | _isdot(reg), lab=lab)

    rr = line_px / 2.0 + 2.5
    reg, col = _open(reg, col, rr)
    for it in range(9):
        if it in (3, 6):
            reg, col = _open(reg, col, rr)
        xs, ys, rad, _b = _label_points(reg)
        small = rad < needc[col]
        small[INK] = False
        if not small.any():
            break
        isd = _isdot(reg)
        protect = (rad >= needminc[col]) | isd
        dark_tiny = np.zeros(len(col), bool)
        if dark_tiny.any():
            reg, col = _to_ink(reg, col, dark_tiny)
            continue
        if it >= 5:   # dernier recours : une zone où même le numéro réduit ne tient pas est fusionnée
            small = (rad < needminc[col]) 
            small[INK] = False
            reg, col = _merge_force(reg, col, small, lab=lab)
        else:
            reg, col = _merge(reg, col, small, protect=protect, lab=lab)
    # formes en grande partie perdues (ex. petit texte illisible) : on retire aussi les morceaux restants,
    # un détail à moitié coupé ferait plus d'effet qu'un détail absent
    orig = sk_label(col_map.astype(np.int32) + 1, background=0, connectivity=1)
    cur = col[reg]
    same = (cur == col_map) & (reg != INK)
    notink = (reg != INK).ravel()
    tot = np.bincount(orig.ravel(), weights=notink)
    kept = np.bincount(orig.ravel(), weights=same.ravel(), minlength=len(tot))
    small_shape = tot < 25 * float(np.median(minareac))
    lost = ((kept < 0.4 * tot) | (small_shape & (kept < 0.8 * tot))) & (tot > 0)
    # petites formes proches de même couleur = un mot / un motif : si le groupe est surtout perdu, tout le groupe part
    gap = max(9, int(W * 0.012))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    for c in np.unique(col_map):
        m = (col_map == c) & small_shape[orig] & (reg != INK)
        if not m.any():
            continue
        grp = sk_label(cv2.dilate(m.astype(np.uint8), kern) > 0, connectivity=2)
        g = np.where(m, grp, 0)
        gt = np.bincount(g.ravel(), weights=m.ravel())
        gk = np.bincount(g.ravel(), weights=(m & same).ravel(), minlength=len(gt))
        bad_g = (gk < 0.8 * gt) & (gt > 0)
        bad_g[0] = False
        if bad_g.any():
            lost[np.unique(orig[m & bad_g[g]])] = True
    nreg = int(reg.max()) + 1
    bad_px = np.bincount(reg.ravel(), weights=(same & lost[orig]).ravel(), minlength=nreg)
    area_r = np.bincount(reg.ravel(), minlength=nreg)
    bad = (bad_px > 0.5 * np.maximum(area_r, 1))
    bad[INK] = False
    if bad.any():
        bad_px = bad[reg]
        nr = int(reg.max()) + 1
        frac = np.bincount(reg.ravel(), weights=bad_px.ravel(), minlength=nr) / np.maximum(
            np.bincount(reg.ravel(), minlength=nr), 1)
        bad2 = frac > 0.5
        bad2[INK] = False
        if bad2.any():
            # chaque pixel des formes retirées reprend la zone voisine la plus proche (remplissage direct)
            from scipy.ndimage import distance_transform_edt
            m = bad2[reg]
            valid = ~m & (reg != INK)
            iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            fill = reg[iy, ix]
            reg, col = _relabel(np.where(m, fill, reg), col)
        reg, col = _open(reg, col, rr)
    # dernières zones trop petites pour un numéro entier (enfermées par les traits du dessin) : remplies comme du trait
    xs, ys, rad, _b = _label_points(reg)
    tiny = rad < needminc[col]
    tiny[INK] = False
    if tiny.any() and not keep_ink:
        # style concurrent : aucune surface noire -> la petite zone rejoint la zone voisine la plus proche
        from scipy.ndimage import distance_transform_edt
        for _ in range(2):
            m = tiny[reg]
            valid = ~m & (reg != INK)
            iy, ix = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            reg, col = _relabel(np.where(m, reg[iy, ix], reg), col)
            xs, ys, rad, _b = _label_points(reg)
            tiny = rad < needminc[col]
            tiny[INK] = False
            if not tiny.any():
                break
    if tiny.any():
        lab_map = np.where(tiny[reg], INK, reg)
        reg, col = _relabel(lab_map, col)
        xs, ys, rad, _b = _label_points(reg)
        tiny = rad < needminc[col]
        tiny[INK] = False
        if tiny.any():
            reg, col = _relabel(np.where(tiny[reg], INK, reg), col)
    area = np.bincount(reg.ravel(), minlength=int(reg.max()) + 1)
    real = np.nonzero(area > 0)[0]
    real = real[real != INK]
    used = np.unique(col[real])
    remap = np.full(k + 1, 255, np.int16)
    remap[used] = np.arange(len(used))
    colr = remap[col]
    palette = palette[used]
    xs, ys, rad, bnd = _label_points(reg)
    pix = colr[reg].astype(np.uint8)            # 255 = trait noir du dessin
    return dict(pix=pix, col=colr[real], palette=palette, xs=xs[real], ys=ys[real], rad=rad[real],
                boundary=bnd, W=W, H=H, font_px=fpx, line_px=line_px)


def _isolated(reg, col):
    """Zones sans aucune voisine de même couleur (hors traits)."""
    n = int(reg.max()) + 1
    nbrs = _adjacency(reg, n)
    iso = np.ones(n, bool)
    for r in range(n):
        for nb in nbrs[r]:
            if nb != INK and col[nb] == col[r]:
                iso[r] = False
                break
    return iso


def _to_ink(reg, col, mask):
    """Zones -> trait noir imprimé (détails très foncés trop petits pour un numéro : pupille, nez...)."""
    if not mask.any():
        return reg, col
    return _relabel(np.where(mask[reg], INK, reg), col)


def _merge_force(reg, col, small_mask, lab=None):
    """Fusion sans exception (dernier recours) : même couleur d'abord, sinon le plus long bord."""
    n = int(reg.max()) + 1
    area = np.bincount(reg.ravel(), minlength=n)
    nbrs = _adjacency(reg, n)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    area0 = area.copy()
    for r in np.argsort(area):
        if r == INK or not small_mask[r] or find(r) != r:
            continue
        if area[r] != area0[r]:      # a déjà grossi (morceaux réunis) : réévaluée à la passe suivante
            continue
        best, bscore = None, -1
        for nb, ln in nbrs[r].items():
            q = find(nb)
            if q == r or q == INK:
                continue
            if col[q] == col[r]:
                score = 10 ** 9 + ln
            elif lab is not None:     # couleur voisine la plus proche d'abord : l'image reste fidèle
                score = ln / (1.0 + float(np.linalg.norm(lab[col[q]] - lab[col[r]])) ** 2)
            else:
                score = ln
            if score > bscore:
                best, bscore = q, score
        if best is None:
            continue
        parent[r] = best
        area[best] += area[r]
        for nb, ln in nbrs[r].items():
            nbrs[best][nb] = nbrs[best].get(nb, 0) + ln
    roots = np.array([find(i) for i in range(n)])
    uniq, newid = np.unique(roots, return_inverse=True)
    return newid[reg].astype(np.int32), col[uniq]


def line_image(res, width_px=3, gray=70):
    """Page à colorier : uniquement des traits fins (aucune surface noire). Les traits du dessin sont
    réduits à leur ligne centrale puis tracés à l'épaisseur choisie."""
    from skimage.morphology import skeletonize
    b = res["boundary"].copy()
    ink = res["pix"] == 255
    if ink.any():
        b &= ~ink                                   # contours fermés + ligne centrale des traits du dessin
        n_i, lbl_i, st_i, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        small_i = np.zeros(n_i, bool)
        small_i[1:] = st_i[1:, cv2.CC_STAT_AREA] <= (res["W"] / 2200.0) ** 2 * 900 * 1.6
        dots = small_i[lbl_i]                         # petits détails foncés : marques pleines
        ink = ink & ~dots
        b |= dots & ~cv2.erode(dots.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # contour seulement
        sk = skeletonize(ink).astype(np.uint8)
        k3 = np.ones((3, 3), np.float32)
        for _ in range(10):                          # élagage des petites branches (« poils »)
            nb = cv2.filter2D(sk, -1, k3, borderType=cv2.BORDER_CONSTANT) - sk
            sk[(sk == 1) & (nb <= 1) & ~b] = 0
        b |= sk.astype(bool)
    b = b.astype(np.uint8)
    if width_px > 1:
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width_px, width_px))
        b = cv2.dilate(b, kk)
    f = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 0.7)
    f = np.clip(f * 1.15, 0, 1)
    if isinstance(gray, (tuple, list)):
        c = np.array(gray, np.float32)[None, None, :]
        return (255 - f[:, :, None] * (255 - c)).astype(np.uint8)
    return (255 - f * (255 - gray)).astype(np.uint8)


def font_px(res, i):
    """Taille uniforme ; réduite (75 % mini) uniquement si la zone est étroite. Le numéro ne touche jamais un trait."""
    f = res["font_px"]
    nd = len(str(int(res["col"][i]) + 1))
    clear = res["rad"][i] - res["line_px"] / 2.0 - 4.0
    fit = clear / HALF_DIAG[nd]
    return float(max(min(f, fit), 1.0))   # jamais plus grand que l'espace libre (>= 4,5 pt garanti par le moteur)


def solution_image(res):
    pal = np.zeros((256, 3), np.uint8)
    pal[:len(res["palette"])] = res["palette"]
    pal[255] = (25, 22, 20)                      # traits noirs du dessin
    img = pal[res["pix"]]
    b = res["boundary"]
    img[b] = (img[b].astype(np.float32) * 0.62).astype(np.uint8)          # découpage visible mais discret
    return img
