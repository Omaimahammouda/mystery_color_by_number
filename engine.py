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
    "Simple":   dict(cell=130),
    "Medium":   dict(cell=95),
    "Detailed": dict(cell=72),
    "Expert":   dict(cell=56),
}
# Demi-diagonale du cadre d'un numéro (police DejaVu Sans), en fraction de la taille de police
HALF_DIAG = {1: 0.50, 2: 0.74}
SHRINK_MIN = 0.75     # une couleur rare peut avoir un numéro jusqu'à 75 % de la taille choisie


def need_radius(n_digits, font_px, line_px):
    """Rayon libre nécessaire pour qu'un numéro tienne entier, sans toucher aucun trait."""
    return HALF_DIAG[n_digits] * font_px + line_px / 2.0 + 3.0
DPI = 300
MIN_DE = 10.0   # écart minimum (CIEDE2000) entre deux couleurs de la palette : aucun doublon


def _fit(img, box_w, box_h):
    w, h = img.size
    s = min(box_w / w, box_h / h)
    return max(1, int(w * s)), max(1, int(h * s))


def _quantize(img_rgb, k, seed=0):
    """Palette fidèle : beaucoup de couleurs d'abord, puis fusion des plus proches.
    Les petites couleurs vives (bouche rouge, yeux...) survivent ; les quasi-doublons sont fusionnés."""
    h, w = img_rgb.shape[:2]
    s = 720 / max(h, w)
    small = cv2.resize(img_rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.pyrMeanShiftFiltering(small, 6, 14)
    lab = rgb2lab(small).reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(seed)
    samp = lab[rng.choice(len(lab), min(40000, len(lab)), replace=False)]
    k0 = min(48, len(np.unique(np.round(samp), axis=0)))
    km = KMeans(n_clusters=k0, n_init=2, random_state=seed).fit(samp)
    C = km.cluster_centers_.copy()
    d = ((lab[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    lbl = d.argmin(1)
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
        bi, bj, min_de = min(pairs, key=lambda p: p[2])
        if min_de >= MIN_DE:
            if m <= k:
                break
            # trop de couleurs : on fusionne d'abord les grandes zones proches, jamais les petites couleurs vives
            bi, bj, _ = min(pairs, key=lambda p: p[2] * (min(counts[p[0]], counts[p[1]]) / tot) ** 0.05)
        ca, cb = counts[bi], counts[bj]
        centers[bi] = (centers[bi] * ca + centers[bj] * cb) / (ca + cb)
        counts[bi] = ca + cb
        del centers[bj], counts[bj]
    centers = np.array(centers)
    d = ((lab[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    lab_lbl = d.argmin(1).reshape(small.shape[:2])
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
    rgb = np.clip(lab2rgb(centers[None, :, :])[0] * 255 + 0.5, 0, 255).astype(np.uint8)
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


def _cells(W, H, cell, seed=0):
    """Fragments organiques : Voronoï sur grille jitterée + déformation douce."""
    rng = np.random.default_rng(seed + 1)
    xs = np.arange(cell / 2, W + cell, cell)
    ys = np.arange(cell / 2, H + cell, cell * 0.87)
    pts = []
    for j, y in enumerate(ys):
        off = (cell / 2) if j % 2 else 0
        for x in xs:
            pts.append((x + off + rng.uniform(-.38, .38) * cell, y + rng.uniform(-.38, .38) * cell))
    tree = cKDTree(np.array(pts))
    gw, gh = max(2, W // int(cell * 1.6)), max(2, H // int(cell * 1.6))
    nx = cv2.resize(rng.standard_normal((gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    ny = cv2.resize(rng.standard_normal((gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    amp = cell * 0.33
    out = np.empty((H, W), np.int32)
    xx = np.arange(W, dtype=np.float32)
    step = max(1, 400000 // W)
    for y0 in range(0, H, step):
        y1 = min(H, y0 + step)
        yy = np.arange(y0, y1, dtype=np.float32)
        X = (xx[None, :] + nx[y0:y1] * amp).ravel()
        Y = (yy[:, None] + ny[y0:y1] * amp).ravel()
        _, idx = tree.query(np.column_stack([X, Y]), workers=-1)
        out[y0:y1] = idx.reshape(y1 - y0, W)
    return out


def _adjacency(reg, n):
    a = np.concatenate([reg[:, 1:].ravel(), reg[1:, :].ravel()]).astype(np.int64)
    b = np.concatenate([reg[:, :-1].ravel(), reg[:-1, :].ravel()]).astype(np.int64)
    m = a != b
    a, b = a[m], b[m]
    key = np.concatenate([a * n + b, b * n + a])
    u, cnt = np.unique(key, return_counts=True)
    src, dst = u // n, u % n
    nbrs = [dict() for _ in range(n)]
    for s, d, c in zip(src.tolist(), dst.tolist(), cnt.tolist()):
        nbrs[s][d] = c
    return nbrs


def _merge(reg, col, small_mask, floor=0, lab=None):
    """Fusionne les petites régions : d'abord avec un voisin de même couleur, sinon le plus long bord.
    Une couleur rare (bouche, yeux...) garde toujours sa plus grande zone : elle ne disparaît jamais."""
    n = int(reg.max()) + 1
    area = np.bincount(reg.ravel(), minlength=n)
    col_area = np.bincount(col.astype(int), weights=area, minlength=int(col.max()) + 1)
    rare = col_area[col] < 0.03 * area.sum()
    biggest = np.zeros(n, bool)
    for c in np.unique(col):
        idx = np.nonzero(col == c)[0]
        biggest[idx[np.argmax(area[idx])]] = True
    keep = rare & (biggest | (area >= floor))
    nbrs = _adjacency(reg, n)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in np.argsort(area):
        if not small_mask[r] or find(r) != r:
            continue
        best, bscore = None, -1
        if keep[r] and not any(find(nb) != r and col[find(nb)] == col[r] for nb in nbrs[r]):
            continue
        for nb, ln in nbrs[r].items():
            q = find(nb)
            if q == r:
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
    paraîtrait fermée et sans numéro. Chaque pixel reprend la zone « solide » la plus proche."""
    from scipy.ndimage import distance_transform_edt
    b = _boundary(reg)
    b[0, :] = b[-1, :] = True
    b[:, 0] = b[:, -1] = True
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    core = dist > rr
    if not core.any():
        return reg, col
    _, (iy, ix) = distance_transform_edt(~core, return_indices=True)
    lab = reg[iy, ix]
    # re-découpage en composantes connexes : une zone coupée en deux devient deux zones
    comb = lab.astype(np.int64)
    new = sk_label(comb, background=-1, connectivity=1).astype(np.int32)
    if new.min() == 1:
        new -= 1
    n = int(new.max()) + 1
    ncol = np.zeros(n, np.int16)
    ncol[new.ravel()] = col[lab.ravel()]
    return new, ncol


def _boundary(reg):
    b = np.zeros(reg.shape, bool)
    d = reg[:, 1:] != reg[:, :-1]
    b[:, 1:] |= d
    d = reg[1:, :] != reg[:-1, :]
    b[1:, :] |= d
    return b


def _label_points(reg):
    b = _boundary(reg)
    b[0, :] = b[-1, :] = True
    b[:, 0] = b[:, -1] = True
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    flat_r, flat_d = reg.ravel(), dist.ravel()
    order = np.lexsort((flat_d, flat_r))
    sr = flat_r[order]
    last = np.r_[np.nonzero(np.diff(sr))[0], len(sr) - 1]
    idx = order[last]
    ys, xs = np.divmod(idx, reg.shape[1])
    return xs, ys, flat_d[idx], b


def process(img: Image.Image, box_w_px: int, box_h_px: int, n_colors=16, level="Medium", mystery=True,
            seed=0, num_pt=7.0, line_px=3):
    p = dict(LEVELS[level], k=n_colors)
    img = img.convert("RGB")
    W, H = _fit(img, box_w_px, box_h_px)
    arr = np.array(img)
    lbl_small, palette = _quantize(arr, p["k"], seed)
    k = len(palette)
    sigma = max(2.0, W / lbl_small.shape[1] * 2.2)
    col_map = _smooth_upscale(lbl_small, k, W, H, sigma)

    if mystery:
        cells = _cells(W, H, p["cell"], seed)
        comb = col_map.astype(np.int64) * (int(cells.max()) + 1) + cells
    else:
        comb = col_map.astype(np.int64)
    reg = sk_label(comb, background=-1, connectivity=1).astype(np.int32)
    if reg.min() == 1:
        reg -= 1
    n = int(reg.max()) + 1
    col = np.zeros(n, np.int16)
    col[reg.ravel()] = col_map.ravel()

    fpx = num_pt * DPI / 72.0
    r2 = need_radius(2, fpx, line_px)
    min_area = np.pi * r2 ** 2 * 1.3
    area = np.bincount(reg.ravel(), minlength=n)
    lab = rgb2lab(palette[None, :, :].astype(np.float64) / 255.0)[0]
    reg, col = _merge(reg, col, area < min_area, floor=min_area * 0.18, lab=lab)

    def needs(c):
        # numéros définitifs : les couleurs sont renumérotées à la fin, on prend le pire cas (2 chiffres si > 9 couleurs)
        nd = 2 if k > 9 else 1
        return need_radius(nd, fpx, line_px)

    rr = line_px / 2.0 + 2.5
    reg, col = _open(reg, col, rr)
    for it in range(8):
        if it in (3, 6):
            reg, col = _open(reg, col, rr)
        xs, ys, rad, _b = _label_points(reg)
        need = needs(col)
        last = it >= 5
        small = rad < (need if last else need)
        if not small.any():
            break
        # couleurs rares : on accepte un numéro réduit (75 %) tant qu'il tient ; sinon fusion obligatoire
        floor = 0 if last else min_area * 0.18
        if last:
            small = rad < need * SHRINK_MIN + (1 - SHRINK_MIN) * (line_px / 2.0 + 3.0)
            reg, col = _merge_force(reg, col, small, lab=lab)
        else:
            reg, col = _merge(reg, col, small, floor=floor, lab=lab)
    used = np.unique(col)
    remap = np.full(int(col.max()) + 1, -1, np.int16)
    remap[used] = np.arange(len(used))
    col = remap[col]
    palette = palette[used]
    xs, ys, rad, bnd = _label_points(reg)
    return dict(pix=col[reg].astype(np.uint8), col=col, palette=palette, xs=xs, ys=ys, rad=rad,
                boundary=bnd, W=W, H=H, font_px=fpx, line_px=line_px)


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

    for r in np.argsort(area):
        if not small_mask[r] or find(r) != r:
            continue
        best, bscore = None, -1
        for nb, ln in nbrs[r].items():
            q = find(nb)
            if q == r:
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
    """Image des traits (fond blanc), anti-aliasée."""
    b = res["boundary"].astype(np.uint8)
    if width_px > 1:
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width_px, width_px))
        b = cv2.dilate(b, kk)
    f = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 0.7)
    f = np.clip(f * 1.15, 0, 1)
    out = (255 - f * (255 - gray)).astype(np.uint8)
    return out


def font_px(res, i):
    """Taille uniforme ; réduite (75 % mini) uniquement si la zone est étroite. Le numéro ne touche jamais un trait."""
    f = res["font_px"]
    nd = len(str(int(res["col"][i]) + 1))
    clear = res["rad"][i] - res["line_px"] / 2.0 - 3.0
    fit = clear / HALF_DIAG[nd]
    return float(max(min(f, fit), 1.0))


def solution_image(res):
    pal = np.asarray(res["palette"], np.uint8)
    img = pal[res["pix"]]
    b = res["boundary"]
    img[b] = (img[b] * 0.75).astype(np.uint8)
    return img
