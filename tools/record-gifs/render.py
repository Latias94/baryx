"""Rasterize the recorder's solid debug stream with a shared, non-dithered GIF palette."""
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'docs/assets/gifs'
TITLES = {
    'pyramid-3d': 'Pyramid impact', 'rollback-replay': 'Rollback replay',
    'character-stairs': 'Virtual character', 'tumbler-2d': 'Rotating tumbler',
    'ragdoll-active': 'Pose recovery', 'large-world-f64': 'Precision at 50 km',
    'vehicle-3d': '3D vehicle', 'joints-bridge': 'Revolute bridge',
    'softbody-cloth': 'SoftBody cloth & volume', 'buoyancy-raft': 'Buoyancy & raft',
    'breakable-bridge': 'Breakable bridge', 'voxel-vhacd': 'Voxel & VHACD arch',
}
W, H, SS = 480, 300, 3
BG, GRID, EDGE = '#0f172a', '#1d2e46', '#344c68'
WHITE, GREY = '#f1f5f9', '#a3b9d3'
CYAN, MINT, GOLD, RED = '#39dbff', '#45efb5', '#ffc55c', '#ff796e'
CONTACT_HEX = '#ff4660'

INK_BY_CODE = {
    '344c68ff': EDGE,
    'a3b9d3ff': GREY,
    'f1f5f9ff': WHITE,
    '39dbffff': CYAN,
    '45efb5ff': MINT,
    'ffc55cff': GOLD,
    'ff796eff': RED,
    'ff4660ff': CONTACT_HEX,
}


def hex_to_rgb(h):
    return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))


BG_RGB = hex_to_rgb(BG)
GRID_RGB = hex_to_rgb(GRID)
EDGE_RGB = hex_to_rgb(EDGE)
WHITE_RGB = hex_to_rgb(WHITE)
GREY_RGB = hex_to_rgb(GREY)
CYAN_RGB = hex_to_rgb(CYAN)
MINT_RGB = hex_to_rgb(MINT)
GOLD_RGB = hex_to_rgb(GOLD)
RED_RGB = hex_to_rgb(RED)
CONTACT_RGB = hex_to_rgb(CONTACT_HEX)

INK_RGB = {
    '344c68ff': EDGE_RGB,
    'a3b9d3ff': GREY_RGB,
    'f1f5f9ff': WHITE_RGB,
    '39dbffff': CYAN_RGB,
    '45efb5ff': MINT_RGB,
    'ffc55cff': GOLD_RGB,
    'ff796eff': RED_RGB,
    'ff4660ff': CONTACT_RGB,
}


def blend_rgb(a, b, t):
    return (
        max(0, min(255, round(a[0] + (b[0] - a[0]) * t))),
        max(0, min(255, round(a[1] + (b[1] - a[1]) * t))),
        max(0, min(255, round(a[2] + (b[2] - a[2]) * t))),
    )


def shade_rgb(rgb, factor):
    # Subtle cool navy ambient floor in deep shadows for cohesive dark-canvas lighting.
    amb = 0.14 * max(0.0, 1.0 - factor)
    return (
        max(0, min(255, round(rgb[0] * factor + BG_RGB[0] * amb))),
        max(0, min(255, round(rgb[1] * factor + BG_RGB[1] * amb))),
        max(0, min(255, round(rgb[2] * factor + BG_RGB[2] * amb))),
    )


def crease_rgb(code, rgb):
    if code == '344c68ff':
        # Lighten dark slate creases so dark floors and lower voxel terraces read crisply.
        return shade_rgb(rgb, 1.38)
    return blend_rgb(BG_RGB, rgb, 0.24)


def palette():
    seen = set()
    entries = []

    def add(rgb):
        if rgb not in seen:
            seen.add(rgb)
            entries.append(rgb)

    add(BG_RGB)
    for t in (0.25, 0.50, 0.75, 1.0):
        add(blend_rgb(BG_RGB, GRID_RGB, t))
    for t in (0.20, 0.40, 0.60, 0.80, 1.0):
        add(blend_rgb(BG_RGB, CONTACT_RGB, t))

    main_inks = [
        ('344c68ff', EDGE_RGB),
        ('a3b9d3ff', GREY_RGB),
        ('f1f5f9ff', WHITE_RGB),
        ('39dbffff', CYAN_RGB),
        ('45efb5ff', MINT_RGB),
        ('ffc55cff', GOLD_RGB),
        ('ff796eff', RED_RGB),
    ]
    for code, rgb in main_inks:
        # 16 flat-shading steps from 0.34 to 1.05.
        for i in range(16):
            s = 0.34 + (1.05 - 0.34) * i / 15.0
            add(shade_rgb(rgb, s))
        # Crease color + anti-aliased edge ramps against BG (including 0.24 water & 0.28 2D fill).
        add(crease_rgb(code, rgb))
        for t in (0.14, 0.24, 0.28, 0.44, 0.62, 0.82):
            add(blend_rgb(BG_RGB, rgb, t))

    # Extra underwater cyan-tinted shades for submerged buoyancy-raft faces.
    for rgb in (WHITE_RGB, CYAN_RGB, GOLD_RGB, RED_RGB):
        for s in (0.42, 0.58, 0.74, 0.90, 1.02):
            add(blend_rgb(shade_rgb(rgb, s), CYAN_RGB, 0.24))

    assert len(entries) <= 256, f'palette overflow: {len(entries)} > 256'
    colors = bytearray()
    for r, g, b in entries:
        colors.extend((r, g, b))
    # Pad unused slots with BG so PIL always gets 768 bytes cleanly.
    while len(colors) < 768:
        colors.extend(BG_RGB)
    result = Image.new('P', (1, 1))
    result.putpalette(colors)
    return result


def normalize(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l <= 1e-12:
        return (0.0, 1.0, 0.0)
    inv = 1.0 / l
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


LIGHT_DEFAULT = normalize((0.42, 0.78, 0.46))
LIGHT_VEHICLE = normalize((-0.46, 0.78, -0.42))


class Camera:
    """Right-handed oblique projection: px = x0 + s*(u . p), py = y0 - s*(v . p).

    Camera-facing normal & exact oblique depth axis is w = u x v.
    For outward CCW triangles, screen-space signed area A2d = -s^2 * (w . n),
    so front-facing triangles satisfy A2d < 0 iff w . n > 0.
    """

    def __init__(self, x0, y0, scale, u, v, light=LIGHT_DEFAULT, shift=(0.0, 0.0, 0.0)):
        self.x0 = x0
        self.y0 = y0
        self.scale = scale
        self.u = u
        self.v = v
        self.w = cross(u, v)
        self.view = normalize(self.w)
        self.light = light
        self.shift = shift

    def project(self, p):
        x = p[0] + self.shift[0]
        y = p[1] + self.shift[1]
        z = p[2] + self.shift[2]
        u = self.u
        v = self.v
        s = self.scale
        return (
            self.x0 + s * (u[0] * x + u[1] * y + u[2] * z),
            self.y0 - s * (v[0] * x + v[1] * y + v[2] * z),
        )

    def depth(self, p):
        w = self.w
        return w[0] * p[0] + w[1] * p[1] + w[2] * p[2]


@lru_cache(None)
def font(size):
    for family in ('arialbd.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf'):
        try:
            return ImageFont.truetype(family, size * SS)
        except OSError:
            pass
    return ImageFont.load_default(size=size * SS)


def px(p):
    return (round(p[0] * SS), round(p[1] * SS))


class Canvas:
    def __init__(self):
        self.image = Image.new('RGB', (W * SS, H * SS), BG_RGB)
        self.draw = ImageDraw.Draw(self.image)

    def line(self, a, b, color, width=1.4):
        self.draw.line((px(a), px(b)), color, max(1, round(width * SS)))

    def dot(self, p, r, color):
        x, y = p
        self.draw.ellipse((px((x - r, y - r)), px((x + r, y + r))), color)

    def text(self, x, y, value, color=GREY, size=12, anchor='lm'):
        self.draw.text(px((x, y)), value, font=font(size), fill=color, anchor=anchor)

    def floor(self, y):
        for x in range(-240, 721, 40):
            self.line((x, y - 16), (x - 112, y + 40), GRID_RGB, 0.8)
        for offset in range(-16, 50, 8):
            self.line((0, y + offset), (W, y + offset), GRID_RGB, 0.8)
        self.line((0, y), (W, y), EDGE_RGB, 1)

    def mark_4c(self, x0=16.0, y0=10.0, height=20.0):
        # Exact geometry from docs/assets/logo-dark.svg (viewBox 64x64, bounds x=[15.5..49.5], y=[7..57]).
        s = height / 50.0

        def pt(ux, uy):
            return px((x0 + (ux - 15.5) * s, y0 + (uy - 7.0) * s))

        upper = [pt(15.5, 7.0), pt(35.5, 7.0)]
        for i in range(1, 25):
            a = -math.pi / 2.0 + math.pi * i / 24.0
            upper.append(pt(35.5 + 11.0 * math.cos(a), 18.0 + 11.0 * math.sin(a)))
        upper.append(pt(15.5, 29.0))
        self.draw.polygon(upper, fill=WHITE_RGB)
        lower = [pt(35.5, 29.0)]
        for i in range(1, 29):
            a = -math.pi / 2.0 + math.pi * i / 28.0
            lower.append(pt(35.5 + 14.0 * math.cos(a), 43.0 + 14.0 * math.sin(a)))
        lower.extend([pt(15.5, 57.0), pt(15.5, 41.5)])
        self.draw.polygon(lower, fill=CYAN_RGB)

    def hud(self, name, tick, count, status, frame, length):
        for top, bottom in [(0, 40), (268, 300)]:
            self.draw.rectangle((px((0, top)), px((W, bottom))), BG_RGB)
        for y in [40, 268]:
            self.line((0, y), (W, y), GRID_RGB, 1)
        self.mark_4c()
        self.text(40, 20, TITLES[name], WHITE_RGB, 17)
        self.text(345, 21, f'TICK  {int(tick):03}', GREY_RGB, 12, 'rm')
        self.text(464, 21, f'BODIES  {int(count):02}', GREY_RGB, 12, 'rm')
        color = RED_RGB if ('DIVERGED' in status or 'FRACTURED' in status) else MINT_RGB
        self.dot((19, 284), 3, color)
        self.text(30, 284, status, color)
        self.line((361, 284), (464, 284), EDGE_RGB, 2)
        self.line((361, 284), (361 + 103 * (frame + 1) / length, 284), color, 2)


def qkey(p):
    return (round(p[0] * 100000.0), round(p[1] * 100000.0), round(p[2] * 100000.0))


def ekey(k0, k1):
    return (k0, k1) if k0 <= k1 else (k1, k0)


def compute_shade(n, cam):
    diff = max(0.0, dot(n, cam.light))
    hemi = 0.5 + 0.5 * n[1]
    ndv = max(0.0, dot(n, cam.view))
    rim = (1.0 - ndv) * (1.0 - ndv)
    val = 0.28 + 0.56 * diff + 0.20 * hemi + 0.08 * rim
    return 0.34 if val < 0.34 else 1.05 if val > 1.05 else val


def prepare_mesh_items(tris, cam, crease_dot=0.80):
    """Build drawable solid triangle items with crease + silhouette edge detection.

    Each input tuple is (code, a, b, c, double_sided).
    Returns list of (depth, pts_2d, fill_rgb, crease_segments_2d, crease_col).
    """
    edge_info = defaultdict(list)
    meta = []
    proj = cam.project
    w = cam.w
    for code, a, b, c, ds in tris:
        e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        nx = e1[1] * e2[2] - e1[2] * e2[1]
        ny = e1[2] * e2[0] - e1[0] * e2[2]
        nz = e1[0] * e2[1] - e1[1] * e2[0]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl <= 1e-12:
            continue
        inv = 1.0 / nl
        n = (nx * inv, ny * inv, nz * inv)
        pa, pb, pc = proj(a), proj(b), proj(c)
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        front = area2 < -1e-6
        ka, kb, kc = qkey(a), qkey(b), qkey(c)
        e01 = ekey(ka, kb)
        e12 = ekey(kb, kc)
        e20 = ekey(kc, ka)
        if not ds:
            edge_info[(code, e01)].append((n, front))
            edge_info[(code, e12)].append((n, front))
            edge_info[(code, e20)].append((n, front))
            if not front:
                continue
        else:
            edge_info[(code, e01)].append((n, True))
            edge_info[(code, e12)].append((n, True))
            edge_info[(code, e20)].append((n, True))
            if abs(area2) <= 1e-6:
                continue
            if dot(n, w) < 0.0:
                n = (-n[0], -n[1], -n[2])
        meta.append((code, a, b, c, ds, n, pa, pb, pc, e01, e12, e20))

    items = []
    for code, a, b, c, ds, n, pa, pb, pc, e01, e12, e20 in meta:
        cx = (a[0] + b[0] + c[0]) / 3.0
        cy = (a[1] + b[1] + c[1]) / 3.0
        cz = (a[2] + b[2] + c[2]) / 3.0
        depth = w[0] * cx + w[1] * cy + w[2] * cz
        rgb = INK_RGB[code]
        fill = shade_rgb(rgb, compute_shade(n, cam))
        ccol = crease_rgb(code, rgb)
        segs = []
        for ek, p0, p1 in ((e01, pa, pb), (e12, pb, pc), (e20, pc, pa)):
            adj = edge_info[(code, ek)]
            if len(adj) == 2:
                (n0, f0), (n1, f1) = adj
                if ds:
                    if abs(dot(n0, n1)) > 0.86:
                        continue
                else:
                    # Suppress interior smooth seams; keep sharp creases AND silhouette edges!
                    if f0 and f1 and dot(n0, n1) > crease_dot:
                        continue
            segs.append((p0, p1))
        items.append((depth, (px(pa), px(pb), px(pc)), fill, segs, ccol))
    return items


def draw_sorted_items(canvas, items, edge_width=0.9):
    items.sort(key=lambda it: it[0])
    draw_poly = canvas.draw.polygon
    draw_line = canvas.line
    for _, pts, fill, segs, ccol in items:
        draw_poly(pts, fill=fill)
        for p0, p1 in segs:
            draw_line(p0, p1, ccol, edge_width)


def clip_tri_plane_y0(a, b, c, e_flags, keep_above):
    """Clip triangle (a, b, c) against horizontal plane y = 0.

    e_flags = (ab_crease, bc_crease, ca_crease).
    Returns list of (v0, v1, v2, (e01, e12, e20)) with new cut edges marked False.
    """
    verts = [a, b, c]
    inside = [(v[1] >= 0.0) if keep_above else (v[1] <= 0.0) for v in verts]
    cnt = inside[0] + inside[1] + inside[2]
    if cnt == 0:
        return []
    if cnt == 3:
        return [(a, b, c, e_flags)]

    def interp(p, q):
        dy = q[1] - p[1]
        t = 0.0 if abs(dy) <= 1e-12 else -p[1] / dy
        return (p[0] + (q[0] - p[0]) * t, 0.0, p[2] + (q[2] - p[2]) * t)

    out_v = []
    out_e = []
    for i in range(3):
        j = (i + 1) % 3
        vi, vj = verts[i], verts[j]
        ii, ij = inside[i], inside[j]
        ef = e_flags[i]
        if ii and ij:
            out_v.append(vi)
            out_e.append(ef)
        elif ii and not ij:
            out_v.append(vi)
            out_e.append(ef)
            out_v.append(interp(vi, vj))
            out_e.append(False)  # cut edge along y = 0
        elif not ii and ij:
            out_v.append(interp(vi, vj))
            out_e.append(ef)
    if len(out_v) == 3:
        return [(out_v[0], out_v[1], out_v[2], (out_e[0], out_e[1], out_e[2]))]
    if len(out_v) == 4:
        return [
            (out_v[0], out_v[1], out_v[2], (out_e[0], out_e[1], False)),
            (out_v[0], out_v[2], out_v[3], (False, out_e[2], out_e[3])),
        ]
    return []


def prepare_split_buoyancy(tris, cam, crease_dot=0.80):
    """Clip solid triangles by y = 0 into (below_water_items, above_water_items)."""
    edge_info = defaultdict(list)
    meta = []
    proj = cam.project
    w = cam.w
    for code, a, b, c, _ in tris:
        e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        nx = e1[1] * e2[2] - e1[2] * e2[1]
        ny = e1[2] * e2[0] - e1[0] * e2[2]
        nz = e1[0] * e2[1] - e1[1] * e2[0]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl <= 1e-12:
            continue
        inv = 1.0 / nl
        n = (nx * inv, ny * inv, nz * inv)
        pa, pb, pc = proj(a), proj(b), proj(c)
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        front = area2 < -1e-6
        ka, kb, kc = qkey(a), qkey(b), qkey(c)
        e01, e12, e20 = ekey(ka, kb), ekey(kb, kc), ekey(kc, ka)
        edge_info[(code, e01)].append((n, front))
        edge_info[(code, e12)].append((n, front))
        edge_info[(code, e20)].append((n, front))
        if not front:
            continue
        meta.append((code, a, b, c, n, e01, e12, e20))

    below, above = [], []
    for code, a, b, c, n, e01, e12, e20 in meta:
        rgb = INK_RGB[code]
        fill = shade_rgb(rgb, compute_shade(n, cam))
        ccol = crease_rgb(code, rgb)
        ef = []
        for ek in (e01, e12, e20):
            adj = edge_info[(code, ek)]
            if len(adj) == 2:
                (n0, f0), (n1, f1) = adj
                if f0 and f1 and dot(n0, n1) > crease_dot:
                    ef.append(False)
                    continue
            ef.append(True)
        e_flags = (ef[0], ef[1], ef[2])
        for keep_above, bucket in ((False, below), (True, above)):
            for v0, v1, v2, sub_ef in clip_tri_plane_y0(a, b, c, e_flags, keep_above):
                p0, p1, p2 = proj(v0), proj(v1), proj(v2)
                cx = (v0[0] + v1[0] + v2[0]) / 3.0
                cy = (v0[1] + v1[1] + v2[1]) / 3.0
                cz = (v0[2] + v1[2] + v2[2]) / 3.0
                depth = w[0] * cx + w[1] * cy + w[2] * cz
                segs = []
                if sub_ef[0]:
                    segs.append((p0, p1))
                if sub_ef[1]:
                    segs.append((p1, p2))
                if sub_ef[2]:
                    segs.append((p2, p0))
                bucket.append((depth, (px(p0), px(p1), px(p2)), fill, segs, ccol))
    return below, above


def draw_layered_3d(canvas, tris, cam, floor_y=None, edge_width=0.9):
    if floor_y is None:
        draw_sorted_items(canvas, prepare_mesh_items(tris, cam), edge_width)
        return
    floor_tris = []
    body_tris = []
    for t in tris:
        _, a, b, c, _ = t
        if max(a[1], b[1], c[1]) <= floor_y:
            floor_tris.append(t)
        else:
            body_tris.append(t)
    if floor_tris:
        draw_sorted_items(canvas, prepare_mesh_items(floor_tris, cam), edge_width)
    if body_tris:
        draw_sorted_items(canvas, prepare_mesh_items(body_tris, cam), edge_width)


def render(name, raw, frame, length, pal):
    header, *records = raw.splitlines()
    tick, count, status = header.split(maxsplit=2)
    canvas = Canvas()
    tris, ds_tris, lines, points, contacts = [], [], [], [], []
    for record in records:
        kind, ink, *coords = record.split()
        p = tuple(map(float, coords))
        if kind == 'tri':
            tris.append((ink, p[:3], p[3:6], p[6:9], False))
        elif kind == 'tri_ds':
            ds_tris.append((ink, p[:3], p[3:6], p[6:9], True))
        elif kind == 'line':
            lines.append((ink, p[:3], p[3:6]))
        elif kind == 'point':
            if ink == 'ff4660ff':
                contacts.append(p)
            else:
                points.append((ink, p))

    if name == 'tumbler-2d':
        for i in range(0, W, 24):
            for j in range(58, 266, 24):
                canvas.dot((i, j), 0.8, GRID_RGB)

        def project(p):
            return (240.0 + 31.0 * p[0], 154.0 - 31.0 * p[1])

        # Box2D v3 style: translucent 28% filled shapes + crisp wireframe outlines.
        draw_poly = canvas.draw.polygon
        for ink, a, b, c, _ in tris:
            fill = blend_rgb(BG_RGB, INK_RGB[ink], 0.28)
            draw_poly((px(project(a)), px(project(b)), px(project(c))), fill=fill)
        for ink, a, b in lines:
            canvas.line(project(a), project(b), INK_RGB[ink], 1.6)
        for p in contacts:
            canvas.dot(project(p), 2.1, CONTACT_RGB)
        for y, ink, label in [(122, GOLD_RGB, 'BOX'), (154, MINT_RGB, 'CIRCLE'), (186, RED_RGB, 'CAPSULE')]:
            canvas.dot((22, y), 3, ink)
            canvas.text(33, y, label, GREY_RGB, 11)
        canvas.text(453, 154, '2D', EDGE_RGB, 26, 'rm')

    elif name == 'large-world-f64':
        for row, (code, ink_rgb, label) in enumerate(
            (('45efb5ff', MINT_RGB, 'f64'), ('ffc55cff', GOLD_RGB, 'f32'))
        ):
            y = 104.0 + 105.0 * row
            cam = Camera(252.0, y, 3000.0, (1.0, 0.0, 0.36), (0.0, 1.0, -0.23))
            pt = next((p for c_ink, p in points if c_ink == code), (0.0, 0.0, 0.0))
            canvas.text(16, y - 10, label, ink_rgb, 17)
            canvas.text(16, y + 11, f'{pt[0] * 1000:+.2f} mm', WHITE_RGB, 11)
            canvas.line((84, y), (450, y), GRID_RGB)
            for x in range(-14, 15):
                # The local f32 spacing at 50,000 metres is 1/256 metre.
                ix = 252.0 + 3000.0 * x / 256.0
                canvas.line((ix, y - 5), (ix, y + 5), EDGE_RGB, 1)
            row_tris = [t for t in tris if t[0] == code]
            draw_layered_3d(canvas, row_tris, cam, floor_y=None, edge_width=1.0)
            cp = cam.project(pt)
            canvas.dot(cp, 2.8, BG_RGB)
            canvas.dot(cp, 2.0, WHITE_RGB)
        status = 'GRID  3.90625 mm    /    SAME TARGET'

    elif name == 'ragdoll-active':
        cam_l = Camera(123.0, 249.0, 76.0, (1.0, 0.0, 0.26), (0.0, 1.0, -0.15), shift=(2.0, 0.0, 0.0))
        cam_r = Camera(357.0, 249.0, 76.0, (1.0, 0.0, 0.26), (0.0, 1.0, -0.15), shift=(-2.0, 0.0, 0.0))
        canvas.floor(249)
        canvas.line((240, 52), (240, 249), GRID_RGB, 1)
        left_tris = [t for t in tris if t[0] == 'ffc55cff']
        right_tris = [t for t in tris if t[0] == '45efb5ff']
        draw_layered_3d(canvas, left_tris, cam_l, floor_y=None, edge_width=0.75)
        draw_layered_3d(canvas, right_tris, cam_r, floor_y=None, edge_width=0.75)
        for _, p in points:
            c = cam_l if p[0] < 0.0 else cam_r
            sp = c.project(p)
            canvas.dot(sp, 2.5, BG_RGB)
            canvas.dot(sp, 1.8, WHITE_RGB)
        for p in contacts:
            c = cam_l if p[0] < 0.0 else cam_r
            canvas.dot(c.project(p), 2.1, CONTACT_RGB)
        canvas.text(120, 56, 'PASSIVE', GOLD_RGB, 12, 'mm')
        canvas.text(360, 56, 'ACTIVE + SUPPORT', MINT_RGB, 12, 'mm')

    elif name == 'vehicle-3d':
        # Front-three-quarter elevated camera: +Z right, +Y up, -X toward viewer (w = (-1, +0.16, +0.34)).
        cam = Camera(235.0, 214.0, 38.0, (0.34, 0.0, 1.0), (0.16, 1.0, 0.0), light=LIGHT_VEHICLE)
        canvas.floor(214)
        floor_tris = [t for t in tris if t[0] == '344c68ff']
        bump_tris = [t for t in tris if t[0] == '39dbffff']
        chassis_tris = [t for t in tris if t[0] == 'f1f5f9ff']
        far_wheel_tris = [t for t in tris if t[0] == '45efb5ff' and (t[1][0] + t[2][0] + t[3][0]) > 0.0]
        near_wheel_tris = [t for t in tris if t[0] == '45efb5ff' and (t[1][0] + t[2][0] + t[3][0]) <= 0.0]
        far_lines = [l for l in lines if (l[1][0] + l[2][0]) > 0.0]
        near_lines = [l for l in lines if (l[1][0] + l[2][0]) <= 0.0]
        far_hubs = [p for _, p in points if p[0] > 0.0]
        near_hubs = [p for _, p in points if p[0] <= 0.0]

        draw_sorted_items(canvas, prepare_mesh_items(floor_tris, cam), 0.85)
        draw_sorted_items(canvas, prepare_mesh_items(bump_tris, cam), 0.9)

        def draw_wheel_pass(w_tris, w_lines, w_hubs):
            # Interleave wheel triangles and hubcap spokes by exact camera depth; draw struts/hubs crisp on top.
            entries = []
            for it in prepare_mesh_items(w_tris, cam):
                entries.append((it[0], 0, it))
            struts = []
            for ink, a, b in w_lines:
                if ink == 'ffc55cff':
                    struts.append((a, b))
                else:
                    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)
                    entries.append((cam.depth(mid), 1, (cam.project(a), cam.project(b), INK_RGB[ink], 1.25)))
            entries.sort(key=lambda e: (e[0], e[1]))
            draw_poly = canvas.draw.polygon
            draw_line = canvas.line
            for _, kind, payload in entries:
                if kind == 0:
                    _, pts, fill, segs, ccol = payload
                    draw_poly(pts, fill=fill)
                    for p0, p1 in segs:
                        draw_line(p0, p1, ccol, 0.85)
                else:
                    p0, p1, col, width = payload
                    draw_line(p0, p1, col, width)
            for a, b in struts:
                draw_line(cam.project(a), cam.project(b), GOLD_RGB, 2.0)
            for p in w_hubs:
                sp = cam.project(p)
                canvas.dot(sp, 2.8, BG_RGB)
                canvas.dot(sp, 2.0, GOLD_RGB)

        draw_wheel_pass(far_wheel_tris, far_lines, far_hubs)
        draw_sorted_items(canvas, prepare_mesh_items(chassis_tris, cam), 1.0)
        draw_wheel_pass(near_wheel_tris, near_lines, near_hubs)
        for p in contacts:
            canvas.dot(cam.project(p), 2.3, CONTACT_RGB)

    elif name in ('joints-bridge', 'breakable-bridge'):
        cam = Camera(240.0, 248.0, 44.0, (1.0, 0.0, 0.25), (0.0, 1.0, -0.16))
        canvas.floor(248)
        draw_layered_3d(canvas, tris, cam, floor_y=0.01, edge_width=0.9)
        for ink, a, b in lines:
            w_line = 2.2 if ink == 'ff796eff' else 1.8
            canvas.line(cam.project(a), cam.project(b), INK_RGB[ink], w_line)
        for ink, p in points:
            sp = cam.project(p)
            canvas.dot(sp, 2.7, BG_RGB)
            canvas.dot(sp, 2.0, INK_RGB[ink])
        for p in contacts:
            canvas.dot(cam.project(p), 2.2, CONTACT_RGB)

    elif name == 'softbody-cloth':
        cam = Camera(240.0, 246.0, 62.0, (1.0, 0.0, 0.32), (0.0, 1.0, -0.16))
        canvas.floor(246)
        all_items = prepare_mesh_items(tris, cam) + prepare_mesh_items(ds_tris, cam)
        draw_sorted_items(canvas, all_items, edge_width=0.85)
        for ink, p in points:
            sp = cam.project(p)
            canvas.dot(sp, 3.0, BG_RGB)
            canvas.dot(sp, 2.3, INK_RGB[ink])

    elif name == 'buoyancy-raft':
        cam = Camera(240.0, 188.0, 49.5, (1.0, 0.0, 0.30), (0.0, 1.0, -0.18))
        below_items, above_items = prepare_split_buoyancy(tris, cam)
        # Pass 1: Submerged portions strictly behind the y = 0 water plane.
        draw_sorted_items(canvas, below_items, edge_width=0.9)
        # Pass 2: True alpha-blended translucent cyan water surface at y = 0 + subtle grid lines.
        water_overlay = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
        w_draw = ImageDraw.Draw(water_overlay)
        w_fill = (CYAN_RGB[0], CYAN_RGB[1], CYAN_RGB[2], round(0.24 * 255))
        for _, a, b, c, _ in ds_tris:
            w_draw.polygon((px(cam.project(a)), px(cam.project(b)), px(cam.project(c))), fill=w_fill)
        canvas.image = Image.alpha_composite(canvas.image.convert('RGBA'), water_overlay).convert('RGB')
        canvas.draw = ImageDraw.Draw(canvas.image)
        for ink, a, b in lines:
            if ink in ('344c68ff', '39dbffff'):
                canvas.line(cam.project(a), cam.project(b), INK_RGB[ink], 1.0 if ink == '344c68ff' else 1.3)
        # Pass 3: Emerged portions strictly in front of the y = 0 water plane.
        draw_sorted_items(canvas, above_items, edge_width=0.9)
        # Pass 4: Crisp mint buoyancy center arrows & dots.
        for ink, a, b in lines:
            if ink == '45efb5ff':
                canvas.line(cam.project(a), cam.project(b), MINT_RGB, 1.8)
        for ink, p in points:
            sp = cam.project(p)
            canvas.dot(sp, 3.2, BG_RGB)
            canvas.dot(sp, 2.4, INK_RGB[ink])

    elif name == 'voxel-vhacd':
        # Elevated isometric-like 3/4 view looking down into the stepped corridor (w = (-0.78, +0.2656, +0.56)).
        cam = Camera(240.0, 190.0, 41.0, (0.56, 0.0, 0.78), (0.24, 1.0, -0.14))
        floor_tris = [t for t in tris if max(t[1][1], t[2][1], t[3][1]) <= 0.01]
        body_tris = [t for t in tris if max(t[1][1], t[2][1], t[3][1]) > 0.01]
        if floor_tris:
            draw_sorted_items(canvas, prepare_mesh_items(floor_tris, cam), 0.85)
        # Depth-interleave contacts with upper walls/arch/ball so foreground wall properly occludes rear contacts.
        entries = [(it[0], 0, it) for it in prepare_mesh_items(body_tris, cam)]
        for p in contacts:
            entries.append((cam.depth(p) + 0.15, 1, cam.project(p)))
        entries.sort(key=lambda e: (e[0], e[1]))
        draw_poly = canvas.draw.polygon
        draw_line = canvas.line
        for _, kind, payload in entries:
            if kind == 0:
                _, pts, fill, segs, ccol = payload
                draw_poly(pts, fill=fill)
                for p0, p1 in segs:
                    draw_line(p0, p1, ccol, 0.85)
            else:
                canvas.dot(payload, 2.3, CONTACT_RGB)

    else:
        stairs = name == 'character-stairs'
        scale, x0, y0 = {
            'pyramid-3d': (35.0, 236.0, 243.0),
            'character-stairs': (46.0, 110.0, 244.0),
            'rollback-replay': (57.0, 240.0, 239.0),
        }[name]
        cam = Camera(x0, y0, scale, (1.0, 0.0, 0.32), (0.0, 1.0, -0.18))
        canvas.floor(round(y0))
        draw_layered_3d(canvas, tris, cam, floor_y=0.01, edge_width=0.9)
        if stairs and points:
            pos = cam.project(points[-1][1])
            canvas.dot((pos[0] + 5.0, pos[1] - 18.0), 3.4, WHITE_RGB)
            canvas.dot((pos[0] + 5.0, pos[1] - 18.0), 1.8, BG_RGB)
        for p in contacts:
            canvas.dot(cam.project(p), 2.1, CONTACT_RGB)

    canvas.hud(name, tick, count, status, frame, length)
    reduced = canvas.image.resize((W, H), Image.Resampling.BOX)
    return reduced.quantize(palette=pal, dither=Image.Dither.NONE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pal = palette()
    for name in sys.argv[1:] or TITLES:
        command = ['cargo', 'run', '--quiet', '--release', '--locked', '--manifest-path',
                   str(HERE / 'Cargo.toml'), '--', name]
        trace = subprocess.check_output(command, text=True).split('frame ')[1:]
        frames = [render(name, raw, i, len(trace), pal) for i, raw in enumerate(trace)]
        path = OUT / (name + '.gif')
        tmp = path.with_suffix('.tmp.gif')
        frames[0].save(tmp, format='GIF', save_all=True, append_images=frames[1:], duration=50,
                       loop=0, optimize=True, disposal=1)
        tmp.replace(path)
        with Image.open(path) as gif:
            assert gif.n_frames == len(frames) and gif.size == (W, H)
            print(name, gif.n_frames, path.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
