"""Rasterize the recorder's debug stream with a shared, non-dithered GIF palette."""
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
BODY, CONTACT = '57c4ffff', 'ff4660ff'


def palette():
    colors = bytearray()
    # Reserve several coverage levels per ink for supersampled edges.
    for ink in [GRID, EDGE, WHITE, GREY, CYAN, MINT, GOLD, RED]:
        for i in range(7):
            for j in (1, 3, 5):
                a, b = int(BG[j:j+2], 16), int(ink[j:j+2], 16)
                colors.append(round(a + (b-a)*i/6))
    result = Image.new('P', (1, 1))
    result.putpalette(colors)
    return result


@lru_cache(None)
def font(size):
    for family in ('arialbd.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf'):
        try:
            return ImageFont.truetype(family, size * SS)
        except OSError:
            pass
    return ImageFont.load_default(size=size * SS)


def px(p):
    return tuple(round(v*SS) for v in p)


class Canvas:
    def __init__(self):
        self.image = Image.new('RGB', (W*SS, H*SS), BG)
        self.draw = ImageDraw.Draw(self.image)

    def line(self, a, b, color, width=1.4):
        self.draw.line((px(a), px(b)), color, round(width*SS))

    def dot(self, p, r, color):
        x, y = p
        self.draw.ellipse((px((x-r, y-r)), px((x+r, y+r))), color)

    def text(self, x, y, value, color=GREY, size=12, anchor='lm'):
        self.draw.text(px((x, y)), value, font=font(size), fill=color, anchor=anchor)

    def floor(self, y):
        for x in range(-240, 721, 40):
            self.line((x, y-16), (x-112, y+40), GRID, 0.8)
        for offset in range(-16, 50, 8):
            self.line((0, y+offset), (W, y+offset), GRID, 0.8)
        self.line((0, y), (W, y), EDGE, 1)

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
        self.draw.polygon(upper, fill=WHITE)
        lower = [pt(35.5, 29.0)]
        for i in range(1, 29):
            a = -math.pi / 2.0 + math.pi * i / 28.0
            lower.append(pt(35.5 + 14.0 * math.cos(a), 43.0 + 14.0 * math.sin(a)))
        lower.extend([pt(15.5, 57.0), pt(15.5, 41.5)])
        self.draw.polygon(lower, fill=CYAN)

    def hud(self, name, tick, count, status, frame, length):
        for top, bottom in [(0, 40), (268, 300)]:
            self.draw.rectangle((px((0, top)), px((W, bottom))), BG)
        for y in [40, 268]:
            self.line((0, y), (W, y), GRID, 1)
        self.mark_4c()
        self.text(40, 20, TITLES[name], WHITE, 17)
        self.text(345, 21, f'TICK  {int(tick):03}', GREY, 12, 'rm')
        self.text(464, 21, f'BODIES  {int(count):02}', GREY, 12, 'rm')
        color = RED if ('DIVERGED' in status or 'FRACTURED' in status) else MINT
        self.dot((19, 284), 3, color)
        self.text(30, 284, status, color)
        self.line((361, 284), (464, 284), EDGE, 2)
        self.line((361, 284), (361+103*(frame+1)/length, 284), color, 2)


def render(name, raw, frame, length, pal):
    header, *records = raw.splitlines()
    tick, count, status = header.split(maxsplit=2)
    canvas = Canvas()
    lines, points, contacts = [], [], []
    colored_lines = []
    for record in records:
        kind, ink, *coords = record.split()
        p = tuple(map(float, coords))
        if ink == CONTACT:
            if kind == 'point':
                contacts.append(p)
        elif kind == 'line':
            lines.append((p[:3], p[3:]))
            colored_lines.append((ink, p[:3], p[3:]))
        elif ink == BODY:
            points.append(p)

    if name == 'tumbler-2d':
        for i in range(0, W, 24):
            for j in range(58, 266, 24):
                canvas.dot((i, j), 0.8, GRID)
        def project(p):
            return 240+31*p[0], 154-31*p[1]
        # Each four-edge box is followed by a circle and a capsule.
        for i, (a, b) in enumerate(lines):
            k = (i-16) % 54
            ink = CYAN if i < 16 else GOLD if k < 4 else MINT if k < 28 else RED
            canvas.line(project(a), project(b), ink, 1.6)
        for y, ink, label in [(122, GOLD, 'BOX'), (154, MINT, 'CIRCLE'), (186, RED, 'CAPSULE')]:
            canvas.dot((22, y), 3, ink)
            canvas.text(33, y, label, GREY, 11)
        canvas.text(453, 154, '2D', EDGE, 26, 'rm')
    elif name == 'large-world-f64':
        for row, (p, ink, label) in enumerate(zip(points, (MINT, GOLD), ('f64', 'f32'))):
            y = 104+105*row
            def project(p):
                return 252+3000*(p[0]+0.36*p[2]), y-3000*(p[1]-0.23*p[2])
            canvas.text(16, y-10, label, ink, 17)
            canvas.text(16, y+11, f'{p[0]*1000:+.2f} mm', WHITE, 11)
            canvas.line((84, y), (450, y), GRID)
            for x in range(-14, 15):
                # The local f32 spacing at 50,000 metres is 1/256 metre.
                ix = 252+3000*x/256
                canvas.line((ix, y-5), (ix, y+5), EDGE, 1)
            for a, b in lines[row*12:row*12+12]:
                canvas.line(project(a), project(b), ink, 1.7)
            canvas.dot(project(p), 3, WHITE)
        status = 'GRID  3.90625 mm    /    SAME TARGET'
    elif name == 'ragdoll-active':
        def project(p):
            return (123 if p[0]<0 else 357)+76*(p[0]+(2 if p[0]<0 else -2)+0.26*p[2]), 249-76*(p[1]-0.15*p[2])
        canvas.floor(249)
        canvas.line((240, 52), (240, 249), GRID, 1)
        for i, (a, b) in enumerate(lines):
            ink = GOLD if i<39 else MINT
            # Three segments per joint join the two centres through their anchors.
            canvas.line(project(a), project(b), ink, 4.2)
            if i%3 == 0:
                canvas.dot(project(b), 3.4, WHITE)
            if i%39 == 8:
                canvas.dot(project(b), 8, ink)
                canvas.dot(project(b), 5.5, BG)
        canvas.text(120, 56, 'PASSIVE', GOLD, 12, 'mm')
        canvas.text(360, 56, 'ACTIVE + SUPPORT', MINT, 12, 'mm')
    elif name == 'vehicle-3d':
        def project(p):
            # Side-three-quarter view: +Z runs right, +Y runs up, +X gives wheel-pair depth.
            return 235 + 38 * (p[2] - 0.34 * p[0]), 214 - 38 * (p[1] - 0.16 * p[0])
        canvas.floor(214)
        for i, (ink, a, b) in enumerate(colored_lines):
            if ink == '45efb5ff':
                canvas.line(project(a), project(b), MINT, 1.8)
            elif ink == 'ffc55cff':
                canvas.line(project(a), project(b), GOLD, 2.2)
            else:
                shape = i // 12
                c = EDGE if shape == 0 else WHITE if shape == 4 else CYAN
                w = 1.8 if shape == 4 else 1.2
                canvas.line(project(a), project(b), c, w)
    elif name == 'joints-bridge':
        def project(p):
            return 240 + 44 * (p[0] + 0.25 * p[2]), 248 - 44 * (p[1] - 0.16 * p[2])
        canvas.floor(248)
        for i, (ink, a, b) in enumerate(colored_lines):
            if ink != BODY:
                canvas.line(project(a), project(b), GOLD, 2.0)
                canvas.dot(project(b), 2.5, WHITE)
            else:
                shape = i // 12
                c = EDGE if shape == 0 else GREY if shape in (1, 2) else GOLD if shape >= 10 else CYAN
                canvas.line(project(a), project(b), c, 1.5)
    elif name in ('softbody-cloth', 'buoyancy-raft', 'breakable-bridge', 'voxel-vhacd'):
        ink_map = {
            '344c68ff': (EDGE, 1.0),
            'a3b9d3ff': (GREY, 1.3),
            'f1f5f9ff': (WHITE, 1.6),
            '39dbffff': (CYAN, 1.5),
            '45efb5ff': (MINT, 1.5),
            'ffc55cff': (GOLD, 1.7),
            'ff796eff': (RED, 2.1),
        }
        if name == 'softbody-cloth':
            def project(p):
                return 240 + 62 * (p[0] + 0.32 * p[2]), 246 - 62 * (p[1] - 0.16 * p[2])
            canvas.floor(246)
        elif name == 'buoyancy-raft':
            def project(p):
                return 240 + 54 * (p[0] + 0.30 * p[2]), 188 - 54 * (p[1] - 0.18 * p[2])
        elif name == 'breakable-bridge':
            def project(p):
                return 240 + 44 * (p[0] + 0.25 * p[2]), 248 - 44 * (p[1] - 0.16 * p[2])
            canvas.floor(248)
        else:
            def project(p):
                return 240 + 46 * (0.78 * p[2] + 0.56 * p[0]), 216 - 46 * (p[1] - 0.24 * p[0] + 0.14 * p[2])
        for ink, a, b in colored_lines:
            if ink in ink_map:
                c, w = ink_map[ink]
                canvas.line(project(a), project(b), c, w)
            elif name == 'breakable-bridge':
                canvas.line(project(a), project(b), MINT, 1.9)
                canvas.dot(project(b), 2.3, WHITE)
        for record in records:
            kind, ink, *coords = record.split()
            if kind == 'point' and ink in ink_map:
                c, _ = ink_map[ink]
                canvas.dot(project(tuple(map(float, coords))), 2.8, c)
    else:
        stairs = name == 'character-stairs'
        scale, x, y = {'pyramid-3d': (35, 236, 243), 'character-stairs': (46, 110, 244),
                       'rollback-replay': (57, 240, 239)}[name]
        def project(p):
            return x+scale*(p[0]+0.32*p[2]), y-scale*(p[1]-0.18*p[2])
        canvas.floor(y)
        # Each box contributes twelve edges, followed by the actor's curved outline.
        for i, (a, b) in enumerate(lines):
            shape = i//12
            if shape == 0:
                ink = EDGE
            elif shape >= len(points)-1:
                ink = GOLD
            elif stairs:
                ink = MINT if shape == 5 else CYAN
            else:
                ink = MINT if shape%3 == 0 else CYAN
            canvas.line(project(a), project(b), ink, 1.4)
        if stairs:
            pos = project(points[-1])
            canvas.dot((pos[0]+5, pos[1]-18), 3.4, WHITE)
            canvas.dot((pos[0]+5, pos[1]-18), 1.8, BG)
    for p in contacts:
        canvas.dot(project(p), 2.1, RED)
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
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50,
                       loop=0, optimize=True, disposal=1)
        with Image.open(path) as gif:
            assert gif.n_frames == len(frames) and gif.size == (W, H)
            print(name, gif.n_frames, path.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
