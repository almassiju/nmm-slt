"""Generate fig_arch.svg: architecture of the proposed cue-separated, cue-gated
gloss-free sign language translation model (BITS F459, Team 06).

Original figure. All drawings (signer, landmarks, curves) are schematic and
synthetic; no dataset frames are used.
Run:  python make_fig.py && python render_fig.py
"""
import math, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2000, 800
random.seed(6)

# palette
C_M = "#E07B1F"    # manual
C_U = "#6F55C4"    # upper face
C_O = "#C93A78"    # mouth
C_H = "#14907F"    # head pose
INK = "#1F2430"
MUTED = "#5B6170"
GOLD = "#E3A400"
RED = "#D23A2E"
FONT = "Inter, 'DejaVu Sans', Arial, sans-serif"

S = []
def add(x): S.append(x)

FS = {14: 20, 15: 21, 16: 21, 17: 23, 18: 23, 19: 24, 20: 25, 21: 25, 24: 29}
def text(x, y, s, size=17, fill=INK, weight="normal", anchor="start", style="normal"):
    size = FS.get(size, size)
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}" font-style="{style}">{s}</text>')

def rect(x, y, w, h, fill="#fff", stroke=INK, sw=1.6, r=10, dash=None, opacity=1):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"{d} opacity="{opacity}"/>')

def line(x1, y1, x2, y2, stroke=INK, sw=2, arrow=True, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arr)"' if arrow else ""
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>')

def path(d, stroke=INK, sw=2, fill="none", arrow=True, dash=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arr)"' if arrow else ""
    add(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}"{ds}{m}/>')

def circle(x, y, r, fill, stroke="none", sw=1):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

def snow(x, y, s=11, c="#2F7BD8"):
    for a in (0, 60, 120):
        dx, dy = s * math.cos(math.radians(a)), s * math.sin(math.radians(a))
        add(f'<line x1="{x-dx:.1f}" y1="{y-dy:.1f}" x2="{x+dx:.1f}" y2="{y+dy:.1f}" stroke="{c}" stroke-width="2.6" stroke-linecap="round"/>')
    circle(x, y, 2.6, c)

def flame(x, y, s=1.0):
    add(f'<path transform="translate({x},{y}) scale({s})" d="M0,-13 C7,-5 10,0 9,5 C8,11 3,14 0,14 '
        f'C-3,14 -8,11 -9,5 C-10,-1 -5,-3 -4,-9 C-2,-5 -1,-3 1,-2 C2,-6 1,-10 0,-13 Z" '
        f'fill="#F05A28" stroke="#B83A12" stroke-width="1"/>')
    add(f'<path transform="translate({x},{y+4}) scale({s*0.5})" d="M0,-10 C5,-3 7,2 5,6 C3,10 -3,10 -5,6 C-7,2 -3,-2 0,-10 Z" fill="#FFC23A"/>')

def star(x, y, r=11, c=GOLD):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = math.radians(-90 + 36 * i)
        pts.append(f"{x+rr*math.cos(a):.1f},{y+rr*math.sin(a):.1f}")
    add(f'<polygon points="{" ".join(pts)}" fill="{c}" stroke="#9C7000" stroke-width="1"/>')

# ---------------------------------------------------------------- defs
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
    '<marker id="arrR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker></defs>')
add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------------------------------------------------------- legend
lx = 1010
snow(lx, 28); text(lx + 18, 36, "frozen, pretrained", 17)
flame(lx + 262, 28); text(lx + 280, 36, "trained from scratch", 17)
star(lx + 540, 28); text(lx + 558, 36, "proposed", 17)
for i, (c, n) in enumerate([(C_M, "M"), (C_U, "U"), (C_O, "O"), (C_H, "H")]):
    rect(lx + 690 + i * 72, 18, 22, 22, fill=c, stroke=c, r=4)
    text(lx + 718 + i * 72, 36, n, 17, weight="bold", fill=c)

# ---------------------------------------------------------------- panels
panels = [
    (10, 380, "(a) Landmarks", "#F3F5F9"),
    (400, 400, "(b) Cue partition", "#F6F3FB"),
    (810, 330, "(c) Stream encoders", "#F2F7F6"),
    (1150, 420, "(d) Cue-gated fusion", "#FFF8E8"),
    (1580, 410, "(e) Translation", "#F9F2F0"),
]
for x, w, t, f in panels:
    rect(x, 60, w, 725, fill=f, stroke="none", r=18)
    text(x + 18, 98, t, 24, weight="bold")
star(1150 + 330, 88, 13)

# ================================================================ (a)
# stacked frames with a schematic signer
fx, fy, fw, fh = 70, 150, 200, 235
for k in (2, 1):
    rect(fx + 18 * k, fy - 14 * k, fw, fh, fill="#C9CCD3", stroke="#8A8F9A", sw=1.2, r=4)
rect(fx, fy, fw, fh, fill="#B9BDC6", stroke="#6D7280", sw=1.4, r=4)
cx = fx + fw / 2
# torso
add(f'<path d="M{cx-78},{fy+fh} C{cx-76},{fy+150} {cx-55},{fy+128} {cx-22},{fy+124} L{cx+22},{fy+124} '
    f'C{cx+55},{fy+128} {cx+76},{fy+150} {cx+78},{fy+fh} Z" fill="#2B2F38"/>')
# neck + head
add(f'<rect x="{cx-11}" y="{fy+100}" width="22" height="28" fill="#D8A383"/>')
add(f'<ellipse cx="{cx}" cy="{fy+72}" rx="31" ry="38" fill="#E2B192"/>')
add(f'<path d="M{cx-32},{fy+66} C{cx-30},{fy+25} {cx+30},{fy+25} {cx+32},{fy+66} C{cx+20},{fy+48} {cx-20},{fy+48} {cx-32},{fy+66} Z" fill="#3A2A22"/>')
# arms (left raised, right at chest)
add(f'<path d="M{cx-60},{fy+150} C{cx-80},{fy+190} {cx-70},{fy+150} {cx-58},{fy+112}" stroke="#2B2F38" stroke-width="20" fill="none" stroke-linecap="round"/>')
add(f'<path d="M{cx+60},{fy+150} C{cx+70},{fy+200} {cx+30},{fy+185} {cx+10},{fy+170}" stroke="#2B2F38" stroke-width="20" fill="none" stroke-linecap="round"/>')
add(f'<ellipse cx="{cx-56}" cy="{fy+100}" rx="13" ry="17" fill="#E2B192"/>')
add(f'<ellipse cx="{cx+4}" cy="{fy+170}" rx="16" ry="12" fill="#E2B192"/>')
# landmark overlay
def hand_pts(hx, hy, sc, rot):
    pts = [(0, 0)]
    for f in range(5):
        ang = math.radians(rot - 50 + f * 25)
        for j in range(1, 5):
            pts.append((math.cos(ang) * sc * j * 0.32 + (f - 2) * sc * 0.08, -math.sin(ang) * sc * j * 0.32))
    return [(hx + a, hy + b) for a, b in pts]
for (hx, hy, sc, rot) in [(cx - 56, fy + 114, 26, 90), (cx + 4, fy + 178, 24, 160)]:
    P = hand_pts(hx, hy, sc, rot)
    for f in range(5):
        seq = [P[0]] + P[1 + 4 * f: 5 + 4 * f]
        add('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in seq) + f'" stroke="{C_M}" stroke-width="1.6" fill="none"/>')
    for a, b in P:
        circle(a, b, 2.2, C_M)
for (a, b) in [(cx - 45, fy + 135), (cx + 45, fy + 135), (cx - 68, fy + 150), (cx + 66, fy + 178)]:
    circle(a, b, 3.4, C_M)
# face points: brows/eyes (U), mouth (O), nose/outline (H)
for i in range(6):
    circle(cx - 22 + i * 3.6, fy + 60 - (i % 3 == 1) * 2, 1.8, C_U)
    circle(cx + 4 + i * 3.6, fy + 60 - (i % 3 == 1) * 2, 1.8, C_U)
for i in range(5):
    circle(cx - 18 + i * 3, fy + 68, 1.6, C_U); circle(cx + 6 + i * 3, fy + 68, 1.6, C_U)
for i in range(12):
    a = 2 * math.pi * i / 12
    circle(cx + 12 * math.cos(a), fy + 93 + 5 * math.sin(a), 1.6, C_O)
for i in range(9):
    a = math.radians(200 - i * 25)
    circle(cx + 30 * math.cos(a), fy + 78 - 34 * math.sin(a) * (-1), 1.5, C_H)
circle(cx, fy + 80, 2, C_H)
text(fx + fw / 2, fy + fh + 30, "T frames, 210×260, 25 fps", 16, MUTED, anchor="middle")
# MediaPipe box
line(cx, fy + fh + 40, cx, 448)
rect(40, 450, 320, 112, fill="#fff", stroke="#2F7BD8", sw=2, dash="7 5")
snow(338, 470)
text(195, 485, "MediaPipe Holistic", 21, weight="bold", anchor="middle")
text(200, 515, "33 body, 2×21 hand,", 15, MUTED, anchor="middle")
text(200, 541, "478 face points (3-D)", 15, MUTED, anchor="middle")
line(200, 564, 200, 596)
rect(40, 598, 320, 112, fill="#fff", stroke=INK, sw=1.4)
text(200, 632, "Normalise and pad", 19, weight="bold", anchor="middle")
text(200, 660, "shoulder origin, scale", 15, MUTED, anchor="middle")
text(200, 686, "missing → 0 + mask", 15, MUTED, anchor="middle")
text(200, 748, "no trainable parameters", 15, MUTED, anchor="middle", style="italic")
path("M362,650 L392,650", arrow=False)

# ================================================================ (b)
bx = 420
rows_y = {"M": 170, "H": 360, "U": 505, "O": 650}
# manual row
rect(bx, 125, 360, 95, fill="#fff", stroke=C_M, sw=2.2)
text(bx + 16, 156, "Manual  M", 20, weight="bold", fill=C_M)
text(bx + 16, 184, "42 hand, 6 arm points", 15, MUTED)
text(bx + 16, 208, "+ velocities", 15, MUTED)
# hand glyph
P = hand_pts(bx + 320, 198, 34, 90)
for f in range(5):
    seq = [P[0]] + P[1 + 4 * f: 5 + 4 * f]
    add('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in seq) + f'" stroke="{C_M}" stroke-width="1.8" fill="none"/>')
for a, b in P:
    circle(a, b, 2.4, C_M)
# split arrows from normalise box
path(f"M392,650 L392,172 L{bx-2},172")
# face → Procrustes
rect(bx, 240, 360, 72, fill="#fff", stroke=INK, sw=1.6)
text(bx + 16, 270, "Rigid Procrustes fit", 17, weight="bold")
text(bx + 16, 297, "face mesh → mean face", 15, MUTED)
path(f"M392,276 L{bx-2},276")
# H
rect(bx, 335, 360, 92, fill="#fff", stroke=C_H, sw=2.2)
text(bx + 16, 365, "Head pose  H", 20, weight="bold", fill=C_H)
text(bx + 16, 392, "yaw, pitch, roll", 15, MUTED)
text(bx + 16, 416, "+ translation", 15, MUTED)
for k, (col, ph) in enumerate([(C_H, 0), ("#4BB8A9", 1.7), ("#0B5E53", 3.1)]):
    pts = " ".join(f"{bx+250+i*2.0:.1f},{380+k*9+8*math.sin(i/7+ph):.1f}" for i in range(50))
    add(f'<polyline points="{pts}" stroke="{col}" stroke-width="2" fill="none"/>')
# U
rect(bx, 450, 360, 100, fill="#fff", stroke=C_U, sw=2.2)
text(bx + 16, 480, "Upper face  U", 20, weight="bold", fill=C_U)
text(bx + 16, 508, "brows, eyelids,", 15, MUTED)
text(bx + 16, 532, "irises (head frame)", 15, MUTED)
for s in (-1, 1):
    ex = bx + 305 + s * 26
    add(f'<path d="M{ex-17},486 Q{ex},{474} {ex+17},486" stroke="{C_U}" stroke-width="3" fill="none"/>')
    add(f'<ellipse cx="{ex}" cy="503" rx="15" ry="7" fill="none" stroke="{C_U}" stroke-width="2"/>')
    circle(ex, 503, 4, C_U)
# O
rect(bx, 573, 360, 100, fill="#fff", stroke=C_O, sw=2.2)
text(bx + 16, 603, "Mouth  O", 20, weight="bold", fill=C_O)
text(bx + 16, 631, "40 lip points", 15, MUTED)
text(bx + 16, 655, "(head frame)", 15, MUTED)
add(f'<path d="M{bx+270},623 Q{bx+305},600 {bx+340},623 Q{bx+305},652 {bx+270},623 Z" fill="none" stroke="{C_O}" stroke-width="2.4"/>')
for i in range(14):
    a = 2 * math.pi * i / 14
    circle(bx + 305 + 33 * math.cos(a), 624 + 13 * math.sin(a), 2.2, C_O)
# internal arrows procrustes → H, U, O
line(bx + 180, 313, bx + 180, 333)
path(f"M{bx},300 L{bx-10},300 L{bx-10},620", arrow=False)
line(bx-10, 470, bx-1, 470, sw=1.8)
line(bx-10, 620, bx-1, 620, sw=1.8)
text(bx + 18, 715, "expression separated from", 15, MUTED, style="italic")
text(bx + 18, 740, "head motion; no parameters", 15, MUTED, style="italic")

# ================================================================ (c)
cx0 = 832
enc = [("M", C_M, 125, 100, "Transformer ×4"),
       ("H", C_H, 340, 92, "Transformer ×1"),
       ("U", C_U, 458, 92, "Transformer ×1"),
       ("O", C_O, 576, 92, "Transformer ×1")]
names = {"M": "Manual enc.", "H": "Head enc.", "U": "Upper-face enc.", "O": "Mouth enc."}
outs = {"M": "m", "H": "h", "U": "u", "O": "o"}
for key, col, y, h, desc in enc:
    rect(cx0, y, 255, h, fill="#fff", stroke=col, sw=2.4)
    add(f'<rect x="{cx0}" y="{y}" width="10" height="{h}" rx="3" fill="{col}"/>')
    text(cx0 + 22, y + 32, names[key], 18, weight="bold")
    text(cx0 + 22, y + 58, "1-D conv ×2", 14, MUTED)
    text(cx0 + 22, y + 82, desc, 14, MUTED)
    flame(cx0 + 235, y + 20, 0.9)
    yc = y + h / 2
    if key != "M": text(cx0 + 270, yc - 8, f"<tspan font-style='italic'>{outs[key]}</tspan><tspan font-size='15' baseline-shift='sub'>1:T'</tspan>", 18, col, weight="bold")
# arrows from (b)
line(782, 172, cx0 - 4, 172)
line(782, 381, cx0 - 4, 386)
line(782, 500, cx0 - 4, 504)
line(782, 623, cx0 - 4, 622)
text(cx0 + 4, 715, "cue dropout p = 0.2", 15, MUTED, style="italic")
text(cx0 + 4, 740, "(training only)", 15, MUTED, style="italic")

# ================================================================ (d)
dx = 1170
# manual query lane
line(1090, 165, dx + 380, 165, stroke=C_M, sw=3, arrow=False)
line(dx + 22, 165, dx + 22, 566, stroke=C_M, sw=1.8, arrow=False)
text(1210, 155, "m<tspan font-size='14' baseline-shift='sub'>t</tspan>  (query)", 16, C_M, weight="bold", style="italic")
cues = [("H", C_H, 300, "h"), ("U", C_U, 440, "u"), ("O", C_O, 580, "o")]
for key, col, y, s in cues:
    # cross-attention block
    rect(dx + 40, y - 38, 175, 76, fill="#fff", stroke=col, sw=2.2)
    text(dx + 120, y - 6, "Cross-attn", 16, weight="bold", anchor="middle")
    text(dx + 120, y + 22, f"K = V = {s}", 14, MUTED, anchor="middle")
    flame(dx + 200, y - 22, 0.75)
    line(1125, {"H": 386, "U": 504, "O": 622}[key], dx + 38, y + 20, stroke=col, sw=2)
    line(dx + 22, y - 14, dx + 38, y - 14, stroke=C_M, sw=1.8)
    # gate
    circle(dx + 280, y, 22, "#fff", stroke=GOLD, sw=2.6)
    text(dx + 280, y + 6, "σ", 20, anchor="middle", weight="bold")
    text(dx + 280, y - 34, f"g<tspan font-size='15' baseline-shift='sub'>{key},t</tspan>", 16, INK, anchor="middle", style="italic")
    line(dx + 217, y, dx + 256, y, stroke=col)
    circle(dx + 345, y, 15, "#fff", stroke=INK, sw=2)
    text(dx + 345, y + 6, "×", 20, anchor="middle", weight="bold")
    line(dx + 302, y, dx + 328, y)
    path(f"M{dx+215},{y+28} C{dx+300},{y+45} {dx+330},{y+40} {dx+343},{y+17}", stroke=col, sw=1.6)
    path(f"M{dx+360},{y} C{dx+378},{y} {dx+380},{y-40} {dx+380},{226}", stroke=INK, sw=1.6, arrow=(key=="H"))
# sum node
circle(dx + 380, 205, 18, "#fff", stroke=INK, sw=2.2)
text(dx + 380, 212, "+", 24, anchor="middle", weight="bold")
line(dx + 380, 168, dx + 380, 185)
rect(dx + 20, 650, 385, 120, fill="#fff", stroke=GOLD, sw=2.2, dash="8 5")
text(dx + 212, 688, "<tspan font-style='italic'>f</tspan><tspan font-size='15' baseline-shift='sub'>t</tspan> = <tspan font-style='italic'>m</tspan><tspan font-size='15' baseline-shift='sub'>t</tspan> + Σ<tspan font-size='15' baseline-shift='sub'>c</tspan> <tspan font-style='italic'>g</tspan><tspan font-size='15' baseline-shift='sub'>c,t</tspan> · <tspan font-style='italic'>a</tspan><tspan font-size='15' baseline-shift='sub'>c,t</tspan>", 20, anchor="middle", weight="bold")
text(dx + 212, 728, "a: cross-attention output", 15, MUTED, anchor="middle")
text(dx + 212, 752, "gates logged for analysis", 15, MUTED, anchor="middle", style="italic")

# ================================================================ (e)
ex = 1600
line(dx + 398, 205, ex + 18, 205)
rect(ex + 20, 150, 360, 110, fill="#fff", stroke=INK, sw=2)
text(ex + 40, 185, "Temporal encoder", 19, weight="bold")
text(ex + 40, 215, "Transformer ×2", 15, MUTED)
text(ex + 40, 240, "over fused sequence", 15, MUTED)
flame(ex + 358, 172, 0.9)
line(ex + 200, 262, ex + 200, 310)
rect(ex + 20, 312, 360, 128, fill="#fff", stroke=INK, sw=2)
text(ex + 40, 347, "Text decoder", 19, weight="bold")
text(ex + 40, 376, "Transformer ×3", 15, MUTED)
text(ex + 40, 400, "word-level vocabulary", 15, MUTED)
text(ex + 40, 424, "beam search, width 4", 15, MUTED)
flame(ex + 358, 334, 0.9)
line(ex + 200, 442, ex + 200, 478)
rect(ex + 20, 480, 360, 80, fill="#fff", stroke=MUTED, sw=1.4, dash="4 4")
text(ex + 200, 512, "„morgen im norden regen“", 18, anchor="middle", style="italic")
text(ex + 200, 542, "output ŷ (illustrative)", 14, MUTED, anchor="middle")
line(ex + 200, 562, ex + 200, 606)
rect(ex + 20, 602, 360, 116, fill="#fff", stroke=RED, sw=2.4)
text(ex + 200, 640, "ℒ = − Σ<tspan font-size='15' baseline-shift='sub'>u</tspan> log <tspan font-style='italic'>p</tspan>(<tspan font-style='italic'>y</tspan><tspan font-size='15' baseline-shift='sub'>u</tspan> | <tspan font-style='italic'>y</tspan><tspan font-size='15' baseline-shift='sub'>&lt;u</tspan>, <tspan font-style='italic'>X</tspan>)", 20, anchor="middle", weight="bold")
text(ex + 200, 678, "label smoothing ε = 0.1", 15, MUTED, anchor="middle")
text(ex + 200, 703, "y: reference German text", 15, MUTED, anchor="middle")
add(f'<path d="M{ex+18},660 C{ex-10},660 {ex-10},500 {ex-10},470" stroke="{RED}" stroke-width="2" fill="none" stroke-dasharray="6 4" marker-end="url(#arrR)"/>')
text(ex + 20, 755, "gradients reach trained blocks only", 13, RED, anchor="start")

add("</svg>")
open(os.path.join(HERE, "fig_arch.svg"), "w").write("\n".join(S))
print("wrote fig_arch.svg")
