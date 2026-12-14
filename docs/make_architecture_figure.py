"""Architecture figure (v0.1 wording: simulated clients = acquisition domains). Renders SVG -> PNG with Playwright."""
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent

W, H = 1800, 1080
FONT = "Carlito, 'DejaVu Sans', sans-serif"
INK, MUTED = "#1f2933", "#52606d"
BLUE, AMBER = "#2563eb", "#d97706"

parts = []
add = parts.append


def box(x, y, w, h, fill, stroke, r=14, dash=None, sw=2):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=20, weight=400, color=INK, anchor="middle", italic=False):
    st = ' font-style="italic"' if italic else ""
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}"{st}>{s}</text>')


def arrow(x1, y1, x2, y2, color, sw=3, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    mid = {"#2563eb": "aB", "#d97706": "aA", "#7c3aed": "aP"}.get(color, "aG")
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{mid})"/>')


def badge(x, y, n, color):
    add(f'<circle cx="{x}" cy="{y}" r="17" fill="{color}"/>')
    text(x, y + 7, str(n), 20, 700, "#ffffff")


# markers
add('<defs>' + "".join(
    f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    for i, c in [("aB", BLUE), ("aA", AMBER), ("aP", "#7c3aed"), ("aG", "#64748b")]) + '</defs>')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# title
text(60, 62, "How the AI Works: Federated Learning Across Acquisition Domains", 36, 700, INK, "start")
text(60, 96, "Each simulated client holds the scans from one scanner × tracer combination. Only model weights move; images never leave a client.",
     21, 400, MUTED, "start")

# ---- 1. Data source (left)
box(40, 440, 270, 210, "#f8fafc", "#64748b")
badge(70, 440, 1, "#64748b")
text(175, 482, "Public dataset", 22, 700)
text(175, 514, "PSMA PET/CT", 19, 400, MUTED)
text(175, 542, "597 studies · 378 patients", 19, 400, MUTED)
text(175, 570, "2 tracers · 3 scanners", 19, 400, MUTED)
text(175, 598, "LMU Munich · CC BY 4.0", 19, 400, MUTED)
text(175, 626, "No new patient data", 17, 400, MUTED, italic=True)
arrow(312, 545, 388, 545, "#64748b")
text(350, 520, "split by", 16, 400, MUTED)
text(350, 580, "scanner ×", 16, 400, MUTED)
text(350, 600, "tracer", 16, 400, MUTED)

# ---- 2. Virtual hospitals
hosp = [("A", "Scanner 1 · ¹⁸F-PSMA-1007"), ("B", "Scanner 2 · ¹⁸F-PSMA-1007"),
        ("C", "Scanner 2 · ⁶⁸Ga-PSMA-11"), ("D", "Scanner 3 · ⁶⁸Ga-PSMA-11")]
hx0, hw, gap, hy, hh = 400, 240, 25, 440, 210
centers = []
for i, (name, sub) in enumerate(hosp):
    x = hx0 + i * (hw + gap)
    cx = x + hw / 2
    centers.append(cx)
    box(x, hy, hw, hh, "#ecfdf5", "#059669")
    text(cx, hy + 42, f"Simulated Client {name}", 22, 700)
    text(cx, hy + 72, sub, 17, 400, MUTED)
    box(x + 18, hy + 92, hw - 36, 44, "#ffffff", "#059669", r=8, sw=1.5)
    text(cx, hy + 120, "Local images (stay here)", 17, 600, "#047857")
    box(x + 18, hy + 148, hw - 36, 44, "#ffffff", "#059669", r=8, sw=1.5)
    text(cx, hy + 176, "Local U-Net training", 17, 600, "#047857")
badge(hx0 + 30, hy, 2, "#059669")
text(hx0 + hw / 2 + 16, hy + hh + 34,
     "Clients = acquisition domains inside one institution (LMU Munich), not separate hospitals. Final grouping comes from the audit.",
     16, 400, MUTED, "start", italic=True)

# ---- 3. Server (top center)
sx, sy, sw_, sh = 640, 140, 540, 140
scx = sx + sw_ / 2
box(sx, sy, sw_, sh, "#eef2ff", "#4f46e5")
badge(sx + 30, sy, 3, "#4f46e5")
text(scx, sy + 42, "Central Server (coordinator)", 24, 700)
text(scx, sy + 76, "Receives weights only, never images", 19, 400, MUTED)
text(scx, sy + 104, "Weighted average of weights (FedAvg)", 19, 400, MUTED)
text(scx, sy + 130, "→ one improved global model", 19, 600, "#4338ca")

# update arrows between hospitals and server
for cx in centers:
    top = hy - 4
    # anchor points on server bottom spread across its width
    sxp = scx + (cx - scx) * 0.42
    arrow(cx - 14, top, sxp - 14, sy + sh + 6, BLUE)          # up: weights
    arrow(sxp + 14, sy + sh + 6, cx + 14, top, AMBER)          # down: global model

# legend for arrows
lx, ly = 60, 300
add(f'<line x1="{lx}" y1="{ly}" x2="{lx+46}" y2="{ly}" stroke="{BLUE}" stroke-width="3" marker-end="url(#aB)"/>')
text(lx + 58, ly + 6, "Local model weights (up)", 18, 600, BLUE, "start")
add(f'<line x1="{lx}" y1="{ly+36}" x2="{lx+46}" y2="{ly+36}" stroke="{AMBER}" stroke-width="3" marker-end="url(#aA)"/>')
text(lx + 58, ly + 42, "Updated global model (down)", 18, 600, AMBER, "start")

# round loop label
box(420, 175, 190, 70, "#fffbeb", AMBER, r=35, sw=1.5)
text(515, 206, "Repeat", 18, 700, "#b45309")
text(515, 230, "20–40 rounds", 18, 700, "#b45309")

# ---- 4. Evaluation (right)
ex, ey, ew, eh = 1470, 140, 300, 510
box(ex, ey, ew, eh, "#f5f3ff", "#7c3aed")
badge(ex + 30, ey, 4, "#7c3aed")
text(ex + ew / 2, ey + 42, "Evaluation", 24, 700)
items = [
    ("Compare 3 setups", ["Isolated (each alone)", "Centralized (pooled)", "FedAvg"]),
    ("Test on", ["Held-out patients per client", "An unseen domain", "(leave-one-domain-out)"]),
    ("Measure", ["Dice, false-positive and", "false-negative lesion area", "ΔG on the unseen domain"]),
    ("Expert review", ["Dr. Il Minn + 3–5", "cancer imaging researchers"]),
]
yy = ey + 84
for head, lines in items:
    text(ex + 24, yy, head, 19, 700, "#6d28d9", "start")
    yy += 26
    for ln in lines:
        text(ex + 36, yy, ln, 17, 400, MUTED, "start")
        yy += 23
    yy += 14
arrow(sx + sw_ + 4, sy + 70, ex - 6, sy + 70, "#7c3aed")
text((sx + sw_ + ex) / 2, sy + 56, "final global model", 18, 600, "#6d28d9", "middle")

# ---- 5. Inside one hospital (bottom strip)
by = 760
box(40, by - 30, 1730, 300, "#fafafa", "#cbd5e1", r=16, dash="8 6", sw=1.5)
add(f'<line x1="{centers[0]}" y1="{hy+hh}" x2="{centers[0]}" y2="{by-30}" stroke="#94a3b8" stroke-width="2" stroke-dasharray="6 5"/>')
text(70, by + 14, "Zoom in: what the model does inside each client", 24, 700, INK, "start")
steps = [
    ("PET/CT scan", ["Whole-body image", "tracer lights up", "PSMA-rich tissue"]),
    ("Preprocess", ["SUV conversion,", "4 mm resampling,", "coronal MIP (2D)"]),
    ("2D U-Net", ["Neural network scans", "the MIP pixel by", "pixel"]),
    ("Lesion mask", ["Predicted tumor", "areas outlined", "on the image"]),
    ("Learn", ["Compare with expert", "labels, adjust weights", "→ send weights up"]),
]
sw2, sgap = 290, 45
sx0 = 80
for i, (h, lines) in enumerate(steps):
    x = sx0 + i * (sw2 + sgap)
    fill, stroke = ("#eef2ff", "#4f46e5") if h == "2D U-Net" else ("#ffffff", "#059669")
    if h == "Learn":
        fill, stroke = "#eff6ff", BLUE
    box(x, by + 40, sw2, 160, fill, stroke, r=12)
    text(x + sw2 / 2, by + 80, h, 22, 700)
    for j, ln in enumerate(lines):
        text(x + sw2 / 2, by + 114 + j * 26, ln, 18, 400, MUTED)
    if i < len(steps) - 1:
        arrow(x + sw2 + 4, by + 120, x + sw2 + sgap - 6, by + 120, "#64748b")
text(W / 2, by + 250, "Only the learned weights leave the client. The scans and the patient records do not.",
     19, 600, "#047857")

svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{"".join(parts)}</svg>'
open(HERE / "architecture_v0.1.svg", "w").write(svg)
html = f"<html><body style='margin:0'>{svg}</body></html>"
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=2)
    pg.set_content(html)
    pg.wait_for_timeout(300)
    pg.screenshot(path=str(HERE / "architecture_v0.1.png"), full_page=False)
    b.close()
print("done")
