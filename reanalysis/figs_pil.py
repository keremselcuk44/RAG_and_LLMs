"""Figures drawn with PIL at 600 dpi (single IEEE column, 3.26 in)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); SP = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 600; PX = DPI / 72.0
WIDTH = int(3.26 * DPI)
# Times New Roman on Windows; Liberation Serif or DejaVu Serif elsewhere (metric-compatible fallback).
FONT_CANDIDATES = {
    "": ["C:/Windows/Fonts/times.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/Library/Fonts/Times New Roman.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
    "b": ["C:/Windows/Fonts/timesbd.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
          "/Library/Fonts/Times New Roman Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
    "i": ["C:/Windows/Fonts/timesi.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
          "/Library/Fonts/Times New Roman Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf"],
}
def F(pt, style=""):
    for path in FONT_CANDIDATES[style]:
        if os.path.exists(path):
            return ImageFont.truetype(path, int(round(pt * PX)))
    raise FileNotFoundError("No serif font found; add a path to FONT_CANDIDATES")
INK, INK2, GRID, SURF = (11, 11, 11), (82, 81, 78), (228, 227, 223), (255, 255, 255)
def hexc(h): h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
BLUE, ORANGE, AQUA, GRAY = hexc("#2a78d6"), hexc("#eb6834"), hexc("#1baf7a"), hexc("#d9d8d3")
OUT = os.path.join(HERE, "fig"); os.makedirs(OUT, exist_ok=True)
def tw(d, s, f): b = d.textbbox((0, 0), s, font=f); return b[2] - b[0], b[3] - b[1]
def lw(pt): return max(1, int(round(pt * PX)))

def text(d, xy, s, f, fill=INK, anchor="la"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)

def hatch(img, box, step, color, width):
    x0, y0, x1, y1 = box
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(layer)
    h = y1 - y0
    for x in range(int(x0 - h), int(x1), step):
        ld.line([(x, y1), (x + h, y0)], fill=color, width=width)
    mask = Image.new("L", img.size, 0); ImageDraw.Draw(mask).rectangle(box, fill=255)
    img.paste(layer, (0, 0), Image.composite(layer.split()[3], Image.new("L", img.size, 0), mask))

# ====================================================================== refusals
def fig_refusals():
    rows = [("Kubernetes", [("DeepSeek-Coder", 12, 3, 3, 3, 3), ("Llama 3", 18, 0, 1, 2, 3), ("Qwen2.5-Coder", 19, 0, 0, 3, 2)], 24),
            ("urllib3", [("DeepSeek-Coder", 12, 0, 0, 0, 0), ("Llama 3", 12, 0, 0, 0, 0), ("Qwen2.5-Coder", 12, 0, 0, 0, 0)], 12),
            ("PayApp", [("DeepSeek-Coder", 15, 1, 3, 0, 1), ("Llama 3", 16, 0, 2, 1, 1), ("Qwen2.5-Coder", 16, 0, 2, 1, 1)], 20)]
    cats = [("Answered", GRAY, False), ("Refusal: answer span complete", ORANGE, False),
            ("Refusal: answer span partial", AQUA, False), ("Refusal: answer span absent", BLUE, False),
            ("Refusal: no gold file in context", SURF, True)]
    H = int(2.95 * DPI)
    img = Image.new("RGB", (WIDTH, H), SURF); d = ImageDraw.Draw(img)
    f7, f7b, f65, f6 = F(7), F(7, "b"), F(6.5), F(6.3)
    x0, x1 = int(0.30 * WIDTH), WIDTH - 30
    xs = lambda v: x0 + (x1 - x0) * v / 26
    bar_h = int(0.105 * DPI); pitch = int(0.145 * DPI)
    y = 40
    centers = []
    for sysname, models, n in rows:
        text(d, (20, y), f"{sysname} (n = {n} per model)", f7b, anchor="la"); y += int(0.13 * DPI)
        for m in models:
            centers.append((y + bar_h // 2, m)); y += pitch
        y += int(0.04 * DPI)
    plot_top, plot_bot = 20, y
    for v in range(0, 25, 4):                                   # grid
        d.line([(xs(v), plot_top), (xs(v), plot_bot)], fill=GRID, width=lw(0.5))
    for cy, m in centers:
        text(d, (x0 - 12, cy), m[0], f7, anchor="rm")
        left = 0
        for j, (name, col, hat) in enumerate(cats):
            v = m[1 + j]
            if not v: continue
            a, b = xs(left) + (2 if left else 0), xs(left + v)
            box = (int(a), cy - bar_h // 2, int(b), cy + bar_h // 2)
            d.rectangle(box, fill=col)
            if hat:
                hatch(img, box, int(0.035 * DPI), INK2 + (255,), lw(0.6)); d = ImageDraw.Draw(img)
                d.rectangle(box, outline=INK2, width=lw(0.5))
            if hat:
                text(d, (b + 16, cy), str(v), f65, fill=INK, anchor="lm")
            elif j > 0 or v >= 3:
                tc = (255, 255, 255) if col in (BLUE, ORANGE) else INK
                text(d, ((a + b) / 2, cy), str(v), f65, fill=tc, anchor="mm")
            left += v
    d.line([(x0, plot_bot), (x1, plot_bot)], fill=INK2, width=lw(0.6))
    for v in range(0, 25, 4):
        d.line([(xs(v), plot_bot), (xs(v), plot_bot + 18)], fill=INK2, width=lw(0.6))
        text(d, (xs(v), plot_bot + 26), str(v), f7, anchor="ma")
    ly = plot_bot + 26 + int(0.13 * DPI)
    text(d, ((x0 + x1) / 2, ly), "Number of RAG answers", f7, anchor="ma")
    ly += int(0.17 * DPI)
    col_x = [40, int(WIDTH * 0.52)]
    sw = int(0.11 * DPI)
    for i, (name, col, hat) in enumerate(cats):
        cx, cy = col_x[i % 2], ly + (i // 2) * int(0.12 * DPI)
        box = (cx, cy, cx + sw, cy + int(0.075 * DPI))
        d.rectangle(box, fill=col)
        if hat:
            hatch(img, box, int(0.03 * DPI), INK2 + (255,), lw(0.5)); d = ImageDraw.Draw(img)
            d.rectangle(box, outline=INK2, width=lw(0.5))
        text(d, (cx + sw + 22, cy + int(0.0375 * DPI)), name, f6, anchor="lm")
    bottom = ly + 3 * int(0.12 * DPI)
    img = img.crop((0, 0, WIDTH, bottom))
    img.save(os.path.join(OUT, "fig_refusals.png"), dpi=(DPI, DPI))

# ====================================================================== subsets
def fig_subsets():
    from load import judge_long, MODELS
    J = judge_long("Kubernetes")
    qs = sorted(J.qid.unique(), key=lambda x: int(x[1:]))
    rng = np.random.default_rng(20261201)
    res = {}
    for c in ("RAG", "Vanilla"):
        arr = np.full((24, 3, 3), np.nan)
        for (q, j, g), v in J[J.cond == c].groupby(["qid", "judge", "gen"]).score.mean().items():
            arr[qs.index(q), MODELS.index(j), MODELS.index(g)] = v
        full = np.diag(arr.mean(0)) - arr.mean(0).mean(0)
        f8 = arr[:8].mean(0); first8 = np.diag(f8) - f8.mean(0)
        sims = []
        for _ in range(5000):
            m = arr[rng.choice(24, 8, replace=False)].mean(0); sims.append(np.diag(m) - m.mean(0))
        sims = np.array(sims)
        for k, g in enumerate(MODELS):
            s = sims[:, k]
            res[(c, g)] = dict(full=full[k], first8=first8[k], p5=np.percentile(s, 5), p95=np.percentile(s, 95),
                               opp0=float(np.mean(np.sign(s) != np.sign(full[k]))))
    for k, v in res.items():
        print("subsets", k, {a: round(float(b), 3) for a, b in v.items()}, "w90", round(float(v["p95"] - v["p5"]), 3))
    COL = {"DeepSeek-Coder": BLUE, "Llama 3": ORANGE, "Qwen2.5-Coder": AQUA}
    SHAPE = {"DeepSeek-Coder": "o", "Llama 3": "s", "Qwen2.5-Coder": "^"}
    H = int(2.6 * DPI)
    img = Image.new("RGB", (WIDTH, H), SURF); d = ImageDraw.Draw(img)
    f7, f65, f6 = F(7), F(6.5), F(6.3)
    x0, x1 = int(0.40 * WIDTH), WIDTH - 40
    lo, hi = -0.7, 0.75
    xs = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
    pitch = int(0.19 * DPI); y = 50; centers = []
    for c in ("RAG", "Vanilla"):
        for g in MODELS:
            centers.append((y, c, g)); y += pitch
        y += int(0.08 * DPI)
    plot_bot = y - int(0.05 * DPI)
    for v in (-0.5, -0.25, 0, 0.25, 0.5):
        d.line([(xs(v), 20), (xs(v), plot_bot)], fill=INK2 if v == 0 else GRID, width=lw(0.6 if v == 0 else 0.5))
    R = int(0.034 * DPI)
    def marker(cx, cy, shape, fill, outline, wpt):
        if shape == "o":
            d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=fill, outline=outline, width=lw(wpt))
        elif shape == "s":
            r = int(R * 0.9); d.rectangle((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=lw(wpt))
        else:
            r = int(R * 1.15); d.polygon([(cx, cy - r), (cx - r, cy + int(r * 0.75)), (cx + r, cy + int(r * 0.75))], fill=fill, outline=outline, width=lw(wpt))
    for cy, c, g in centers:
        v = res[(c, g)]; col = COL[g]
        light = tuple(int(255 - 0.38 * (255 - ch)) for ch in col)
        bh = int(0.055 * DPI)
        d.rounded_rectangle((xs(v["p5"]), cy - bh // 2, xs(v["p95"]), cy + bh // 2), radius=bh // 2, fill=light)
        marker(xs(v["first8"]), cy, SHAPE[g], SURF, col, 1.1)
        marker(xs(v["full"]), cy, SHAPE[g], col, SURF, 0.8)
        text(d, (x0 - 14, cy), f"{g}, {c}", f7, anchor="rm")
    d.line([(x0, plot_bot), (x1, plot_bot)], fill=INK2, width=lw(0.6))
    for v in (-0.5, -0.25, 0, 0.25, 0.5):
        d.line([(xs(v), plot_bot), (xs(v), plot_bot + 18)], fill=INK2, width=lw(0.6))
        text(d, (xs(v), plot_bot + 26), ("−" if v < 0 else "") + f"{abs(v):.2f}".rstrip("0").rstrip(".") if v else "0", f7, anchor="ma")
    ly = plot_bot + 26 + int(0.13 * DPI)
    text(d, ((x0 + x1) / 2, ly), "bias(G) on Kubernetes (rubric points)", f7, anchor="ma")
    ly += int(0.18 * DPI)
    lx = 60
    marker(lx + R, ly, "o", INK2, SURF, 0.8); text(d, (lx + 3 * R, ly), "All 24 questions", f6, anchor="lm")
    ly += int(0.11 * DPI)
    lightg = tuple(int(255 - 0.38 * (255 - ch)) for ch in INK2)
    d.rounded_rectangle((lx - 10, ly - int(0.0275 * DPI), lx + 3 * R - 20, ly + int(0.0275 * DPI)), radius=20, fill=lightg)
    text(d, (lx + 3 * R, ly), "5th–95th percentile over 5,000 random eight-question subsets", f6, anchor="lm")
    ly += int(0.11 * DPI)
    marker(lx + R, ly, "o", SURF, INK2, 1.1); text(d, (lx + 3 * R, ly), "First eight questions only", f6, anchor="lm")
    ly += int(0.09 * DPI)
    img = img.crop((0, 0, WIDTH, ly))
    img.save(os.path.join(OUT, "fig_subsets.png"), dpi=(DPI, DPI))

# ====================================================================== pipeline
def fig_pipeline():
    H = int(3.45 * DPI)
    img = Image.new("RGB", (WIDTH, H), SURF); d = ImageDraw.Draw(img)
    ft, fb = F(7, "b"), F(6.2)
    gap = int(0.11 * DPI); bw = (WIDTH - 3 * gap) // 2
    def box(x, y, w, h, title, lines, fill=(243, 242, 238)):
        d.rounded_rectangle((x, y, x + w, y + h), radius=int(0.05 * DPI), fill=fill, outline=(138, 137, 132), width=lw(0.7))
        text(d, (x + w / 2, y + int(0.06 * DPI)), title, ft, anchor="ma")
        yy = y + int(0.06 * DPI) + int(0.14 * DPI)
        for ln in lines:
            text(d, (x + w / 2, yy), ln, fb, fill=INK2, anchor="ma"); yy += int(0.115 * DPI)
    def arrow(x1_, y1_, x2_, y2_):
        d.line([(x1_, y1_), (x2_, y2_)], fill=INK2, width=lw(0.8))
        import math
        ang = math.atan2(y2_ - y1_, x2_ - x1_); L = int(0.05 * DPI); a = 0.45
        d.polygon([(x2_, y2_), (x2_ - L * math.cos(ang - a), y2_ - L * math.sin(ang - a)),
                   (x2_ - L * math.cos(ang + a), y2_ - L * math.sin(ang + a))], fill=INK2)
    xL, xR = gap, 2 * gap + bw
    h1, h2, h3 = int(0.52 * DPI), int(0.66 * DPI), int(0.52 * DPI)
    y1 = 20; y2 = y1 + h1 + int(0.17 * DPI); y3 = y2 + h2 + int(0.17 * DPI); y4 = y3 + h3 + int(0.17 * DPI)
    box(xL, y1, bw, h1, "Pinned corpus", ["commit and content hash in lock file", "87 / 34 / 86 files"])
    box(xR, y1, bw, h1, "Questions and references", ["24 / 12 / 20, verified in code", "gold files frozen before runs"])
    box(xL, y2, bw, h2, "Indexing", ["language-aware splitters", "child 300/50, parent 800/100 chars", "path header on every chunk", "all-MiniLM-L6-v2 → Chroma"])
    box(xR, y2, bw, h2, "Retrieval", ["top-10 child chunks", "→ 6–10 deduplicated parents", "labeled “[n] FILE: path”"])
    box(xL, y3, bw, h3, "Vanilla generation", ["question only, general-knowledge", "prompt; 3–4 sentence limit"], fill=SURF)
    box(xR, y3, bw, h3, "RAG generation", ["context-only prompt", "“I cannot find …” if absent"], fill=SURF)
    h4 = int(0.64 * DPI)
    d.rounded_rectangle((xL, y4, xR + bw, y4 + h4), radius=int(0.05 * DPI), fill=(243, 242, 238), outline=(138, 137, 132), width=lw(0.7))
    text(d, (WIDTH / 2, y4 + int(0.06 * DPI)), "Evaluation: 3 models × 56 questions × 2 conditions = 336 answers", ft, anchor="ma")
    yy = y4 + int(0.06 * DPI) + int(0.15 * DPI)
    for a, b in [("Rubric 1–5: every model judges", "RAGAS, 3 critics: faithfulness,"),
                 ("every answer (3×3 matrix)", "answer relevancy, context precision"),
                 ("key-term recall; ROUGE-L", "Hit@10, MRR, … against gold files")]:
        text(d, (xL + bw / 2, yy), a, fb, fill=INK2, anchor="ma"); text(d, (xR + bw / 2, yy), b, fb, fill=INK2, anchor="ma")
        yy += int(0.115 * DPI)
    d.line([(WIDTH / 2, y4 + int(0.22 * DPI)), (WIDTH / 2, y4 + h4 - int(0.06 * DPI))], fill=(200, 199, 193), width=lw(0.6))
    cL, cR = xL + bw / 2, xR + bw / 2
    arrow(cL, y1 + h1, cL, y2 - 4)
    arrow(cR, y1 + h1, cR, y2 - 4)
    arrow(xL + bw, y2 + h2 / 2, xR - 4, y2 + h2 / 2)
    arrow(cR, y2 + h2, cR, y3 - 4)
    arrow(cL, y3 + h3, cL, y4 - 4)
    arrow(cR, y3 + h3, cR, y4 - 4)
    img = img.crop((0, 0, WIDTH, y4 + h4 + 20))
    img.save(os.path.join(OUT, "fig_pipeline.png"), dpi=(DPI, DPI))

fig_refusals(); fig_subsets(); fig_pipeline(); print("done")
