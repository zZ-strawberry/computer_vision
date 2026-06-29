# -*- coding: utf-8 -*-
"""Parse ablation run.log files + compute image-based metrics from saved results.
Outputs _report_data.json with REAL measured numbers for the report.
torch is unavailable, so all image metrics are pure numpy/PIL."""
import os, re, json, glob
import numpy as np
from PIL import Image

BASE = r"e:\project\computer_vision"
ABL = os.path.join(BASE, "ablation_results")
IMAGES = os.path.join(BASE, "images")
OUT = os.path.join(BASE, "output")
OUT_IMP = os.path.join(BASE, "output_improved")

EXPERIMENTS = [
    ("01_original_paper",    "原论文复现 (L-BFGS, 无改进)"),
    ("02_improved_full",     "完全体改进版 (全部改进)"),
    ("03_no_multiscale",     "去掉多尺度"),
    ("04_no_amp",            "去掉混合精度 AMP"),
    ("05_no_color_preserve", "去掉色彩保留"),
    ("06_no_tv",             "去掉 TV 正则"),
    ("07_lbfgs_full",        "L-BFGS 完全体"),
    ("08_adam_single_scale", "Adam 单尺度"),
]

# ---------- 1. parse logs for elapsed + final losses ----------
saved_re = re.compile(r"Saved:\s*(.+?\.jpg)\s*\(elapsed:\s*([\d.]+)s\)")
# tolerant: keys may be reordered (tqdm sorts; Adam inserts LR between Content & Style)
c_re = re.compile(r"Content=([\d.]+)")
s_re = re.compile(r"Style=([\d.]+)")
tv_re = re.compile(r"TV=([\d.]+)")
pair_re = re.compile(r"\[(\d+)/(\d+)\].*?(content_\w+).*?(style_\w+)")
scale_re = re.compile(r"Scale (\d+)px:\s*\d+%.*?\|\s*(\d+)/(\d+)")

def _pf(a):
    mc, ms, mt = c_re.search(a), s_re.search(a), tv_re.search(a)
    if mc and ms:
        return (float(mc.group(1)), float(ms.group(1)),
                float(mt.group(1)) if mt else 0.0)
    return None

def parse_log(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    atoms = re.split(r"[\r\n]", raw)
    pairs = []
    last_pf = None
    for a in atoms:
        pf = _pf(a)
        if pf:
            last_pf = pf
        s = saved_re.search(a)
        if s:
            fname = os.path.basename(s.group(1))
            elapsed = float(s.group(2))
            c, st, tv = (last_pf if last_pf else (None, None, None))
            pairs.append({"pair": fname, "elapsed": elapsed,
                          "content": c, "style": st, "tv": tv})
            last_pf = None
    return pairs

def parse_trajectory(path, want_content="content_cat", want_style="style_starry_night"):
    """Extract (cumulative_step, content, style) trajectory for one pair."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    atoms = re.split(r"[\r\n]", raw)
    in_pair = False
    traj = []
    scale_base = 0
    last_scale_size = None
    seen_steps = set()
    for a in atoms:
        pm = pair_re.search(a)
        if pm:
            cur = (want_content in a) and (want_style in a)
            if in_pair and not cur:
                break  # finished our pair
            in_pair = cur
            scale_base = 0
            last_scale_size = None
            seen_steps = set()
            continue
        if not in_pair:
            continue
        sm = scale_re.search(a)
        pf = _pf(a)
        if sm and pf:
            scale_size = int(sm.group(1))
            step = int(sm.group(2))
            if last_scale_size is not None and scale_size != last_scale_size:
                scale_base = traj[-1][0] if traj else 0
                seen_steps = set()
            last_scale_size = scale_size
            gstep = scale_base + step
            if gstep in seen_steps:
                continue
            seen_steps.add(gstep)
            traj.append((gstep, pf[0], pf[1], scale_size))
    return traj

log_data = {}
for name, desc in EXPERIMENTS:
    lp = os.path.join(ABL, name, "run.log")
    pairs = parse_log(lp) if os.path.exists(lp) else []
    times = [p["elapsed"] for p in pairs if p["elapsed"] is not None]
    log_data[name] = {
        "desc": desc,
        "n_pairs": len(pairs),
        "mean_elapsed": round(float(np.mean(times)), 1) if times else None,
        "min_elapsed": round(float(min(times)), 1) if times else None,
        "max_elapsed": round(float(max(times)), 1) if times else None,
        "total_elapsed": round(float(np.sum(times)), 1) if times else None,
        "pairs": pairs,
    }

# ---------- 2. image-based metrics (numpy) ----------
def load(path, size=256):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0

def rgb_to_ycbcr(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.564 * (b - y) + 0.5
    cr = 0.713 * (r - y) + 0.5
    return y, cb, cr

def tv_norm(a):
    """mean total variation (per-pixel, normalized) — smoothness (lower=smoother)."""
    y, _, _ = rgb_to_ycbcr(a)
    dx = np.abs(np.diff(y, axis=1)).mean()
    dy = np.abs(np.diff(y, axis=0)).mean()
    return float(dx + dy)

def grad_corr(a, content):
    """gradient-orientation correlation of luminance => content structure preservation."""
    ya, _, _ = rgb_to_ycbcr(a)
    yc, _, _ = rgb_to_ycbcr(content)
    gax = np.diff(ya, axis=1)[:-1, :]; gay = np.diff(ya, axis=0)[:, :-1]
    gcx = np.diff(yc, axis=1)[:-1, :]; gcy = np.diff(yc, axis=0)[:, :-1]
    ma = np.sqrt(gax**2 + gay**2).ravel()
    mc = np.sqrt(gcx**2 + gcy**2).ravel()
    if ma.std() < 1e-8 or mc.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(ma, mc)[0, 1])

def chroma_dist_to_content(a, content):
    """mean chroma (Cb,Cr) distance to content => color preservation (lower=more preserved)."""
    _, cba, cra = rgb_to_ycbcr(a)
    _, cbc, crc = rgb_to_ycbcr(content)
    return float(np.sqrt((cba - cbc) ** 2 + (cra - crc) ** 2).mean())

def colorfulness(a):
    """Hasler-Susstrunk colorfulness."""
    r, g, b = a[..., 0] * 255, a[..., 1] * 255, a[..., 2] * 255
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)

# canonical content images
contents = {
    "content_cat": load(os.path.join(IMAGES, "content_cat.jpg")),
    "content_building": load(os.path.join(IMAGES, "content_building.jpg")),
    "content_forest": load(os.path.join(IMAGES, "content_forest.jpg")),
}

def content_of(fname):
    for k in contents:
        if k in fname:
            return contents[k]
    return None

# metrics per ablation experiment (averaged over its 9 pairs)
abl_metrics = {}
for name, desc in EXPERIMENTS:
    d = os.path.join(ABL, name)
    imgs = sorted(glob.glob(os.path.join(d, "*.jpg")))
    rows = []
    for ip in imgs:
        fn = os.path.basename(ip)
        c = content_of(fn)
        if c is None:
            continue
        a = load(ip)
        rows.append({
            "pair": fn,
            "tv": tv_norm(a),
            "grad_corr": grad_corr(a, c),
            "chroma_dist": chroma_dist_to_content(a, c),
            "colorfulness": colorfulness(a),
        })
    def avg(k):
        v = [r[k] for r in rows]
        return round(float(np.mean(v)), 4) if v else None
    abl_metrics[name] = {
        "desc": desc,
        "tv": avg("tv"),
        "grad_corr": avg("grad_corr"),
        "chroma_dist": avg("chroma_dist"),
        "colorfulness": avg("colorfulness"),
        "per_pair": rows,
    }

# original (output/) vs improved (output_improved/) global metrics
def dir_metrics(d, prefix):
    imgs = sorted(glob.glob(os.path.join(d, prefix + "*.jpg")))
    rows = []
    for ip in imgs:
        fn = os.path.basename(ip)
        c = content_of(fn)
        if c is None:
            continue
        a = load(ip)
        rows.append({"tv": tv_norm(a), "grad_corr": grad_corr(a, c),
                     "chroma_dist": chroma_dist_to_content(a, c),
                     "colorfulness": colorfulness(a)})
    def avg(k):
        return round(float(np.mean([r[k] for r in rows])), 4) if rows else None
    return {"n": len(rows), "tv": avg("tv"), "grad_corr": avg("grad_corr"),
            "chroma_dist": avg("chroma_dist"), "colorfulness": avg("colorfulness")}

global_cmp = {
    "original": dir_metrics(OUT, "result_"),
    "improved": dir_metrics(OUT_IMP, "improved_"),
}

data = {"timing": log_data, "ablation_metrics": abl_metrics, "global_cmp": global_cmp}

# ---------- trajectories for convergence curve (canonical pair) ----------
trajectories = {}
for name in ["01_original_paper", "02_improved_full", "07_lbfgs_full"]:
    lp = os.path.join(ABL, name, "run.log")
    if os.path.exists(lp):
        trajectories[name] = parse_trajectory(lp)
data["trajectories"] = trajectories

with open(os.path.join(BASE, "_report_data.json"), "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

# ---------- print summary ----------
print("=" * 78)
print("TIMING (real, measured on CUDA GPU)")
print("=" * 78)
print(f"{'exp':<24}{'n':>3}{'mean(s)':>9}{'min':>7}{'max':>7}{'total(s)':>10}")
for name, _ in EXPERIMENTS:
    t = log_data[name]
    print(f"{name:<24}{t['n_pairs']:>3}{str(t['mean_elapsed']):>9}"
          f"{str(t['min_elapsed']):>7}{str(t['max_elapsed']):>7}{str(t['total_elapsed']):>10}")

print("\n" + "=" * 78)
print("IMAGE METRICS per ablation (avg over 9 pairs)")
print("=" * 78)
print(f"{'exp':<24}{'TV↓':>9}{'gradCorr↑':>11}{'chromaDist↓':>13}{'colorful':>10}")
for name, _ in EXPERIMENTS:
    m = abl_metrics[name]
    print(f"{name:<24}{m['tv']:>9}{m['grad_corr']:>11}{m['chroma_dist']:>13}{m['colorfulness']:>10}")

print("\n" + "=" * 78)
print("GLOBAL: original output/ vs improved output_improved/ (avg over 9)")
print("=" * 78)
for k, v in global_cmp.items():
    print(f"{k:<12} TV={v['tv']}  gradCorr={v['grad_corr']}  "
          f"chromaDist={v['chroma_dist']}  colorful={v['colorfulness']}")

# canonical pair final losses
print("\n" + "=" * 78)
print("FINAL LOSSES for cat x starry_night (from logs)")
print("=" * 78)
for name, _ in EXPERIMENTS:
    for p in log_data[name]["pairs"]:
        if "cat__style_starry_night" in p["pair"]:
            print(f"{name:<24} elapsed={p['elapsed']}s  "
                  f"Content={p['content']}  Style={p['style']}  TV={p['tv']}")

print("\n" + "=" * 78)
print("TRAJECTORY samples (cat x starry_night)")
print("=" * 78)
for name, tr in trajectories.items():
    print(f"{name}: {len(tr)} samples; "
          f"first={tr[0] if tr else None}; last={tr[-1] if tr else None}")
print("\nSaved _report_data.json")
