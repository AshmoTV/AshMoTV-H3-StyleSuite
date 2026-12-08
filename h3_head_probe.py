"""Per-(block, head) Style-Purity calibration for MiniMax H3 (AshMoTV-H3-StyleSuite).

Measures which individual attention heads inside MiniMax H3's DiT blocks specialize in:
  1. Rendering style (line art, brushwork, shading, gradients, palette) vs.
  2. Subject identity / object geometry (faces, silhouettes, clothing, layout)

Includes `polarity` control ("style" vs "content") on both `compute_stream_head_weights()` and
  `compute_pic_head_keep()`. Flipping polarity to "content" activates the subject/prop-carrying
  heads and silences style/lighting heads for zero-training Identity / Prop Lock.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

LOG_PREFIX = "[AshMoTV-H3-StyleSuite | Head Probe]"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
PROFILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles")

HEAD_STREAM_MODES = ("off", "positive_only", "soft", "hard_top_k")
HEAD_PIC_GATE_MODES = ("off", "content_heads", "soft_bias")
HEAD_POLARITIES = (
    "style (keep style, drop subject)",
    "content (lock subject/prop, drop style)",
)


def is_content_polarity(polarity):
    return str(polarity or "").strip().lower().startswith("content")


def list_profiles():
    """Return sorted profile filenames inside `profiles/` prefixed with 'none'."""
    os.makedirs(PROFILES_DIR, exist_ok=True)
    names = [fn for fn in sorted(os.listdir(PROFILES_DIR)) if fn.lower().endswith(".json")]
    return ["none"] + names


def find_profile_for_kind(model_kind="image"):
    """Find the first saved profile filename in `profiles/` whose `model_kind` matches (`image` or `video`).

    Legacy profiles without a `model_kind` field are treated as `"video"`. Returns filename or None.
    """
    want = str(model_kind or "video").strip().lower()
    os.makedirs(PROFILES_DIR, exist_ok=True)
    for fn in sorted(os.listdir(PROFILES_DIR)):
        if not fn.lower().endswith(".json"):
            continue
        full = os.path.join(PROFILES_DIR, fn)
        try:
            with open(full, "r", encoding="utf-8") as f:
                meta = json.load(f)
            kind = str(meta.get("model_kind", "video")).strip().lower()
            if kind == want:
                return fn
        except Exception:
            continue
    return None


def resolve_profile_path(profile_name, override_path=""):
    """Resolve either an explicit path override or a filename in `profiles/` -> path or None."""
    p = (override_path or "").strip().strip('"').strip("'")
    if p:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{LOG_PREFIX} head_profile_path not found: {p}")
        return p
    if not profile_name or profile_name == "none":
        return None
    full = os.path.join(PROFILES_DIR, profile_name)
    if not os.path.isfile(full):
        raise FileNotFoundError(f"{LOG_PREFIX} head_profile not found: {full}")
    return full


# ---------------------------------------------------------------------------
# Dataset discovery (supports subfolder style/subject.png OR flat style__subject.png)
# ---------------------------------------------------------------------------

def discover_probe_grid(dataset_dir):
    """Discover a factorial (style, subject) image grid in `dataset_dir`.

    Supported layouts:
      1. Subfolders per style:  <dataset_dir>/<style>/<subject>.<ext>
      2. Flat with '__':        <dataset_dir>/<style>__<subject>.<ext>
      3. Explicit manifest:     <dataset_dir>/manifest.json with [{"path", "style", "subject"}, ...]

    Returns list of dicts: [{"path": str, "style": str, "subject": str}, ...] sorted deterministically.
    """
    d = (dataset_dir or "").strip().strip('"').strip("'")
    if not d or not os.path.isdir(d):
        raise FileNotFoundError(f"{LOG_PREFIX} dataset_dir does not exist: {d!r}")

    manifest_path = os.path.join(d, "manifest.json")
    items = []
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for row in raw:
            p = row["path"]
            if not os.path.isabs(p):
                p = os.path.join(d, p)
            items.append({"path": p, "style": str(row["style"]), "subject": str(row["subject"])})
    else:
        subdirs = [e for e in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, e)) and not e.startswith(".")]
        for sd in subdirs:
            sub = os.path.join(d, sd)
            for fn in sorted(os.listdir(sub)):
                if fn.lower().endswith(IMAGE_EXTS):
                    stem = os.path.splitext(fn)[0]
                    items.append({"path": os.path.join(sub, fn), "style": sd, "subject": stem})
        if not items:
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith(IMAGE_EXTS) and "__" in fn:
                    stem = os.path.splitext(fn)[0]
                    style, subject = stem.split("__", 1)
                    items.append({"path": os.path.join(d, fn), "style": style.strip(), "subject": subject.strip()})

    if len(items) < 4:
        raise ValueError(
            f"{LOG_PREFIX} found {len(items)} probe images in {d!r}. Need at least a 2x2 grid (3x3 = 9 recommended) "
            "organized as <dir>/<style>/<subject>.png or <dir>/<style>__<subject>.png."
        )

    styles = sorted({it["style"] for it in items})
    subjects = sorted({it["subject"] for it in items})
    if len(styles) < 2 or len(subjects) < 2:
        raise ValueError(
            f"{LOG_PREFIX} need at least 2 distinct styles and 2 distinct subjects "
            f"(found styles={styles}, subjects={subjects})."
        )

    n_ss = n_sc = n_dd = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            same_st = items[i]["style"] == items[j]["style"]
            same_su = items[i]["subject"] == items[j]["subject"]
            if same_st and not same_su:
                n_ss += 1
            elif same_su and not same_st:
                n_sc += 1
            elif not same_st and not same_su:
                n_dd += 1
    if n_ss == 0 or n_sc == 0 or n_dd == 0:
        raise ValueError(
            f"{LOG_PREFIX} incomplete factorial grid: same-style pairs={n_ss}, same-subject pairs={n_sc}, "
            f"baseline pairs={n_dd}. Ensure subjects appear across multiple styles."
        )
    return items


# ---------------------------------------------------------------------------
# Per-head descriptors & factorial Style-Purity scoring
# ---------------------------------------------------------------------------

def head_descriptor(x):
    """Compact, position-invariant per-head activation descriptor from x [Sr, H, D].
    Concatenates normalized spatial mean and spatial std per head -> [H, 2*D] unit vectors (CPU fp32)."""
    xf = x.detach().float()
    mu = xf.mean(dim=0)
    sd = xf.std(dim=0, unbiased=False)
    mu_n = F.normalize(mu, dim=-1, eps=1e-6)
    sd_n = F.normalize(sd, dim=-1, eps=1e-6)
    desc = F.normalize(torch.cat((mu_n, sd_n), dim=-1), dim=-1, eps=1e-6)
    return desc.to("cpu")


def score_factorial_descriptors(descs, styles, subjects):
    """Score Style-Purity per (block, head) from descriptors [N, B, H, F].

    purity = style_gain - content_gain (> 0 = style head, < 0 = content/subject head).
    Returns dict of [B, H] float32 CPU tensors.
    """
    d = F.normalize(descs.detach().float().cpu(), dim=-1, eps=1e-6)
    n, n_blocks, n_heads, _ = d.shape
    ss_sum = torch.zeros((n_blocks, n_heads), dtype=torch.float64)
    sc_sum = torch.zeros((n_blocks, n_heads), dtype=torch.float64)
    dd_sum = torch.zeros((n_blocks, n_heads), dtype=torch.float64)
    n_ss = n_sc = n_dd = 0

    for i in range(n):
        for j in range(i + 1, n):
            same_st = styles[i] == styles[j]
            same_su = subjects[i] == subjects[j]
            if same_st and same_su:
                continue
            sim = (d[i] * d[j]).sum(dim=-1).double()
            if same_st:
                ss_sum += sim
                n_ss += 1
            elif same_su:
                sc_sum += sim
                n_sc += 1
            else:
                dd_sum += sim
                n_dd += 1

    if n_ss == 0 or n_sc == 0 or n_dd == 0:
        raise ValueError(f"{LOG_PREFIX} insufficient pairs (ss={n_ss}, sc={n_sc}, dd={n_dd})")

    style_sim = (ss_sum / n_ss).float()
    content_sim = (sc_sum / n_sc).float()
    base_sim = (dd_sum / n_dd).float()
    style_gain = style_sim - base_sim
    content_gain = content_sim - base_sim
    purity = style_gain - content_gain
    return {
        "style_sim": style_sim,
        "content_sim": content_sim,
        "base_sim": base_sim,
        "style_gain": style_gain,
        "content_gain": content_gain,
        "purity": purity,
    }


def compute_pic_cross_metrics(q_vid, k_all, v_all, pic_rows, samples=64):
    """For Pass 2 (Picture-Token Probe): compute exact per-head `pic_mass` [H] and `pic_desc` [H, 2*D]."""
    sv, heads, head_dim = q_vid.shape
    scale = 1.0 / math.sqrt(head_dim)
    pr = pic_rows.to(q_vid.device)
    kp = k_all[pr]
    vp = v_all[pr]

    idx = torch.linspace(0, sv - 1, min(samples, sv)).long().to(q_vid.device)
    qs = q_vid[idx].float()
    logits_all = torch.einsum("nhd,shd->hns", qs, k_all.float()) * scale
    lse_all = torch.logsumexp(logits_all, dim=-1)
    lse_pic = torch.logsumexp(logits_all[..., pr], dim=-1)
    pic_mass = torch.exp((lse_pic - lse_all).clamp(max=0.0)).mean(dim=-1).to("cpu")

    chunk = 512
    parts = []
    kp_f = kp.float()
    vp_f = vp.float()
    for a in range(0, sv, chunk):
        qc = q_vid[a:a + chunk].float()
        l_pic = torch.einsum("nhd,phd->hnp", qc, kp_f) * scale
        w_pic = torch.softmax(l_pic, dim=-1)
        out_c = torch.einsum("hnp,phd->nhd", w_pic, vp_f)
        parts.append(out_c)
    pic_out = torch.cat(parts, dim=0)
    return pic_mass, head_descriptor(pic_out)


# ---------------------------------------------------------------------------
# Profile JSON serialization & per-head inference weight derivation
# ---------------------------------------------------------------------------

def save_profile(path, profile_dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile_dict, f, indent=2)
    return path


def load_profile(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = dict(data)
    for key in ("stream_purity", "stream_style_gain", "stream_content_gain",
                "pic_purity", "pic_style_gain", "pic_content_gain", "pic_mass"):
        if key in data and data[key] is not None:
            out[key] = torch.tensor(data[key], dtype=torch.float32)
    return out


def compute_stream_head_weights(
    stream_purity,
    mode="off",
    strength=1.0,
    keep_frac=0.45,
    preserve_share=True,
    blocks=None,
    max_mult=1.5,
    polarity="style",
):
    """Derive per-(block, head) multipliers [B, H] for Shared Attention `ref_share`.

    - `polarity`:
        * `"style"` (default): selects high-purity style heads (drops subject-carrying heads).
        * `"content"`: negates purity to select subject/prop-carrying heads (drops style/lighting heads)
          for zero-training Identity / Prop Lock.
    - `mode`: `"off"`, `"positive_only"` (alias `"style_only"`), `"soft"`, or `"hard_top_k"`.
    """
    s = min(max(float(strength), 0.0), 1.0)
    if stream_purity is None or mode == "off" or s <= 0.0:
        return None
    p = stream_purity.detach().float().cpu()
    if is_content_polarity(polarity):
        p = -p
    n_blocks, n_heads = p.shape
    kf = min(max(float(keep_frac), 0.05), 1.0)

    if blocks is not None:
        active_mask = torch.tensor([b in blocks for b in range(n_blocks)], dtype=torch.bool).unsqueeze(1).expand_as(p)
    else:
        active_mask = torch.ones_like(p, dtype=torch.bool)
    vals = p[active_mask]
    if vals.numel() == 0:
        return None

    if mode == "hard_top_k":
        thresh = float(torch.quantile(vals, 1.0 - kf).item())
        raw = (p >= thresh).float()
    elif mode in ("positive_only", "style_only"):
        pos = vals.clamp_min(0.0)
        nz = pos[pos > 1e-6]
        scale = float(torch.quantile(nz, 0.90).item()) if nz.numel() > 0 else 1.0
        raw = (p.clamp_min(0.0) / max(scale, 1e-6)).clamp(0.0, 1.0)
    elif mode == "soft":
        thresh = float(torch.quantile(vals, 1.0 - kf).item())
        spread = max(float(vals.std(unbiased=False).item()) * 0.5, 1e-4)
        raw = torch.sigmoid((p - thresh) / spread)
    else:
        raise ValueError(f"{LOG_PREFIX} unknown head_stream_mode {mode!r}")

    w = torch.lerp(torch.ones_like(raw), raw, s)
    if preserve_share:
        mean_active = float(w[active_mask].mean().item())
        if mean_active > 1e-4:
            w = (w / mean_active).clamp(0.0, float(max_mult))
    return w


def compute_pic_head_keep(
    pic_purity,
    pic_mass=None,
    mode="off",
    keep_frac=0.40,
    polarity="style",
):
    """Derive per-(block, head) keep weights [B, H] in [0, 1] for `<Picture 1>` vision-token gating.

    - `polarity="style"`: keeps top `keep_frac` style-pure heads open, slices out content/subject heads.
    - `polarity="content"`: keeps top `keep_frac` content/identity heads open, slices out style/lighting heads.
    """
    if pic_purity is None or mode == "off":
        return None
    p = pic_purity.detach().float().cpu()
    if is_content_polarity(polarity):
        p = -p
    kf = min(max(float(keep_frac), 0.05), 1.0)

    if pic_mass is not None:
        m = pic_mass.detach().float().cpu()
        active = m > max(float(m.mean().item()) * 0.1, 1e-4)
        vals = p[active] if bool(active.any()) else p.reshape(-1)
    else:
        vals = p.reshape(-1)

    thresh = float(torch.quantile(vals, 1.0 - kf).item())
    if mode == "content_heads":
        return (p >= thresh).float()
    if mode == "soft_bias":
        spread = max(float(vals.std(unbiased=False).item()) * 0.5, 1e-4)
        return torch.sigmoid((p - thresh) / spread)
    raise ValueError(f"{LOG_PREFIX} unknown head_pic_gate_mode {mode!r}")


# ---------------------------------------------------------------------------
# Summary report & pure-NumPy/PyTorch heatmap visualization
# ---------------------------------------------------------------------------

def format_profile_report(profile):
    """Human-readable report highlighting top style heads, top content heads, and per-block averages."""
    sp = profile["stream_purity"]
    n_blocks, n_heads = sp.shape
    lines = [
        f"H3 Head Style-Purity Profile: {profile.get('name', 'unnamed')} ({n_blocks} blocks x {n_heads} heads)",
        f"Grid: {len(profile.get('styles', []))} styles {profile.get('styles', [])} x "
        f"{len(profile.get('subjects', []))} subjects {profile.get('subjects', [])} ({profile.get('n_images', 0)} images)",
    ]

    def _top_bottom(mat, label, extra=None):
        flat = mat.reshape(-1)
        top_idx = torch.topk(flat, k=min(10, flat.numel())).indices.tolist()
        bot_idx = torch.topk(-flat, k=min(10, flat.numel())).indices.tolist()
        pos_frac = float((flat > 0).float().mean().item()) * 100.0
        out = [f"\n--- {label} (positive style-pure heads: {pos_frac:.1f}%) ---"]
        top_s = ", ".join(f"b{i // n_heads}.h{i % n_heads}({float(flat[i]):+.3f})" for i in top_idx)
        bot_s = ", ".join(f"b{i // n_heads}.h{i % n_heads}({float(flat[i]):+.3f})" for i in bot_idx)
        out.append(f"  Top STYLE   heads : {top_s}")
        out.append(f"  Top CONTENT heads : {bot_s}")
        bands = []
        for b0 in range(0, n_blocks, 5):
            b1 = min(n_blocks, b0 + 5)
            avg = float(mat[b0:b1].mean().item())
            bands.append(f"b{b0:02d}-{b1 - 1:02d}:{avg:+.3f}")
        out.append("  Block bands       : " + "  ".join(bands))
        if extra is not None:
            leak_impact = (-mat).clamp_min(0.0) * extra
            imp_idx = torch.topk(leak_impact.reshape(-1), k=min(10, flat.numel())).indices.tolist()
            imp_s = ", ".join(
                f"b{i // n_heads}.h{i % n_heads}(pur={float(flat[i]):+.3f}, mass={float(extra.reshape(-1)[i]):.3f})"
                for i in imp_idx
            )
            out.append(f"  Strongest content-reading <Picture 1> heads: {imp_s}")
        return out

    lines.extend(_top_bottom(sp, "Shared-Attention Stream Purity (V_ref + attn_out)"))
    if profile.get("pic_purity") is not None:
        lines.extend(_top_bottom(profile["pic_purity"], "<Picture 1> Vision-Token Purity", extra=profile.get("pic_mass")))
    return "\n".join(lines)


def _diverging_colormap(norm_2d):
    v = np.clip(norm_2d, -1.0, 1.0)
    base = np.array([0.13, 0.14, 0.17], dtype=np.float32)
    pos_c = np.array([0.12, 0.85, 0.45], dtype=np.float32)
    neg_c = np.array([0.92, 0.22, 0.24], dtype=np.float32)
    pos = np.clip(v, 0.0, 1.0)[..., None]
    neg = np.clip(-v, 0.0, 1.0)[..., None]
    rgb = base + pos * (pos_c - base) + neg * (neg_c - base)
    return np.clip(rgb, 0.0, 1.0)


def render_profile_heatmap(profile, cell_h=12, cell_w=16):
    panels = [("stream", profile["stream_purity"])]
    if profile.get("pic_purity") is not None:
        panels.append(("pic", profile["pic_purity"]))

    rendered = []
    for _, mat in panels:
        arr = mat.detach().float().cpu().numpy()
        scale = max(float(np.quantile(np.abs(arr), 0.97)), 1e-4)
        rgb = _diverging_colormap(arr / scale)
        nb, nh, _ = rgb.shape
        img = np.repeat(np.repeat(rgb, cell_h, axis=0), cell_w, axis=1)
        img[::cell_h, :, :] *= 0.72
        img[:, ::cell_w, :] *= 0.78
        for b in range(0, nb, 5):
            y = b * cell_h
            img[y:y + 2, :, :] = np.array([0.85, 0.85, 0.90], dtype=np.float32)
        rendered.append(img)

    pad = 16
    bar_w = 18
    h_px = rendered[0].shape[0]
    w_px = sum(p.shape[1] for p in rendered) + pad * (len(rendered) + 2) + bar_w
    canvas = np.full((h_px + 2 * pad, w_px, 3), 0.08, dtype=np.float32)

    x = pad
    for p in rendered:
        canvas[pad:pad + h_px, x:x + p.shape[1], :] = p
        x += p.shape[1] + pad

    grad = np.linspace(1.0, -1.0, h_px, dtype=np.float32)[:, None]
    bar = _diverging_colormap(np.repeat(grad, bar_w, axis=1))
    canvas[pad:pad + h_px, x:x + bar_w, :] = bar

    return torch.from_numpy(canvas).unsqueeze(0)
