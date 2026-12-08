"""AshMoTV H3 Auto Style Director (AshMoTV-H3-StyleSuite): VLM-driven 4-regime style planner + continuous physical math.

Architecture:
  1. Single-pass structured VLM classification (`vlm_clip` -> `REGIME`, `CLUTTERED_BG`, `TINY_DETAIL`, `CAPTION`)
     generalizes zero-shot to any art medium or tactile craft (embroidery, woodcut, stained glass, clay, beadwork,
     watercolor, neon, film grades) without fragile per-image pixel-threshold whack-a-mole.
  2. Collapses 8 discrete pixel buckets into 4 broad physical regimes (`linework`, `2d_art`, `3d_craft`, `photo_grade`)
     plus a `style_type` manual override dropdown as a permanent escape hatch.
  3. Uses pure PyTorch math strictly for continuous physical quantities (smooth `preserve_luma` taper from key
     extremeness, unconditional Lanczos resolution cap <= 768 px, sparse-canvas ACR safety guard, and source-video
     dimensions / 17k+5 frame snapping / motion / green-screen analysis).
  4. Marks Shared Attention core slider keys as `soft_keys` so any slider the user edits directly on
     `AshMoTV H3 Shared Attention` (e.g. `start_percent`, `ref_share_start/end`, `ref_sigma_scale`, `blocks`) always takes
     precedence over Auto Style Director's defaults.
  5. Automatically guards H3-Image T2I against loading the H3-Video Head Profile (`h3_probe_avg.json`) unless a
     matching `"model_kind": "image"` profile exists in `profiles/`.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

import comfy.utils

from . import h3_auto_style as auto_st
from . import h3_head_probe as hp
from . import h3_prompts as pr

LOG_PREFIX = "[AshMoTV-H3-StyleSuite | Auto Director]"
CANVAS_MULTIPLE = 32
STYLE_MAX_SIDE = 768

DIRECTOR_TASKS = (
    "V2V Full Restyle",
    "T2V Stylized Scene",
    "V2V VFX Masked Reskin",
    "V2V Relight & Colour Grade",
    "V2V Stop-Motion / Animation Craft",
    "H3-Image T2I Style",
    "H3-Image I2I Restyle",
)

STYLE_TYPES = (
    "auto (VLM)",
    "linework",
    "2d_art",
    "3d_craft",
    "photo_grade",
)

ATTENTION_MODES = (
    "auto (best per style)",
    "pdr (StyleID++)",
    "untwisting_rope",
)

STYLE_MASK_MODES = (
    "keep_masked_only (foreground mask)",
    "hide_masked (background mask)",
)

# Shared Attention core slider keys that Auto Style Director sets as soft defaults;
# if the user manually edits any of these sliders on H3 Shared Attention, the user's value wins.
DIRECTOR_SOFT_KEYS = frozenset({
    "ref_share_start",
    "ref_share_end",
    "high_scale_start",
    "high_scale_end",
    "low_scale_start",
    "low_scale_end",
    "nope_scale",
    "ref_sigma_scale",
    "blocks",
    "start_percent",
    "end_percent",
})

# H3 Video optimal frame counts follow 17k + 5
H3_FRAME_BUCKETS = (5, 22, 39, 56, 73, 90, 107, 124)


def _snap32(n):
    return max(CANVAS_MULTIPLE, int(round(float(n) / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)


def snap_h3_length(n_frames):
    """Snap a video frame count to the closest H3-optimal `17k + 5` length not exceeding `n_frames`."""
    n = int(n_frames)
    if n <= 1:
        return 1
    best = H3_FRAME_BUCKETS[0]
    for b in H3_FRAME_BUCKETS:
        if b <= n:
            best = b
        else:
            break
    return best


def _sobel_laplacian(gray_4d):
    """Compute Sobel gradient magnitude and abs Laplacian on `[1, 1, H, W]` fp32 tensor."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      dtype=gray_4d.dtype, device=gray_4d.device).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                      dtype=gray_4d.dtype, device=gray_4d.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray_4d, kx, padding=1)
    gy = F.conv2d(gray_4d, ky, padding=1)
    grad = torch.hypot(gx, gy)[0, 0]
    lap = F.conv2d(gray_4d, kl, padding=1).abs()[0, 0]
    return grad, lap


def _lerp(a, b, t):
    return float(a) + (float(b) - float(a)) * float(t)


def _clamp01(x):
    return min(max(float(x), 0.0), 1.0)


# ---------------------------------------------------------------------------
# 1. Continuous Style Physics, Unconditional Cap-Resize, Zoom-Crop & BG Mask
# ---------------------------------------------------------------------------

def measure_style_physics(style_image):
    """Measure continuous physical properties of `style_image` in pure PyTorch (~10 ms on CPU).

    Does NOT attempt fragile semantic classification of fabric vs woodcut; only computes exact physical
    quantities (size, frame count, key extremeness, dark/bright fractions, high-frequency ratio) plus a
    conservative no-VLM fallback regime (`2d_art` unless unambiguously sparse void/white lineart).
    """
    n_frames = int(style_image.shape[0])
    img = style_image[0, ..., :3].detach().cpu().float().clamp(0.0, 1.0)  # [H, W, 3]
    h, w, _ = img.shape

    scale = min(1.0, 512.0 / max(h, w, 1))
    sh = max(32, int(round(h * scale)))
    sw = max(32, int(round(w * scale)))
    x4 = F.interpolate(img.permute(2, 0, 1).unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False)
    rgb = x4[0].permute(1, 2, 0)
    g4 = 0.299 * x4[:, 0:1] + 0.587 * x4[:, 1:2] + 0.114 * x4[:, 2:3]
    luma = g4[0, 0]
    grad, lap = _sobel_laplacian(g4)

    med_luma = float(luma.median().item())
    dark_frac = float((luma < 0.12).float().mean().item())
    bright_frac = float((luma > 0.82).float().mean().item())
    key_extremeness = max(dark_frac, bright_frac)

    mx = rgb.max(dim=-1).values
    mn = rgb.min(dim=-1).values
    sat_map = (mx - mn) / (mx + 1e-5)
    mean_sat = float(sat_map.mean().item())
    hf_ratio = float(lap.mean().item()) / (float(grad.mean().item()) + 1e-5)
    fg_mask = (luma <= 0.82) | (sat_map > 0.12)
    fg_crisp = float((lap[fg_mask] > 0.06).float().mean().item()) if bool(fg_mask.any()) else 0.0

    # Center vs outer 10% rim gradient ratio (used only to verify whether tiny-detail zoom-crop makes sense)
    ry, rx = max(4, sh // 10), max(4, sw // 10)
    rim = torch.zeros((sh, sw), dtype=torch.bool)
    rim[:ry, :] = True
    rim[:sh // 2, :rx] = True
    rim[:sh // 2, -rx:] = True
    center = torch.zeros((sh, sw), dtype=torch.bool)
    center[sh // 4:max(sh // 4 + 1, (3 * sh) // 4), sw // 4:max(sw // 4 + 1, (3 * sw) // 4)] = True
    cb_grad = float(grad[center].mean().item()) / (float(grad[rim].mean().item()) + 1e-5)

    extreme_dark = (dark_frac >= 0.45 and med_luma <= 0.15)
    extreme_bright = (bright_frac >= 0.60 and med_luma >= 0.82)

    # Conservative no-VLM fallback: never misclassify fabric/embroidery/illustrations!
    fallback_tiny = False
    if extreme_dark and hf_ratio >= 1.55:
        fallback_regime = "linework"
        fallback_tiny = True
    elif bright_frac >= 0.80 and med_luma >= 0.90 and fg_crisp >= 0.55:
        fallback_regime = "linework"
    else:
        fallback_regime = "2d_art"

    return {
        "n_frames": n_frames,
        "is_animated": n_frames > 1,
        "width": int(w),
        "height": int(h),
        "median_luma": round(med_luma, 3),
        "dark_frac": round(dark_frac, 3),
        "bright_frac": round(bright_frac, 3),
        "key_extremeness": round(key_extremeness, 3),
        "mean_sat": round(mean_sat, 3),
        "hf_ratio": round(hf_ratio, 3),
        "fg_crisp": round(fg_crisp, 3),
        "center_border_grad": round(cb_grad, 3),
        "extreme_dark": bool(extreme_dark),
        "extreme_bright": bool(extreme_bright),
        "fallback_regime": fallback_regime,
        "fallback_tiny": bool(fallback_tiny),
    }


def cap_style_resolution(style_image, max_side=STYLE_MAX_SIDE):
    """Unconditionally Lanczos-cap oversized style images to `<= max_side` (divisible by 32) so H3's 8x VAE
    and Shared Attention never bloat on 1600px/4K inputs or shrink macro weave/brush textures out of scale."""
    _, h, w, _ = style_image.shape
    ms = _snap32(max(256, int(max_side)))
    if max(h, w) <= ms:
        return style_image, None
    scale = float(ms) / float(max(h, w))
    tw = _snap32(w * scale)
    th = _snap32(h * scale)
    samples = style_image[..., :3].movedim(-1, 1)
    resized = comfy.utils.common_upscale(samples, tw, th, "lanczos", "disabled").movedim(1, -1).clamp(0.0, 1.0)
    return resized.contiguous(), (tw, th)


def auto_crop_dense_detail(style_image, crop_frac=0.65):
    """Zoom-crop the densest micro-edge region of a tiny-detail line/typography reference (multiples of 32)."""
    _, h, w, _ = style_image.shape
    ch = _snap32(max(256, int(round(h * float(crop_frac)))))
    cw = _snap32(max(256, int(round(w * float(crop_frac)))))
    ch = min(h - (h % CANVAS_MULTIPLE) if h >= CANVAS_MULTIPLE else h, ch)
    cw = min(w - (w % CANVAS_MULTIPLE) if w >= CANVAS_MULTIPLE else w, cw)
    if ch <= 0 or cw <= 0 or (ch >= h - 32 and cw >= w - 32):
        return style_image, None

    img0 = style_image[0, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
    grid_h, grid_w = 64, 64
    x4 = F.interpolate(img0.permute(2, 0, 1).unsqueeze(0), size=(grid_h, grid_w), mode="bilinear", align_corners=False)
    g4 = 0.299 * x4[:, 0:1] + 0.587 * x4[:, 1:2] + 0.114 * x4[:, 2:3]
    _, lap = _sobel_laplacian(g4)

    kh = max(4, min(grid_h, int(round(grid_h * (ch / float(h))))))
    kw = max(4, min(grid_w, int(round(grid_w * (cw / float(w))))))
    scores = F.avg_pool2d(lap.unsqueeze(0).unsqueeze(0), kernel_size=(kh, kw), stride=1)[0, 0]
    best_flat = int(scores.argmax().item())
    by = best_flat // scores.shape[1]
    bx = best_flat % scores.shape[1]

    y0 = min(max(0, int(round(by / float(grid_h) * h))), h - ch)
    x0 = min(max(0, int(round(bx / float(grid_w) * w))), w - cw)
    cropped = style_image[:, y0:y0 + ch, x0:x0 + cw, :].contiguous()
    return cropped, (y0, x0, ch, cw)


def estimate_style_bg_mask(style_image):
    """Estimate a soft background-exclusion mask `[1, H, W]` (`1.0` = hide cluttered BG, `0.0` = keep craft).

    Only invoked when VLM flags `CLUTTERED_BG: yes` (with `auto_bg_mask=True` and no manual `style_mask`).
    """
    img = style_image[0, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
    h, w, _ = img.shape
    sh, sw = 128, 128
    x4 = F.interpolate(img.permute(2, 0, 1).unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False)
    rgb = x4[0].permute(1, 2, 0)
    g4 = 0.299 * x4[:, 0:1] + 0.587 * x4[:, 1:2] + 0.114 * x4[:, 2:3]
    grad, lap = _sobel_laplacian(g4)

    rim = 12
    protos = torch.stack([
        rgb[:rim, :, :].reshape(-1, 3).median(dim=0).values,
        rgb[-rim:, :, :].reshape(-1, 3).median(dim=0).values,
        rgb[:, :rim, :].reshape(-1, 3).median(dim=0).values,
        rgb[:, -rim:, :].reshape(-1, 3).median(dim=0).values,
    ], dim=0)
    cdist = (rgb.unsqueeze(2) - protos.view(1, 1, 4, 3)).norm(dim=-1).min(dim=-1).values
    cdist = cdist / cdist.max().clamp_min(1e-5)

    detail = (0.5 * grad / grad.max().clamp_min(1e-5) + 0.5 * lap / lap.max().clamp_min(1e-5))
    detail = F.avg_pool2d(detail.unsqueeze(0).unsqueeze(0), kernel_size=9, stride=1, padding=4)[0, 0]
    detail = detail / detail.max().clamp_min(1e-5)

    ys = torch.linspace(-1.0, 1.0, sh).view(sh, 1)
    xs = torch.linspace(-1.0, 1.0, sw).view(1, sw)
    rad = torch.sqrt((xs / 0.88) ** 2 + (ys / 0.92) ** 2)
    center_prior = torch.exp(-0.95 * (rad ** 2))

    fg_score = (0.45 * cdist + 0.25 * detail + 0.30 * center_prior)
    fg_score = F.avg_pool2d(fg_score.unsqueeze(0).unsqueeze(0), kernel_size=9, stride=1, padding=4)[0, 0]

    bmask = torch.ones((sh, sw), dtype=torch.bool)
    bmask[rim:-rim, rim:-rim] = False
    b_thresh = float(torch.quantile(fg_score[bmask], 0.72).item())
    med_all = float(fg_score.median().item())
    thresh = min(max(b_thresh, med_all * 0.85), float(torch.quantile(fg_score.reshape(-1), 0.65).item()))

    spread = max(float(fg_score.std().item()) * 0.28, 0.03)
    bg_soft = torch.sigmoid((thresh - fg_score) / spread)
    bg_soft = F.avg_pool2d(bg_soft.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2)[0, 0].clamp(0.0, 1.0)
    bg_frac = float((bg_soft > 0.5).float().mean().item())
    if bg_frac < 0.14 or bg_frac > 0.72:
        return None
    up = F.interpolate(bg_soft.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)[0]
    return up.clamp(0.0, 1.0)


def normalize_style_mask(mask, mask_mode):
    """Convert a user mask (`keep_masked_only` foreground mask or `hide_masked` background mask) to `1.0 = hide`."""
    if mask is None:
        return None
    m = mask.detach().cpu().float().clamp(0.0, 1.0)
    if str(mask_mode or "").startswith("keep_masked"):
        return (1.0 - m).clamp(0.0, 1.0)
    return m


def continuous_preserve_luma(key_extremeness, base_luma=0.45):
    """Smooth continuous taper for `preserve_luma` (no sharp threshold cliffs).

    Mid-key references (`key_extremeness <= 0.25`) keep `base_luma` so faces/daylight stay balanced;
    high-key white paper or pitch-black voids (`key_extremeness >= 0.60`) taper smoothly to `0.0`.
    """
    t_key = _clamp01((float(key_extremeness) - 0.25) / 0.35)
    return round(_lerp(base_luma, 0.0, t_key), 2)


# ---------------------------------------------------------------------------
# 2. Source Video / Image Analyzer (Pure PyTorch)
# ---------------------------------------------------------------------------

def analyze_source_video(source_video, max_side=832, is_image_task=False):
    """Inspect source video frames `[T, H, W, C]` (or `None`) for dimensions, motion, flat/chroma BG & dark subjects."""
    ms = _snap32(max(256, int(max_side)))
    if source_video is None:
        if is_image_task:
            w = h = _snap32(max(512, min(ms, 1024)))
            return {"has_source": False, "width": w, "height": h, "length": 1,
                    "chroma_bg_frac": 0.0, "flat_tile_frac": 0.0, "active_motion_frac": 0.0,
                    "mean_motion": 0.0, "subj_dark_frac": 0.0, "high_motion": False,
                    "flat_or_chroma_bg": False, "dark_subject": False}
        w = ms
        h = _snap32(round(ms * 9.0 / 16.0))
        return {"has_source": False, "width": w, "height": h, "length": 39,
                "chroma_bg_frac": 0.0, "flat_tile_frac": 0.0, "active_motion_frac": 0.0,
                "mean_motion": 0.0, "subj_dark_frac": 0.0, "high_motion": False,
                "flat_or_chroma_bg": False, "dark_subject": False}

    t_in, h, w, _ = source_video.shape
    scale = min(1.0, float(ms) / max(h, w, 1))
    out_w = _snap32(w * scale)
    out_h = _snap32(h * scale)
    out_len = 1 if is_image_task else snap_h3_length(t_in)

    n_samp = min(int(t_in), 16)
    idx = torch.linspace(0, int(t_in) - 1, n_samp).round().long()
    samp = source_video[idx, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
    sm = F.interpolate(samp.permute(0, 3, 1, 2), size=(128, 128), mode="bilinear", align_corners=False)
    r, g, b = sm[:, 0], sm[:, 1], sm[:, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    green_m = (g > r + 0.08) & (g > b + 0.08) & (g > 0.22)
    blue_m = (b > r + 0.10) & (b > g + 0.08) & (b > 0.22)
    chroma_m = green_m | blue_m
    chroma_bg_frac = float(chroma_m.float().mean().item())

    mid_g = luma[n_samp // 2:n_samp // 2 + 1].unsqueeze(1)
    grad, _ = _sobel_laplacian(mid_g)
    tiles = grad.view(16, 8, 16, 8).mean(dim=(1, 3))
    flat_tile_frac = float((tiles < 0.035).float().mean().item())

    if n_samp >= 2:
        step_span = max(1.0, float(t_in - 1) / float(n_samp - 1))
        diffs = (luma[1:] - luma[:-1]).abs() / math.sqrt(step_span)
        mean_motion = float(diffs.mean().item())
        active_motion_frac = float((diffs > 0.035).float().mean().item())
    else:
        mean_motion = 0.0
        active_motion_frac = 0.0

    non_chroma = ~chroma_m
    if bool(non_chroma.any()):
        subj_dark_frac = float((luma[non_chroma] < 0.22).float().mean().item())
    else:
        subj_dark_frac = float((luma < 0.22).float().mean().item())

    return {
        "has_source": True,
        "src_frames": int(t_in),
        "width": int(out_w),
        "height": int(out_h),
        "length": int(out_len),
        "chroma_bg_frac": round(chroma_bg_frac, 3),
        "flat_tile_frac": round(flat_tile_frac, 3),
        "mean_motion": round(mean_motion, 4),
        "active_motion_frac": round(active_motion_frac, 3),
        "subj_dark_frac": round(subj_dark_frac, 3),
        "high_motion": bool(active_motion_frac >= 0.10 or mean_motion >= 0.018),
        "flat_or_chroma_bg": bool(chroma_bg_frac >= 0.20 or flat_tile_frac >= 0.35),
        "dark_subject": bool(subj_dark_frac >= 0.22),
    }


# ---------------------------------------------------------------------------
# 3. Director Planner: VLM 4-Regime + Continuous Math -> SA + ST + Prompt Plan
# ---------------------------------------------------------------------------

def build_director_plan(
    style_image,
    task="V2V Full Restyle",
    style_strength=0.65,
    source_lock=0.60,
    style_type=STYLE_TYPES[0],
    attention_mode=ATTENTION_MODES[0],
    source_video=None,
    scene_or_subject="",
    style_mask=None,
    style_mask_mode=STYLE_MASK_MODES[0],
    target_mask=None,
    vlm_clip=None,
    max_side=832,
    auto_prep_style=True,
    auto_bg_mask=True,
):
    """Analyze style + source and synthesize complete SA/ST add-on chains, prepped style image, prompt & sizes."""
    ss = _clamp01(style_strength)
    sl = _clamp01(source_lock)
    is_image_task = task.startswith("H3-Image")
    is_v2v = task.startswith("V2V")
    is_i2i = (task == "H3-Image I2I Restyle")
    is_vfx = (task == "V2V VFX Masked Reskin")
    is_relight_task = (task == "V2V Relight & Colour Grade")
    is_stopmo = (task == "V2V Stop-Motion / Animation Craft")

    st_stats = measure_style_physics(style_image)
    src_stats = analyze_source_video(source_video, max_side=max_side, is_image_task=is_image_task)

    # Determine initial VLM caption focus from task (refined after regime is known)
    if st_stats["is_animated"] or is_stopmo:
        vlm_focus = "animation & craft physics"
    elif is_vfx:
        vlm_focus = "surface material only"
    elif is_relight_task:
        vlm_focus = "lighting & colour grade"
    else:
        vlm_focus = "art style & medium"

    # 1. Resolve style regime: manual `style_type` override > single-pass VLM > conservative physics fallback
    user_mask_hide = normalize_style_mask(style_mask, style_mask_mode) if style_mask is not None else None
    vlm_info = None
    auto_caption = ""
    cluttered_bg = False
    tiny_detail = st_stats["fallback_tiny"]

    if vlm_clip is not None:
        vlm_info = auto_st.run_vlm_director_analysis(
            vlm_clip, style_image,
            caption_focus=vlm_focus,
            max_side=512, max_length=192,
            subject_mask=user_mask_hide,
            apply_mask=(user_mask_hide is not None),
            unload_after=True,
            multi_frame=st_stats["is_animated"],
        )
        auto_caption = vlm_info["caption"]
        cluttered_bg = bool(vlm_info["cluttered_bg"])
        tiny_detail = bool(vlm_info["tiny_detail"] or st_stats["fallback_tiny"])

    st_choice = str(style_type or STYLE_TYPES[0]).strip().lower()
    if st_choice in auto_st.DIRECTOR_REGIMES:
        regime = st_choice
        regime_source = "manual override"
    elif is_relight_task:
        regime = "photo_grade"
        regime_source = "task (Relight)"
    elif vlm_info is not None:
        regime = vlm_info["regime"]
        regime_source = "VLM" if vlm_info["parsed_ok"] else "VLM (prose)"
    else:
        regime = st_stats["fallback_regime"]
        regime_source = "physics fallback (no VLM)"

    is_grade = bool(is_relight_task or regime == "photo_grade")
    st_stats["regime"] = regime
    st_stats["regime_source"] = regime_source
    st_stats["cluttered_bg"] = bool(cluttered_bg)
    st_stats["tiny_detail"] = bool(tiny_detail)

    # 2. Style image prep: optional tiny-detail zoom-crop + UNCONDITIONAL resolution cap (<= 768px)
    prepped_style = style_image
    prep_notes = []
    if auto_prep_style and not st_stats["is_animated"]:
        if (tiny_detail and regime == "linework" and style_mask is None
                and max(st_stats["width"], st_stats["height"]) >= 640
                and st_stats["center_border_grad"] >= 1.25):
            cropped, box = auto_crop_dense_detail(prepped_style, crop_frac=0.65)
            if box is not None:
                prepped_style = cropped
                prep_notes.append(f"zoom-crop {box[3]}x{box[2]} @ ({box[1]},{box[0]})")
        capped, new_sz = cap_style_resolution(prepped_style, max_side=STYLE_MAX_SIDE)
        if new_sz is not None:
            prepped_style = capped
            prep_notes.append(f"resized {st_stats['width']}x{st_stats['height']} -> {new_sz[0]}x{new_sz[1]}")
    prep_note = ", ".join(prep_notes) if prep_notes else "none"

    # 3. Resolve style background-exclusion mask (1.0 = hide BG, 0.0 = keep style)
    eff_style_mask = None
    mask_note = "none"
    if user_mask_hide is not None:
        eff_style_mask = user_mask_hide
        mask_note = f"user mask ({style_mask_mode.split()[0]})"
    elif auto_bg_mask and regime == "3d_craft" and cluttered_bg and not is_grade:
        auto_m = estimate_style_bg_mask(prepped_style)
        if auto_m is not None:
            eff_style_mask = auto_m
            bg_pct = float((auto_m > 0.5).float().mean().item()) * 100.0
            mask_note = f"auto bokeh-BG mask ({bg_pct:.0f}% hidden)"

    # 4. Attention engine (StyleID++ PDR vs Untwisting RoPE) & 4-regime parameter table
    amode = str(attention_mode or ATTENTION_MODES[0]).strip().lower()
    if amode.startswith("untwisting"):
        use_pdr = False
        engine_label = "untwisting_rope (forced)"
    elif amode.startswith("pdr"):
        use_pdr = True
        engine_label = "pdr (forced)"
    else:
        use_pdr = (not is_grade) and (regime in ("linework", "3d_craft"))
        engine_label = f"auto -> {'pdr' if use_pdr else 'untwisting_rope'}"

    high_s, high_e = 0.0, 0.10
    low_s, low_e = 1.40, 1.65
    nope_s = 1.15

    if regime == "linework":
        ref_sigma = (0.25 if tiny_detail else 0.30) if use_pdr else (0.28 if tiny_detail else 0.38)
        v_shuf = 0.0
        ref_temp_s, ref_temp_e = 1.15, 1.00
        token_side = 544 if tiny_detail else 512
        preserve_luma = continuous_preserve_luma(st_stats["key_extremeness"], base_luma=0.42)
        if not use_pdr:
            high_s, high_e = (0.15, 0.35) if tiny_detail else (0.10, 0.25)
            low_s, low_e = (1.15, 1.45) if tiny_detail else (1.25, 1.55)
            nope_s = 1.55 if tiny_detail else 1.35
    elif regime == "3d_craft":
        ref_sigma = 0.65 if use_pdr else 0.75
        v_shuf = 0.35
        ref_temp_s, ref_temp_e = 1.25, 1.05
        token_side = 448
        preserve_luma = continuous_preserve_luma(st_stats["key_extremeness"], base_luma=0.55)
        if not use_pdr:
            high_s, high_e = 0.0, 0.05
            low_s, low_e = 1.40, 1.70
            nope_s = 1.10
    elif regime == "photo_grade":
        ref_sigma = 0.60 if use_pdr else 0.75
        v_shuf = 0.0
        ref_temp_s, ref_temp_e = 1.15, 1.00
        token_side = 448
        preserve_luma = continuous_preserve_luma(st_stats["key_extremeness"], base_luma=0.35)
        if not use_pdr:
            high_s, high_e = 0.0, 0.10
            low_s, low_e = 1.40, 1.65
            nope_s = 1.20
    else:  # 2d_art (safe default)
        ref_sigma = 0.48 if use_pdr else 0.70
        v_shuf = 0.08
        ref_temp_s, ref_temp_e = 1.15, 1.00
        token_side = 448
        preserve_luma = continuous_preserve_luma(st_stats["key_extremeness"], base_luma=0.48)
        if not use_pdr:
            high_s, high_e = 0.0, 0.10
            low_s, low_e = 1.40, 1.65
            nope_s = 1.15

    # Clean ACR safety gate: only in PDR mode, never on 3d_craft (avoids broadcasting buds/buttons),
    # never on sparse voids/white paper, flat/chroma BG, or photo grading.
    sparse_canvas = (st_stats["dark_frac"] >= 0.45 or st_stats["bright_frac"] >= 0.80)
    if (not use_pdr or regime in ("3d_craft", "photo_grade") or sparse_canvas
            or tiny_detail or src_stats["flat_or_chroma_bg"] or is_grade):
        acr_enabled = False
        acr_lambda_aff = 0.08
    else:
        acr_enabled = True
        acr_lambda_aff = 0.14
    acr_kappa_q = 48 if is_image_task else 16
    acr_kappa_s = 64 if is_image_task else 32
    acr_blocks = "20-45"

    # Style strength smoothly drives ref_share, Output AdaIN, and Colour Calibration
    if is_grade:
        share_s = round(_lerp(0.08, 0.22, ss), 3)
        share_e = round(_lerp(0.12, 0.28, ss), 3)
        adain_val = round(_lerp(0.10, 0.35, ss), 3)
        color_val = round(_lerp(0.15, 0.45, ss), 3)
    else:
        share_s = round(_lerp(0.10, 0.28, ss), 3)
        share_e = round(_lerp(0.16, 0.38, ss), 3)
        adain_val = round(_lerp(0.10, 0.35, ss), 3)
        color_val = round(_lerp(0.10, 0.35, ss), 3)

    # 5. Source Lock (V2V / I2I)
    if is_v2v or is_i2i:
        if is_grade:
            ref_vid_end = round(_lerp(0.50, 0.80, sl), 3)
            ref_vid_blocks = "20-49"
            cut_vision = False
            pm_s = round(_lerp(0.55, 0.85, sl), 3)
            pm_e = round(_lerp(0.30, 0.60, sl), 3)
            start_pct = round(_lerp(0.08, 0.16, sl), 3)
            sa_blocks = "10-49"
        else:
            ref_vid_end = round(_lerp(0.24, 0.54, sl), 3)
            lock_early = (sl >= 0.52 or src_stats["high_motion"]
                          or (src_stats["dark_subject"] and st_stats["extreme_dark"]))
            ref_vid_blocks = "12-49" if lock_early else ("6-49" if sl >= 0.35 else "0-999")
            sa_blocks = "10-49" if (lock_early and tiny_detail) else ("6-49" if lock_early else "0-999")
            cut_vision = True
            pm_s = 0.0 if is_i2i else round(_lerp(0.35, 0.78, sl), 3)
            pm_e = -1.0 if is_i2i else round(_lerp(0.10, 0.38, sl), 3)
            start_pct = round(_lerp(0.05, 0.14, sl), 3)
            if tiny_detail and st_stats["extreme_dark"] and sl >= 0.50:
                share_s = round(min(share_s, 0.16), 3)
    else:
        ref_vid_end = 1.0
        ref_vid_blocks = "0-999"
        sa_blocks = "0-999"
        cut_vision = False
        pm_s, pm_e = 0.0, -1.0
        start_pct = 0.05

    # 6. Style Tokens Routing
    if is_v2v or is_i2i:
        st_merge = "probe text"
        st_placement = "after prompt"
    else:
        st_merge = "image tokens + probe text"
        st_placement = "before prompt"

    # 7. Auto Prompt Assembly (targeted safeguards only where genuinely needed)
    extra_notes = []
    if regime == "linework" and st_stats["extreme_dark"]:
        extra_notes.append(
            "Build every subject, silhouette, shadow, and perspective plane exclusively from crisp high-contrast "
            "curved linework or fine typography on a pure pitch-black void with zero solid photographic fills."
        )
        if src_stats["dark_subject"]:
            extra_notes.append(
                "Trace all dark vehicles, clothing, and background silhouettes clearly in bright white contour lines "
                "or typography so they remain legible against the black void."
            )
    elif st_stats["extreme_dark"] and not is_grade:
        extra_notes.append(
            "Set the entire scene against a deep pitch-black dark void with glowing luminous rim highlights "
            "matching the reference palette."
        )
    elif regime == "3d_craft" and not is_grade and not is_vfx:
        extra_notes.append(
            "Render every person's face, hair, skin, hands, clothing, and background completely in the handcrafted "
            "tactile physical material of the reference, never realistic human skin."
        )
    if src_stats["chroma_bg_frac"] >= 0.20 and target_mask is None and not is_grade and not is_vfx:
        if not any(w in (scene_or_subject or "").lower() for w in ("sky", "background", "backdrop", "void", "studio")):
            if st_stats["extreme_dark"]:
                extra_notes.append("Keep the background a clean pure pitch-black void.")
            else:
                extra_notes.append("Keep the background clean, simple, and free of unrelated props or bokeh clutter.")

    prompt_mode = "V2V Relight & Colour Grade" if (is_v2v and is_grade and not is_vfx) else (
        task if task in pr.PROMPT_MODES else "V2V Full Restyle"
    )
    auto_prompt = pr.build_h3_prompt(
        mode=prompt_mode,
        scene_or_subject=scene_or_subject or "",
        extra_instructions=" ".join(extra_notes),
        style_caption="",
        enforce_no_photo=(not is_grade and not is_vfx),
    )

    # 8. Assemble SA and ST add-on payloads (with soft_keys + H3-Image Head Profile guard)
    sa_cfg = {
        "share_mode": "fixed",
        "ref_share_start": share_s,
        "ref_share_end": share_e,
        "high_scale_start": high_s,
        "high_scale_end": high_e,
        "low_scale_start": low_s,
        "low_scale_end": low_e,
        "nope_scale": nope_s,
        "ref_sigma_scale": ref_sigma,
        "blocks": sa_blocks,
        "start_percent": start_pct,
        "end_percent": 0.65 if is_image_task else 1.0,
        "pdr_no_rope": use_pdr,
        "acr_enabled": acr_enabled,
        "acr_kappa_q": acr_kappa_q,
        "acr_kappa_s": acr_kappa_s,
        "acr_lambda_self": 0.22,
        "acr_lambda_aff": acr_lambda_aff,
        "acr_blocks": acr_blocks,
        "acr_end_percent": 1.0,
        "acr_temporal_neighbors": (not is_image_task),
        "acr_head_chunk": 8,
        "v_shuffle": v_shuf,
        "v_shuffle_end": 0.60,
        "ref_temp_start": ref_temp_s,
        "ref_temp_end": ref_temp_e,
        "subject_mask_bias": -10000.0,
        "output_adain": adain_val,
        "output_adain_schedule": "triangle" if is_image_task else "late",
        "output_adain_scope": "whole_clip" if is_image_task else "spatial_only",
        "output_adain_blocks": "40-49" if is_image_task else "35-49",
        "output_adain_mode": "full",
        "color_calibration": round(color_val * 0.6, 3) if is_image_task else color_val,
        "color_calibration_schedule": "triangle" if is_image_task else "late",
        "preserve_luma": preserve_luma,
        "ref_video_end_percent": ref_vid_end,
        "ref_video_fade": 0.10 if ref_vid_end < 1.0 else 0.0,
        "ref_video_blocks": ref_vid_blocks,
        "preserve_motion": pm_s,
        "preserve_motion_end": pm_e,
        "cut_ref_images": is_i2i,
        "cut_ref_video_vision": cut_vision,
    }
    sa_obj = {}
    if eff_style_mask is not None:
        sa_obj["subject_mask"] = eff_style_mask
    if target_mask is not None:
        sa_obj["target_mask"] = target_mask
        sa_cfg.update({
            "target_mask_invert": False,
            "target_mask_feather": 0.08,
            "target_mask_outside_scale": 0.0,
            "target_mask_lock_bg": True,
        })
    if st_stats["is_animated"] and not is_image_task:
        sa_cfg.update({
            "animated_ref_mode": "cycle",
            "animated_ref_speed": 1.0,
            "animated_ref_offset": 0,
            "max_ref_frames": min(16, st_stats["n_frames"]),
        })

    # Head Profile auto-attach: prefer model_kind-matched profile; H3-Image shares the 50-block H3 backbone so
    # h3_probe_avg.json cleanly gates <Picture 1> subject heads when no dedicated H3-Image profile is saved yet.
    head_note = "off"
    if not is_v2v and not is_i2i:
        if is_image_task:
            img_prof = hp.find_profile_for_kind("image")
            use_prof = img_prof or hp.find_profile_for_kind("video") or "h3_probe_avg.json"
            sa_obj["head"] = {
                "polarity": "style (keep style, drop subject)",
                "profile": use_prof,
                "path": "",
                "pic_mode": "content_heads",
                "pic_keep_frac": 0.60,
                "stream_mode": "off",
                "stream_strength": 1.0,
                "stream_keep_frac": 0.65,
                "preserve_share": False,
                "max_mult": 1.5,
            }
            head_note = f"{use_prof} ({'image' if img_prof else 'shared H3 backbone'})"
        else:
            vid_prof = hp.find_profile_for_kind("video") or "h3_probe_avg.json"
            sa_obj["head"] = {
                "polarity": "style (keep style, drop subject)",
                "profile": vid_prof,
                "path": "",
                "pic_mode": "content_heads",
                "pic_keep_frac": 0.60,
                "stream_mode": "off",
                "stream_strength": 1.0,
                "stream_keep_frac": 0.65,
                "preserve_share": False,
                "max_mult": 1.5,
            }
            head_note = f"{vid_prof} (video)"

    st_cfg = {
        "auto_merge": st_merge,
        "auto_placement": st_placement,
        "auto_token_side": token_side,
        "auto_focus": vlm_focus,
    }
    if auto_caption:
        st_cfg["auto_style_kind"] = "vlm_caption"
        st_cfg["auto_caption"] = auto_caption
        st_cfg["auto_merge_mode"] = "keep node merge"
    elif regime == "linework" and st_stats["extreme_dark"]:
        st_cfg["auto_probe_text"] = (
            "Typographic calligram concrete-poetry illustration on a pure pitch-black void. Every person, object, "
            "contour, shadow, and perspective plane is built exclusively from dense curving lines of crisp small "
            "sans-serif text in bright white highlights and dim muted-grey shadows, with zero solid photographic fills."
        )
    st_obj = {}
    if eff_style_mask is not None:
        st_obj["subject_mask"] = eff_style_mask
        st_cfg["subject_mask_strength"] = 0.90

    sa_addons = {
        "cfg": sa_cfg,
        "obj": sa_obj,
        "names": ["Auto Style Director"],
        "soft_keys": set(DIRECTOR_SOFT_KEYS),
    }
    st_addons = {"cfg": st_cfg, "obj": st_obj, "names": ["Auto Style Director"]}

    # 9. Readable diagnostic summary
    lines = [
        f"=== AshMoTV H3 Auto Style Director ===",
        f"Task: {task} | style_strength={ss:.2f} | source_lock={sl:.2f} | engine: {engine_label}",
        f"Style regime: {regime} (via {regime_source}; cluttered_bg={cluttered_bg}, tiny_detail={tiny_detail})",
        f"Style physics: {st_stats['width']}x{st_stats['height']} ({st_stats['n_frames']}f), "
        f"med_luma={st_stats['median_luma']:.2f}, dark={st_stats['dark_frac']:.0%}, "
        f"bright={st_stats['bright_frac']:.0%}, key_ext={st_stats['key_extremeness']:.2f}",
        f"Style prep: {prep_note} | bg_mask={mask_note}",
        f"Source video: {'present' if src_stats['has_source'] else 'none'} -> "
        f"{src_stats['width']}x{src_stats['height']}, {src_stats['length']}f "
        f"(motion={src_stats['active_motion_frac']:.2f}{'[HIGH]' if src_stats['high_motion'] else ''}, "
        f"chroma_bg={src_stats['chroma_bg_frac']:.0%}, flat_tiles={src_stats['flat_tile_frac']:.0%}, "
        f"dark_subj={src_stats['subj_dark_frac']:.0%})",
        f"Chosen SA: PDR={use_pdr}, ACR={acr_enabled}(aff={acr_lambda_aff}), share={share_s}->{share_e}, "
        f"sigma={ref_sigma}, blocks={sa_blocks}, window={start_pct}->{sa_cfg['end_percent']}, v_shuf={v_shuf}, temp={ref_temp_s}->{ref_temp_e}, "
        f"head_profile={head_note}"
        + (f", RoPE(hi={high_s}->{high_e}, lo={low_s}->{low_e}, nope={nope_s})" if not use_pdr else ""),
        f"Chosen V2V/Colour: ref_vid_end={ref_vid_end} (blocks={ref_vid_blocks}, vision_cut={cut_vision}), "
        f"pm={pm_s}->{pm_e}, adain={adain_val}, color={color_val}, preserve_luma={preserve_luma}",
        f"Chosen ST: merge='{st_merge}', placement='{st_placement}', token_side={token_side}, "
        f"focus='{vlm_focus}', vlm={'active' if auto_caption else 'off (connect vlm_clip for zero-shot style classification)'}",
        f"Tip: Editing start_percent, ref_share, ref_sigma_scale, or blocks on AshMoTV H3 Shared Attention overrides Director defaults.",
    ]
    report = "\n".join(lines)
    logging.info(f"{LOG_PREFIX}\n{report}")

    return {
        "sa_addons": sa_addons,
        "st_addons": st_addons,
        "style_image": prepped_style,
        "prompt": auto_prompt,
        "width": int(src_stats["width"]),
        "height": int(src_stats["height"]),
        "length": int(src_stats["length"]),
        "report": report,
        "style_stats": st_stats,
        "source_stats": src_stats,
    }
