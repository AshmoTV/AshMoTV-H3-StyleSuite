"""Two-stream shared attention for MiniMax H3 Video & Image (AshMoTV-H3-StyleSuite — StyleID++ PDR + ACR).

v0.24 upgrades over v0.23:
- Target Mask (VFX Masked Material / Style Replacement):
  * Per-frame or single-frame `target_mask` mapped onto exact `(T, H, W)` video tokens with optional
    `invert`, `feather`, `outside_scale`, and `lock_bg` (cuts `<Video 1>` / `<Picture 1>` ONLY inside
    the mask while keeping unmasked background locked 100% to source footage).
  * Masked Output AdaIN & masked Colour Calibration so unmasked regions never shift tone or hue.
- Multi-Frame Animated Reference Stream:
  * `ref_latent` accepts multi-frame video latents (`T_ref >= 1`), banked in one forward pass and
    mapped per target frame via `cycle`, `pingpong`, `stretch`, or `jitter` at exact 1x SDPA cost.
- Anti-Reference / Negative Style Repulsion:
  * Supports `single_pass_fast` (norm-preserving per-block attention repulsion, ~2% overhead) and
    `two_pass_cfg` (full repulsive CFG pass until `anti_ref_end_percent`).
- `preserve_luma` on Output AdaIN & Colour Calibration:
  * Prevents dark or high-contrast style references from crushing faces black or darkening daylight.
- MiniMax-H3-Image full compatibility:
  * Safe 2D `(H, W)` / 3D `(T, H, W)` `position_ids` handling everywhere (`_spatial_hw`), 4D/5D latent
    normalization in `ensure_bank()`, `cut_ref_images` for I2I late-step `<Picture 1>` release, and
    H3-Image support in `run_h3_head_probe()`.
- Speed & cleanup:
  * Removed `strip_sparse_in_shared` and its hidden call inside `_native_cut` (eliminates the 4->40 min
    fallback off `comfy kitchen attention`), removed `Source RF-Inversion`, and fixed `GATE` in bias mode.
"""

from __future__ import annotations

import bisect
import logging
import math
import os
import time

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.quant_ops
from comfy.ldm.modules.attention import optimized_attention

LOG_PREFIX = "[AshMoTV-H3-StyleSuite | Shared Attention]"

TIME_MODES = ("every_frame", "first_frame")
APPLY_TO = ("cond_and_uncond", "cond_only")
SHARE_MODES = ("bias", "fixed")
INVERSION_MODES = ("off", "flowturbo_pc", "euler", "rf_gamma", "rf_gamma_rk2", "rf_solver_2", "endpoint_heun",
                   "fireflow")
OUTPUT_ADAIN_SCHEDULES = ("late", "triangle", "constant")
OUTPUT_ADAIN_SCOPES = ("spatial_only", "whole_clip", "per_frame")
OUTPUT_ADAIN_MODES = ("full", "mean_only", "gated")
NVQG_LEAKS = ("head_contrast", "freq_contrast", "high_share", "query_swap")
ORTHO_MODES = ("anti_only", "full_ortho")
COMPOSER_SHARES = ("joint", "fixed_hotspot")
ANIMATED_REF_MODES = ("cycle", "pingpong", "stretch", "jitter")
ANTI_REF_MODES = ("single_pass_fast", "two_pass_cfg")
REF_AUDIO_T = 2
DEBUG_BLOCKS = (0, 6, 12, 18, 24, 30, 36, 42, 49)
MIN_REF_SIGMA = 0.001
MAX_REF_SIGMA = 0.999
MAX_PER_HEAD_SHARE = 0.45
GATE_MASK_BIAS = -10000.0


@dataclass
class SharedConfig:
    high_scale_start: float = 1.0
    high_scale_end: float = 1.0
    low_scale_start: float = 1.0
    low_scale_end: float = 1.0
    beta: float = 2.0
    time_scale: float = 1.0
    nope_scale: float = 1.0
    time_mode: str = "every_frame"
    blocks: frozenset[int] | None = None
    start_percent: float = 0.0
    end_percent: float = 1.0
    apply_to: str = "cond_and_uncond"
    ref_seed: int = 0
    debug: bool = False
    ref_bias: float = 0.0
    ref_sigma_scale: float = 1.0
    share_mode: str = "bias"
    ref_share_start: float = 0.5
    ref_share_end: float = 0.5
    guidance: float = 1.0
    picture_blocks: frozenset[int] | None = None
    picture_text_blocks: frozenset[int] | None = None
    ref_inversion: str = "off"
    inversion_gamma: float = 0.5
    output_adain: float = 0.0
    output_adain_schedule: str = "late"
    output_adain_scope: str = "spatial_only"
    output_adain_blocks: frozenset[int] | None = None
    ref_share_curve: tuple | None = None
    ref_share_points: tuple | None = None
    output_adain_mode: str = "full"
    color_calibration: float = 0.0
    color_calibration_schedule: str = "late"
    preserve_luma: float = 0.0
    nvqg: float = 0.0
    nvqg_leak: str = "head_contrast"
    nvqg_share: float = 0.7
    # anti-leak controls
    nvqg_end_percent: float = 0.5
    nvqg_high_scale: float = 1.2
    nvqg_nope_scale: float = 1.5
    v_shuffle: float = 0.0
    v_shuffle_end: float = 0.6
    ref_temp_start: float = 1.0
    ref_temp_end: float = 1.0
    nope_scale_points: tuple | None = None
    time_scale_points: tuple | None = None
    picture_gate_end_percent: float = 1.0
    picture_gate_bias: float = -10000.0
    subject_mask_bias: float = -10000.0
    inversion_steps: int = 0
    head_pic_gate_text: bool = True
    # velocity guidance (experimental)
    ortho_strength: float = 0.0
    ortho_mode: str = "anti_only"
    ortho_end_percent: float = 0.45
    band_mid_start: float = 1.0
    band_low_gain: float = 1.0
    band_high_gain: float = 1.0
    band_end_percent: float = 0.50
    band_low_cut: float = 0.08
    band_high_cut: float = 0.40
    vel_guidance_strip_picture: bool = True
    # head profile & StyleComposer (experimental)
    head_max_share: float = 0.45
    composer: bool = False
    composer_key_adain: float = 1.0
    composer_cap_early: float = 0.25
    composer_cap_mid: float = 0.50
    composer_cap_late: float = 1.0
    composer_mid_at: float = 0.43
    composer_late_at: float = 0.71
    composer_share: str = "joint"
    composer_hot_ratio: float = 2.0
    composer_hot_floor: float = 0.0
    # V2V / I2I restyle controls
    preserve_motion: float = 0.0
    preserve_motion_end: float = -1.0
    ref_video_end_percent: float = 1.0
    ref_video_fade: float = 0.0
    ref_video_blocks: frozenset[int] | None = None
    cut_ref_images: bool = False
    cut_ref_video_vision: bool = True
    # v0.24 Target Mask (VFX masked material / style replacement)
    target_mask_invert: bool = False
    target_mask_feather: float = 0.0
    target_mask_outside_scale: float = 0.0
    target_mask_lock_bg: bool = True
    # v0.24 Multi-Frame Animated Reference
    animated_ref_mode: str = "cycle"
    animated_ref_speed: float = 1.0
    animated_ref_offset: int = 0
    # v0.24 Anti-Reference / Negative Style Repulsion
    anti_ref_strength: float = 0.0
    anti_ref_mode: str = "single_pass_fast"
    anti_ref_end_percent: float = 0.7
    # v0.26 StyleID++: Position-Decoupled Retrieval (PDR) & Affinity-Coherent Refinement (ACR)
    pdr_no_rope: bool = False
    acr_enabled: bool = False
    acr_kappa_q: int = 16
    acr_kappa_s: int = 32
    acr_lambda_self: float = 0.20
    acr_lambda_aff: float = 0.20
    acr_blocks: frozenset[int] | None = None
    acr_end_percent: float = 1.0
    acr_temporal_neighbors: bool = True
    acr_head_chunk: int = 8


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def lerp(a, b, t):
    return a + (b - a) * t


def _spatial_hw(pos_ids):
    """Extract 2D (H, W) coordinates from either 3D (T, H, W) or 2D (H, W) H3 position_ids."""
    if pos_ids.ndim >= 2 and pos_ids.shape[1] >= 3:
        return pos_ids[:, 1:3]
    return pos_ids


def adain_ramp(schedule, progress):
    if schedule == "constant":
        return 1.0
    p = min(max(float(progress), 0.0), 1.0)
    if schedule == "late":
        return max(0.0, 2.0 * p - 1.0)
    return max(0.0, 1.0 - abs(2.0 * p - 1.0))


def channel_stats(x, weights=None):
    xf = x.float()
    if weights is None:
        return xf.mean(dim=0), xf.var(dim=0, unbiased=False)
    w = weights.to(device=xf.device, dtype=torch.float32).clamp_min(0.0)
    total = float(w.sum().item())
    if total <= 1e-6:
        return xf.mean(dim=0), xf.var(dim=0, unbiased=False)
    w = (w / total).unsqueeze(1)
    mean = (xf * w).sum(dim=0)
    var = ((xf - mean) ** 2 * w).sum(dim=0)
    return mean, var


def mix_channel_stats(parts):
    total = sum(w for _, _, w in parts)
    mean = sum(m * w for m, _, w in parts) / total
    second = sum((v + m * m) * w for m, v, w in parts) / total
    return mean, (second - mean * mean).clamp_min(0.0)


def _var_gate(var_r, eps=1e-6):
    vr = var_r.float()
    ref_hi = torch.quantile(vr, 0.95).clamp_min(eps) if vr.numel() >= 8 else vr.max().clamp_min(eps)
    return (vr / ref_hi).clamp(0.0, 1.0)


def _apply_luma_preserve_rows(orig_f, styled_f, preserve_luma, eps=1e-6):
    """Keep per-token RMS energy (brightness/exposure balance) while transferring channel style."""
    pl = min(max(float(preserve_luma), 0.0), 1.0)
    if pl <= 0.0:
        return styled_f
    orig_n = orig_f.norm(dim=-1, keepdim=True).clamp_min(eps)
    sty_n = styled_f.norm(dim=-1, keepdim=True).clamp_min(eps)
    normed = styled_f * (orig_n / sty_n)
    return torch.lerp(styled_f, normed, pl)


def adain_rows(x, mean_r, var_r, strength, eps=1e-6, mode="full", weights=None, preserve_luma=0.0):
    xf = x.float()
    if weights is not None:
        w_vec = weights.to(device=xf.device, dtype=torch.float32).clamp(0.0, 1.0)
        x_mean, x_var = channel_stats(xf, weights=w_vec)
        blend_w = (float(strength) * w_vec).unsqueeze(1)
    else:
        x_mean = xf.mean(dim=0)
        x_var = xf.var(dim=0, unbiased=False)
        blend_w = float(strength)
    if mode == "mean_only":
        styled = xf - x_mean + mean_r
    else:
        styled = (xf - x_mean) * torch.rsqrt(x_var + eps) * torch.sqrt(var_r + eps) + mean_r
    styled = _apply_luma_preserve_rows(xf, styled, preserve_luma, eps=eps)
    if mode == "gated":
        gate = _var_gate(var_r, eps).unsqueeze(0)
        return torch.lerp(xf, styled, (blend_w * gate).to(xf.dtype)).to(x.dtype)
    return torch.lerp(xf, styled, blend_w).to(x.dtype)


def adain_spatial_only(video_rows, n_frames, mean_r, var_r, strength, eps=1e-6, mode="full",
                       weights=None, preserve_luma=0.0):
    xf = video_rows.float()
    total_rows, c = xf.shape
    if n_frames <= 1 or total_rows % n_frames != 0:
        return adain_rows(video_rows, mean_r, var_r, strength, eps=eps, mode=mode,
                          weights=weights, preserve_luma=preserve_luma)
    hw = total_rows // n_frames
    x3 = xf.view(n_frames, hw, c)
    if weights is not None:
        w3 = weights.to(device=xf.device, dtype=torch.float32).clamp(0.0, 1.0).view(n_frames, hw, 1)
        f_sum = w3.sum(dim=1, keepdim=True)
        w_norm = torch.where(f_sum > 1e-6, w3 / f_sum.clamp_min(1e-6), torch.full_like(w3, 1.0 / hw))
        frame_mean = (x3 * w_norm).sum(dim=1, keepdim=True)
        tot_w = w3.sum().clamp_min(1e-6)
        clip_mean = (x3 * (w3 / tot_w)).sum(dim=(0, 1), keepdim=True)
        blend_w = float(strength) * w3
    else:
        frame_mean = x3.mean(dim=1, keepdim=True)
        clip_mean = frame_mean.mean(dim=0, keepdim=True)
        w3 = None
        blend_w = float(strength)
    temporal_delta = frame_mean - clip_mean
    spatial = x3 - frame_mean

    mr = mean_r.float().view(1, 1, c)
    vr = var_r.float().view(1, 1, c)
    if mode == "mean_only":
        styled = spatial + temporal_delta + mr
    else:
        if w3 is not None and float(w3.sum().item()) > 1e-6:
            spatial_var = ((spatial * spatial) * (w3 / w3.sum().clamp_min(1e-6))).sum(dim=(0, 1), keepdim=True)
        else:
            spatial_var = (spatial * spatial).mean(dim=(0, 1), keepdim=True)
        scale = torch.rsqrt(spatial_var + eps) * torch.sqrt(vr + eps)
        styled = spatial * scale + temporal_delta + mr
    styled = _apply_luma_preserve_rows(x3, styled, preserve_luma, eps=eps)
    if mode == "gated":
        gate = _var_gate(var_r, eps).view(1, 1, c)
        out = torch.lerp(x3, styled, blend_w * gate)
    else:
        out = torch.lerp(x3, styled, blend_w)
    return out.reshape(total_rows, c).to(video_rows.dtype)


def parse_share_points(text):
    text = (text or "").strip()
    if not text:
        return None
    points = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"{LOG_PREFIX} ref_share_points: '{part}' is not progress:share")
        p, v = part.split(":", 1)
        points.append((min(max(float(p), 0.0), 1.0), float(v)))
    if not points:
        return None
    return tuple(sorted(points))


def parse_curve_points(text, name="points"):
    text = (text or "").strip()
    if not text:
        return None
    points = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            p, v = part.split(":", 1)
            points.append((min(max(float(p), 0.0), 1.0), float(v)))
        else:
            try:
                points.append((0.0, float(part)))
            except ValueError:
                raise ValueError(f"{LOG_PREFIX} {name}: '{part}' is not progress:value or a number")
    if not points:
        return None
    return tuple(sorted(points))


def curve_values(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.flatten().tolist()
    if isinstance(value, (int, float)):
        value = [value]
    try:
        values = tuple(float(v) for v in value)
    except TypeError:
        raise ValueError(f"{LOG_PREFIX} ref_share_curve must be a list of numbers, got {type(value).__name__}")
    return values or None


def _piecewise(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x) - 1
    t = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0.0
    return ys[i] + (ys[i + 1] - ys[i]) * t


def curve_or_const(points, default_value, progress):
    if not points:
        return float(default_value)
    p = min(max(float(progress), 0.0), 1.0)
    return float(_piecewise([q for q, _ in points], [v for _, v in points], p))


def share_at(cfg, progress):
    p = min(max(float(progress), 0.0), 1.0)
    if cfg.ref_share_curve:
        ys = list(cfg.ref_share_curve)
        xs = [i / (len(ys) - 1) for i in range(len(ys))] if len(ys) > 1 else [0.0]
        value = _piecewise(xs, ys, p)
    elif cfg.ref_share_points:
        value = _piecewise([q for q, _ in cfg.ref_share_points], [v for _, v in cfg.ref_share_points], p)
    else:
        value = lerp(float(cfg.ref_share_start), float(cfg.ref_share_end), p)
    return min(max(float(value), 0.0), 1.0)


def ref_temp_at(cfg, progress, leak=None):
    if leak in ("freq_contrast", "head_contrast"):
        return 1.0
    p = min(max(float(progress), 0.0), 1.0)
    return max(lerp(float(cfg.ref_temp_start), float(cfg.ref_temp_end), p), 1e-4)


def v_shuffle_strength(cfg, progress, leak=None):
    if leak is not None:
        return 0.0
    s = min(max(float(cfg.v_shuffle), 0.0), 1.0)
    if s <= 0.0:
        return 0.0
    end = min(max(float(cfg.v_shuffle_end), 0.0), 1.0)
    if end >= 0.999:
        return s
    if end <= 0.0:
        return 0.0
    p = min(max(float(progress), 0.0), 1.0)
    return s * max(0.0, 1.0 - p / end)


def make_derangement(n, seed):
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    gen = torch.Generator("cpu").manual_seed(int(seed))
    p = torch.randperm(n, generator=gen)
    for i in range(n):
        if int(p[i]) == i:
            j = (i + 1) % n
            tmp = int(p[i])
            p[i] = p[j]
            p[j] = tmp
    return p


def v_shuffle_apply(v, perm, strength):
    s = min(max(float(strength), 0.0), 1.0)
    if s <= 0.0 or v.shape[0] < 2:
        return v
    if s >= 0.999:
        return v[perm]
    vf = v.float()
    mu = vf.mean(dim=0, keepdim=True)
    vc = vf - mu
    norm = math.sqrt((1.0 - s) * (1.0 - s) + s * s)
    out = mu + ((1.0 - s) * vc + s * vc[perm]) / norm
    return out.to(v.dtype)



def map_mask_to_ref_rows(mask_2d, ref_hw):
    if mask_2d is None or ref_hw is None or ref_hw.numel() == 0:
        return None
    hw = _spatial_hw(ref_hw)
    h_vals = torch.unique(hw[:, 0], sorted=True)
    w_vals = torch.unique(hw[:, 1], sorted=True)
    nh, nw = int(h_vals.numel()), int(w_vals.numel())
    if nh <= 0 or nw <= 0:
        return None
    pooled = F.adaptive_avg_pool2d(mask_2d.float(), (nh, nw))[0, 0]
    hi = torch.bucketize(hw[:, 0].contiguous(), h_vals).clamp(0, nh - 1)
    wi = torch.bucketize(hw[:, 1].contiguous(), w_vals).clamp(0, nw - 1)
    return pooled[hi, wi].clamp(0.0, 1.0)


def _normalize_target_mask_3d(target_mask):
    """Normalize any ComfyUI MASK ([H, W], [T, H, W], or [T, 1, H, W]) -> [T, 1, H, W] float32 CPU in [0, 1]."""
    if target_mask is None:
        return None
    m = target_mask.detach().cpu().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 4:
        m = m[:, :1]
    else:
        raise ValueError(f"{LOG_PREFIX} expected 2D/3D/4D target_mask, got {tuple(target_mask.shape)}")
    return m.clamp(0.0, 1.0)


def _resample_target_mask_thw(target_mask, n_frames, nh, nw, invert=False, feather=0.0, outside_scale=0.0):
    """Resample target_mask -> [n_frames, nh, nw] float32 CPU in [0, 1], with temporal align + feather + outside_scale."""
    m = _normalize_target_mask_3d(target_mask)
    if m is None:
        return None
    # Spatial resample per frame
    m_sp = F.adaptive_avg_pool2d(m, (max(1, int(nh)), max(1, int(nw))))[:, 0]   # [T_in, nh, nw]
    # Temporal resample to n_frames
    t_in = int(m_sp.shape[0])
    nf = max(1, int(n_frames))
    if t_in == 1 and nf > 1:
        m_thw = m_sp.expand(nf, -1, -1).contiguous()
    elif t_in != nf:
        # Interpolate along time dimension [1, nh*nw, T_in] -> [1, nh*nw, nf]
        flat = m_sp.reshape(t_in, -1).transpose(0, 1).unsqueeze(0)
        mode = "linear" if t_in >= 2 else "nearest"
        kw = {"align_corners": True} if mode == "linear" else {}
        m_thw = F.interpolate(flat, size=nf, mode=mode, **kw)[0].transpose(0, 1).reshape(nf, nh, nw)
    else:
        m_thw = m_sp
    if invert:
        m_thw = 1.0 - m_thw
    f_val = float(feather)
    if f_val > 0.0 and nh > 1 and nw > 1:
        rad = max(1, int(round(f_val * min(nh, nw) * 0.25)))
        k = 2 * rad + 1
        x = m_thw.unsqueeze(1)
        x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
        m_thw = F.avg_pool2d(x, kernel_size=k, stride=1)[:, 0]
    m_thw = m_thw.clamp(0.0, 1.0)
    os_val = min(max(float(outside_scale), 0.0), 1.0)
    if os_val > 0.0:
        m_thw = os_val + (1.0 - os_val) * m_thw
    return m_thw.clamp(0.0, 1.0)


def map_target_mask_to_video_rows(target_mask, layout, va, vb, invert=False, feather=0.0, outside_scale=0.0):
    """Map single-frame or video `target_mask` onto the packed video token span `[va:vb]` -> [vb-va] float32 CPU."""
    if target_mask is None or layout is None or vb <= va:
        return None
    pos = layout.position_ids[va:vb].cpu()
    hw = _spatial_hw(pos)
    h_vals = torch.unique(hw[:, 0], sorted=True)
    w_vals = torch.unique(hw[:, 1], sorted=True)
    nh, nw = int(h_vals.numel()), int(w_vals.numel())
    if nh <= 0 or nw <= 0:
        return None
    if pos.ndim >= 2 and pos.shape[1] >= 3:
        t_vals = torch.unique(pos[:, 0], sorted=True)
        nt = int(t_vals.numel())
        ti = torch.bucketize(pos[:, 0].contiguous(), t_vals).clamp(0, nt - 1)
    else:
        nt = 1
        ti = torch.zeros(vb - va, dtype=torch.long)
    hi = torch.bucketize(hw[:, 0].contiguous(), h_vals).clamp(0, nh - 1)
    wi = torch.bucketize(hw[:, 1].contiguous(), w_vals).clamp(0, nw - 1)
    grid = _resample_target_mask_thw(target_mask, nt, nh, nw, invert=invert, feather=feather,
                                     outside_scale=outside_scale)
    return grid[ti, hi, wi].clamp(0.0, 1.0)


def map_ref_frame_index(target_f, n_target_frames, n_ref_frames, mode="cycle", speed=1.0, offset=0, seed=0):
    """Map target frame index `target_f` onto a reference clip frame index in `0..n_ref_frames-1`."""
    nr = int(n_ref_frames)
    if nr <= 1:
        return 0
    sp = max(0.0, float(speed))
    off = int(offset)
    if mode == "cycle":
        return int(round(target_f * sp) + off) % nr
    if mode == "pingpong":
        period = max(1, 2 * (nr - 1))
        pos = int(round(target_f * sp) + off) % period
        return pos if pos < nr else period - pos
    if mode == "stretch":
        if n_target_frames <= 1:
            return off % nr
        frac = (target_f / float(n_target_frames - 1)) * sp
        return min(nr - 1, max(0, int(round(frac * (nr - 1))) + off) % nr if off else int(round(min(frac, 1.0) * (nr - 1))))
    if mode == "jitter":
        # Deterministic pseudo-random index without immediate repeats when nr >= 2
        idx = (int(target_f) * 2654435761 + int(seed) * 40503 + off * 17) & 0x7FFFFFFF
        pick = idx % nr
        if target_f > 0 and nr >= 2:
            prev_idx = ((int(target_f - 1) * 2654435761 + int(seed) * 40503 + off * 17) & 0x7FFFFFFF) % nr
            if pick == prev_idx:
                pick = (pick + 1) % nr
        return pick
    raise ValueError(f"{LOG_PREFIX} unknown animated_ref_mode {mode!r}")


def color_calibrate(video, ref, strength, eps=1e-6, ref_mask=None, target_mask=None,
                    target_mask_invert=False, target_mask_feather=0.0, target_mask_outside_scale=0.0,
                    preserve_luma=0.0):
    vf = video.float()
    dims = [d for d in range(vf.ndim) if d != 1]
    rf = ref.to(device=vf.device, dtype=torch.float32)
    shape = [1, -1] + [1] * (vf.ndim - 2)

    m_lat = None
    if target_mask is not None and vf.ndim in (4, 5):
        nt = int(vf.shape[2]) if vf.ndim == 5 else 1
        nh, nw = int(vf.shape[-2]), int(vf.shape[-1])
        m_thw = _resample_target_mask_thw(
            target_mask, nt, nh, nw,
            invert=target_mask_invert, feather=target_mask_feather, outside_scale=target_mask_outside_scale,
        ).to(device=vf.device, dtype=torch.float32)
        m_lat = m_thw.view(1, 1, nt, nh, nw) if vf.ndim == 5 else m_thw.view(1, 1, nh, nw)

    if m_lat is not None and float(m_lat.sum().item()) > 1e-6:
        w_v = m_lat / m_lat.sum().clamp_min(1e-6)
        v_mean = (vf * w_v).sum(dim=dims).view(shape)
        v_var = ((vf - v_mean) ** 2 * w_v).sum(dim=dims).view(shape)
    else:
        v_mean, v_var = vf.mean(dim=dims).view(shape), vf.var(dim=dims, unbiased=False).view(shape)

    rf = _align_latent_ndim(rf, vf.ndim)
    r_dims = [d for d in range(rf.ndim) if d != 1]
    if ref_mask is not None and rf.ndim in (4, 5):
        keep = (1.0 - F.adaptive_avg_pool2d(ref_mask.to(device=vf.device, dtype=torch.float32),
                                            (rf.shape[-2], rf.shape[-1]))).clamp(0.0, 1.0)
        total = float(keep.sum().item()) * (int(rf.shape[2]) if rf.ndim == 5 else 1)
        if total > 1e-6:
            w = (keep / total).unsqueeze(2) if rf.ndim == 5 else (keep / total)
            r_mean_rf = (rf * w).sum(dim=r_dims, keepdim=True)
            r_mean = r_mean_rf.view(shape)
            r_var = ((rf - r_mean_rf) ** 2 * w).sum(dim=r_dims).view(shape)
        else:
            r_mean, r_var = rf.mean(dim=r_dims).view(shape), rf.var(dim=r_dims, unbiased=False).view(shape)
    else:
        r_mean, r_var = rf.mean(dim=r_dims).view(shape), rf.var(dim=r_dims, unbiased=False).view(shape)

    styled = (vf - v_mean) * torch.rsqrt(v_var + eps) * torch.sqrt(r_var + eps) + r_mean
    pl = min(max(float(preserve_luma), 0.0), 1.0)
    if pl > 0.0:
        # Preserve original per-position across-channel luminance proxy while keeping chromatic channel contrast
        luma_v = vf.mean(dim=1, keepdim=True)
        luma_s = styled.mean(dim=1, keepdim=True)
        styled = torch.lerp(styled, styled + (luma_v - luma_s), pl)
    eff_s = float(strength) * m_lat if m_lat is not None else float(strength)
    return torch.lerp(vf, styled, eff_s).to(video.dtype)


def _is_packed_flat_latent(t, latent_shapes):
    """True only when `t` is a flattened multi-stream tensor (e.g. [B, n_vid + n_aud]), NOT an already-shaped
    single-stream latent like H3-Image [1, 24, 1, 128, 128] where `latent_shapes == [(1, 24, 1, 128, 128)]`."""
    if latent_shapes is None or len(latent_shapes) == 0 or not torch.is_tensor(t):
        return False
    s0 = tuple(int(d) for d in latent_shapes[0])
    if len(s0) >= 2 and tuple(t.shape[1:]) == s0[1:]:
        return False
    if tuple(t.shape) == s0:
        return False
    n0 = math.prod(s0[1:])
    return t.ndim >= 1 and t.shape[-1] >= n0 and (len(latent_shapes) > 1 or t.ndim < len(s0))


def latent_video(t, latent_shapes=None):
    if isinstance(t, (list, tuple)):
        return t[0]
    if getattr(t, "is_nested", False):
        return t.tensors[0]
    if _is_packed_flat_latent(t, latent_shapes):
        s0 = tuple(int(d) for d in latent_shapes[0])
        n = math.prod(s0[1:])
        target_shape = (int(t.shape[0]),) + s0[1:] if t.ndim >= 2 else s0
        return t[..., :n].reshape(target_shape)
    return t


def with_latent_video(t, video, latent_shapes=None):
    if isinstance(t, (list, tuple)):
        return [video] + list(t[1:])
    if getattr(t, "is_nested", False):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor([video] + list(t.tensors[1:]))
    if _is_packed_flat_latent(t, latent_shapes):
        n = math.prod(int(d) for d in latent_shapes[0][1:])
        out = t.clone()
        out[..., :n] = video.reshape(t.shape[:-1] + (n,)).to(out.dtype)
        return out
    return video.to(t.dtype) if torch.is_tensor(t) and torch.is_tensor(video) else video


def inversion_grid(sigmas, mode, n_steps=0):
    clean = [min(max(float(s), 0.0), 1.0) for s in sigmas]
    max_s = max(clean) if clean else 1.0
    if max_s <= 1e-6:
        return [0.0]
    steps = int(n_steps) if int(n_steps) > 0 else max(len(clean) - 1, 16)
    steps = max(4, steps)
    grid = [max_s * (i / steps) for i in range(steps + 1)]
    if mode == "flowturbo_pc":
        fine = [grid[0]]
        for a, b in zip(grid, grid[1:]):
            fine += [0.5 * (a + b), b]
        grid = fine
    return grid


def _prior_velocity(z, eps, sigma):
    return (eps - z) / max(1.0 - float(sigma), 1e-3)


def invert_reference(x0, eps, grid, velocity, mode, gamma):
    gamma = min(max(float(gamma), 0.0), 1.0)
    z = x0.clone()
    out = [z.clone()]

    def eff_v(cur_z, s):
        s_eval = min(max(float(s), MIN_REF_SIGMA), MAX_REF_SIGMA)
        return gamma * velocity(cur_z, s_eval) + (1.0 - gamma) * _prior_velocity(cur_z, eps, s_eval)

    if mode in ("euler", "rf_gamma"):
        for a, b in zip(grid, grid[1:]):
            d = b - a
            z = z + d * eff_v(z, a)
            out.append(z.clone())
        return out
    if mode == "flowturbo_pc":
        v_a = eff_v(z, grid[0])
        for i, (a, b) in enumerate(zip(grid, grid[1:])):
            d = b - a
            z_pred = z + d * v_a
            v_b = eff_v(z_pred, b)
            z = z + 0.5 * d * (v_a + v_b)
            out.append(z.clone())
            if i < len(grid) - 2:
                v_a = v_b if gamma >= 0.99 else eff_v(z, b)
        return out
    return _invert_repo_modes(x0, eps, grid, velocity, mode, gamma, z, out)


def _invert_repo_modes(x0, eps, grid, velocity, mode, gamma, z, out):
    reuse = None
    for a, b in zip(grid, grid[1:]):
        d = b - a
        m = a + 0.5 * d
        sa = min(max(float(a), MIN_REF_SIGMA), MAX_REF_SIGMA)
        sm = min(max(float(m), MIN_REF_SIGMA), MAX_REF_SIGMA)
        sb = min(max(float(b), MIN_REF_SIGMA), MAX_REF_SIGMA)
        if mode == "fireflow":
            if reuse is None:
                v_pred = gamma * velocity(z, sa) + (1.0 - gamma) * _prior_velocity(z, eps, sa)
            else:
                v_pred = reuse
            z_mid = z + 0.5 * d * v_pred
            reuse = gamma * velocity(z_mid, sm) + (1.0 - gamma) * _prior_velocity(z_mid, eps, sm)
            z = z + d * reuse
        else:
            v = velocity(z, sa)
            if mode == "rf_gamma_rk2":
                v1 = gamma * v + (1.0 - gamma) * _prior_velocity(z, eps, sa)
                z_mid = z + 0.5 * d * v1
                z = z + d * (gamma * velocity(z_mid, sm) + (1.0 - gamma) * _prior_velocity(z_mid, eps, sm))
            elif mode == "rf_solver_2":
                v1 = gamma * v + (1.0 - gamma) * _prior_velocity(z, eps, sa)
                z_mid = z + 0.5 * d * v1
                vm = gamma * velocity(z_mid, sm) + (1.0 - gamma) * _prior_velocity(z_mid, eps, sm)
                z = z + d * v1 + 0.5 * d * d * ((vm - v1) / max(0.5 * d, 1e-7))
            elif mode == "endpoint_heun":
                v1 = gamma * v + (1.0 - gamma) * _prior_velocity(z, eps, sa)
                v2 = gamma * velocity(z + d * v1, sb) + (1.0 - gamma) * _prior_velocity(z + d * v1, eps, sb)
                z = z + 0.5 * d * (v1 + v2)
            else:
                raise ValueError(f"{LOG_PREFIX} unknown ref_inversion mode {mode!r}")
        out.append(z.clone())
    return out


def trajectory_at(grid, latents, sigma):
    if sigma <= grid[0]:
        return latents[0]
    if sigma >= grid[-1]:
        return latents[-1]
    i = bisect.bisect_right(grid, sigma) - 1
    t = (sigma - grid[i]) / (grid[i + 1] - grid[i])
    if t < 1e-6:
        return latents[i]
    if t > 1.0 - 1e-6:
        return latents[i + 1]
    return torch.lerp(latents[i], latents[i + 1], t)


def band_curve(n_pairs, high, low, beta):
    if n_pairs <= 1:
        d = torch.zeros(max(n_pairs, 1), dtype=torch.float32)
    else:
        d = torch.linspace(0.0, 1.0, n_pairs, dtype=torch.float32)
    return high + (low - high) * d.pow(float(beta))


def build_scale_vector(head_dim, rot_dim, high, low, beta, time_scale=1.0, nope_scale=1.0):
    pairs = rot_dim // 2
    if rot_dim % 2:
        raise ValueError(f"{LOG_PREFIX} rot_dim={rot_dim} must be even")
    if pairs % 3 == 0:
        per_axis = pairs // 3
        spatial = band_curve(per_axis, high, low, beta)
        half = torch.cat((torch.full((per_axis,), float(time_scale)), spatial, spatial))
    elif pairs % 2 == 0:
        per_axis = pairs // 2
        spatial = band_curve(per_axis, high, low, beta)
        half = torch.cat((spatial, spatial))
    else:
        raise ValueError(f"{LOG_PREFIX} rot_dim={rot_dim} is neither 2 x 3 axes nor 2 x 2 axes")
    return torch.cat((half, half, torch.full((head_dim - rot_dim,), float(nope_scale))))


def parse_blocks(text):
    text = (text or "").strip()
    if not text:
        return None
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return frozenset(out)


GATE = -10000.0



def is_h3_image_model(base_model):
    """True when `base_model` is MiniMax-H3-Image (1-frame, audio-free) rather than H3 Video."""
    import comfy.model_base
    img_cls = getattr(comfy.model_base, "MiniMaxH3Image", None)
    if img_cls is not None and isinstance(base_model, img_cls):
        return True
    dm = getattr(base_model, "diffusion_model", None)
    if dm is not None:
        if dm.__class__.__name__ == "MiniMaxH3ImageModel":
            return True
        if getattr(dm, "audio_enabled", True) is False:
            return True
        if hasattr(dm, "pdd_sigmas") and not hasattr(dm, "audio_patch_proj"):
            return True
        if not getattr(dm, "audio_latents_dim", 0):
            return True
    return False


def picture_rows(tags, span=None):
    if tags is None:
        return None
    flat = tags.reshape(-1)
    rows = (flat == 0).nonzero().flatten()
    if span is not None and rows.numel():
        a, b = int(span[0]), int(span[1])
        rows = rows[(rows >= a) & (rows < b)]
    return rows if rows.numel() else None


def _block_text(blocks):
    b = sorted(blocks)
    if not b:
        return "none"
    runs, start, prev = [], b[0], b[0]
    for i in b[1:]:
        if i != prev + 1:
            runs.append(f"{start}-{prev}" if prev > start else str(start))
            start = i
        prev = i
    runs.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(runs)


def video_span(layout):
    for start, stop, kind in getattr(layout, "segments", ()):
        if kind in ("video", "image"):
            return start, stop
    return None


def text_span(layout):
    for start, stop, kind in getattr(layout, "segments", ()):
        if kind == "text":
            return int(start), int(stop)
    return None


def source_vision_rows(tags, style_span=None):
    """Indices of source `<Video 1>` / `<Picture 1>` vision tokens (tag == 0) in `positive`,
    strictly excluding any style picture tokens inside `style_span`."""
    if tags is None:
        return None
    flat = tags.reshape(-1)
    rows = (flat == 0).nonzero().flatten()
    if style_span is not None and rows.numel():
        a, b = int(style_span[0]), int(style_span[1])
        if b > a:
            rows = rows[(rows < a) | (rows >= b)]
    return rows if rows.numel() else None


def step_progress(sigma, sample_sigmas):
    if sigma is None:
        return 0.0
    s_val = float(sigma)
    if sample_sigmas is None:
        # Rectified-flow fallback (sigma goes 1.0 -> 0.0; handle 0..1000 timestep fallback too)
        if s_val > 1.0:
            s_val = s_val / 1000.0
        return min(max(1.0 - s_val, 0.0), 1.0)
    ss = sample_sigmas.flatten().float().cpu()
    if ss.numel() < 3:
        if s_val > 1.0:
            s_val = s_val / 1000.0
        return min(max(1.0 - s_val, 0.0), 1.0)
    idx = int(torch.argmin((ss[:-1] - s_val).abs()))
    return idx / max(1, ss.numel() - 2)


def rope_split_half(x, table):
    tb = table[0]
    half = x.shape[-1] // 2
    xt = x.to(tb.dtype)
    x1, x2 = xt[..., :half], xt[..., half:]
    o1 = x1 * tb[..., 0, 0] + x2 * tb[..., 0, 1]
    o2 = x2 * tb[..., 1, 1] + x1 * tb[..., 1, 0]
    return torch.cat((o1, o2), dim=-1).to(x.dtype)


def apply_partial_rope(x, table, rot_dim):
    if rot_dim == x.shape[-1]:
        return rope_split_half(x, table)
    return torch.cat((rope_split_half(x[..., :rot_dim], table), x[..., rot_dim:]), dim=-1)


def frame_tables(dm, layout, ref_hw, device, dtype, time_mode):
    from comfy.ldm.minimax.model import rope_rotation_table

    va, vb = video_span(layout)
    sig = getattr(layout, "signature", None)
    n_frames = int(sig[1]) if isinstance(sig, (tuple, list)) and len(sig) > 1 and int(sig[1]) > 0 else 1
    rows = max(1, (vb - va) // n_frames)
    pos_dims = int(layout.position_ids.shape[1]) if layout.position_ids.ndim >= 2 else 3
    if pos_dims == 2:
        pos = _spatial_hw(ref_hw).to(dtype=torch.float64)
        return [rope_rotation_table(dm.rope_freqs(pos, device), dtype)], rows, n_frames
    times = layout.position_ids[va:vb:rows, 0].tolist()
    if time_mode == "first_frame":
        times = times[:1]
    hw2 = _spatial_hw(ref_hw)
    tables = []
    for t in times:
        pos = torch.empty(hw2.shape[0], 3, dtype=torch.float64)
        pos[:, 0] = t
        pos[:, 1:] = hw2
        tables.append(rope_rotation_table(dm.rope_freqs(pos, device), dtype))
    return tables, rows, n_frames


def temporal_static(out_video, n_frames, preserve):
    """Base the style blend is measured against. preserve = 0: the native output itself (plain lerp).
    preserve = 1: each position's mean over the frames, so out + a * (ref - base) keeps every frame-to-frame
    change of the native output at full strength and only moves the static part toward the style."""
    if preserve <= 0.0 or n_frames < 2:
        return out_video
    s_vid = out_video.shape[1]
    rows = s_vid // n_frames
    if rows * n_frames != s_vid:
        return out_video
    v = out_video.view(out_video.shape[0], n_frames, rows, out_video.shape[2])
    mean = v.mean(dim=1, keepdim=True).expand_as(v)
    base = mean + (1.0 - float(preserve)) * (v - mean)
    return base.reshape(out_video.shape)


def preserve_motion_at(cfg, progress):
    """preserve_motion at this point of sampling: constant, or a straight line to preserve_motion_end."""
    pm0 = float(cfg.preserve_motion)
    pm1 = float(getattr(cfg, "preserve_motion_end", -1.0))
    if pm1 < 0.0:
        return pm0
    p = min(max(float(progress), 0.0), 1.0)
    return min(max(lerp(pm0, pm1, p), 0.0), 1.0)


def ref_video_keep(cfg, progress):
    """How much the target video/image still sees the source reference: 1 = fully, 0 = cut off."""
    end = float(getattr(cfg, "ref_video_end_percent", 1.0))
    if end >= 1.0:
        return 1.0
    p = float(progress)
    if p >= end:
        return 0.0
    fade = max(0.0, float(getattr(cfg, "ref_video_fade", 0.0)))
    if fade > 0.0 and p > end - fade:
        return min(max((end - p) / fade, 0.0), 1.0)
    return 1.0


def ref_video_rows(layout, include_images=False):
    """[(start, stop)] of reference-VIDEO (and optionally reference-IMAGE for I2I) `ref_img` segments."""
    out = []
    pos = getattr(layout, "position_ids", None)
    if pos is None:
        return out
    pos_dims = int(pos.shape[1]) if pos.ndim >= 2 else 3
    for start, stop, kind in getattr(layout, "segments", ()):
        if kind != "ref_img" or stop - start < 1:
            continue
        if include_images:
            out.append((int(start), int(stop)))
            continue
        if stop - start < 2 or pos_dims < 3:
            continue
        t = pos[start:stop, 0]
        if bool((t != t[0]).any()):
            out.append((int(start), int(stop)))
    return out


def _sdpa(attn, q, k, v, transformer_options, mask=None):
    return optimized_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
        attn.heads, preferred_attention=attn.comfy_attention, mask=mask, skip_reshape=True,
        transformer_options=transformer_options)


def _sdpa_subheads(attn, q, k, v, transformer_options):
    """Unmasked FlashAttention / comfy_kitchen SDPA on an arbitrary head subset q/k/v [S, H_sub, D] -> [1, S_q, H_sub, D]."""
    h_sub = q.shape[1]
    out = optimized_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        h_sub,
        preferred_attention=attn.comfy_attention,
        mask=None,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    return out.view(1, q.shape[0], h_sub, q.shape[2])


def sdpa_head_gated(attn, q_part, k, v, gate_rows, keep_h, transformer_options):
    """Zero-OOM FlashAttention-safe per-head `<Picture 1>` gating via K/V column slicing.

    - Heads with keep_h >= 0.999 attend to full (k, v) unmasked (style heads).
    - Heads with keep_h <= 0.001 attend to (k[keep_cols], v[keep_cols]) unmasked (content/leak heads).
    - Heads with 0.001 < keep_h < 0.999 smoothly blend both unmasked outputs by keep_h.
    Never allocates an O(N^2) mask matrix, staying O(N) VRAM on 12 GB GPUs at full video length.
    """
    sq, heads, head_dim = q_part.shape
    kh = keep_h.to(device=q_part.device, dtype=torch.float32)
    full_idx = (kh >= 0.999).nonzero().flatten()
    if full_idx.numel() == heads:
        return _sdpa(attn, q_part, k, v, transformer_options)

    keep_cols = torch.ones(k.shape[0], dtype=torch.bool, device=k.device)
    keep_cols[gate_rows.to(k.device)] = False
    if not bool(keep_cols.any()):
        return _sdpa(attn, q_part, k, v, transformer_options)

    zero_idx = (kh <= 0.001).nonzero().flatten()
    if zero_idx.numel() == heads:
        return _sdpa(attn, q_part, k[keep_cols], v[keep_cols], transformer_options)

    mid_idx = ((kh > 0.001) & (kh < 0.999)).nonzero().flatten()
    k_nogate = k[keep_cols]
    v_nogate = v[keep_cols]
    out = torch.empty((1, sq, heads, head_dim), device=q_part.device, dtype=q_part.dtype)

    if full_idx.numel() > 0:
        out[:, :, full_idx, :] = _sdpa_subheads(
            attn, q_part[:, full_idx, :], k[:, full_idx, :], v[:, full_idx, :], transformer_options
        ).to(out.dtype)
    if zero_idx.numel() > 0:
        out[:, :, zero_idx, :] = _sdpa_subheads(
            attn, q_part[:, zero_idx, :], k_nogate[:, zero_idx, :], v_nogate[:, zero_idx, :], transformer_options
        ).to(out.dtype)
    if mid_idx.numel() > 0:
        o_open = _sdpa_subheads(attn, q_part[:, mid_idx, :], k[:, mid_idx, :], v[:, mid_idx, :], transformer_options)
        o_closed = _sdpa_subheads(attn, q_part[:, mid_idx, :], k_nogate[:, mid_idx, :], v_nogate[:, mid_idx, :], transformer_options)
        w = kh[mid_idx].to(o_open.dtype).view(1, 1, -1, 1)
        out[:, :, mid_idx, :] = torch.lerp(o_closed, o_open, w).to(out.dtype)

    return out.reshape(1, sq, heads * head_dim)


def ref_attention_share(q, k_cat, n_target, bias=0.0, samples=48):
    idx = torch.linspace(0, q.shape[0] - 1, min(samples, q.shape[0])).long().to(q.device)
    logits = torch.einsum("nhd,shd->hns", q[idx], k_cat).float() / math.sqrt(q.shape[-1])
    logits[..., n_target:] += float(bias)
    return float(torch.softmax(logits, dim=-1)[..., n_target:].sum(dim=-1).mean())


def guide(plain, ref, scale, latent_shapes=None):
    if getattr(ref, "is_nested", False):
        import comfy.nested_tensor
        p, r = plain.tensors, ref.tensors
        return comfy.nested_tensor.NestedTensor([p[0] + scale * (r[0] - p[0])] + list(r[1:]))
    if not torch.is_tensor(ref):
        return [plain[0] + scale * (ref[0] - plain[0])] + list(ref[1:])
    out = plain + scale * (ref - plain)
    if _is_packed_flat_latent(ref, latent_shapes) and len(latent_shapes) > 1:
        n = math.prod(int(d) for d in latent_shapes[0][1:])
        out[..., n:] = ref[..., n:]
    return out


# ---------------------------------------------------------------------------
# v0.21 Score-Orthogonal + 2D Spatial Band-Pass Velocity Guidance helpers
# ---------------------------------------------------------------------------

def cosine_fade(progress, end_percent):
    """Smooth raised-cosine fade from 1.0 at progress=0 to 0.0 at progress>=end_percent."""
    end = min(max(float(end_percent), 0.0), 1.0)
    if end <= 1e-6:
        return 0.0
    p = min(max(float(progress), 0.0), 1.0)
    if p >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * p / end))


def strip_picture_conditioning(c_crossattn, kwargs, span=None):
    """Strip `<Picture 1>` vision tokens (tag == 0, restricted to `span` if given) for a bleed-free plain pass.

    Returns (plain_c_crossattn, plain_kwargs, n_stripped) without mutating inputs.
    Handles 1D [S] and 2D [B, S] `text_token_tags`.
    """
    if c_crossattn is None or not torch.is_tensor(c_crossattn):
        return c_crossattn, kwargs, 0
    payload = kwargs.get("minimax_payload")
    if not isinstance(payload, dict):
        return c_crossattn, kwargs, 0
    tags = payload.get("text_token_tags")
    if tags is None or not torch.is_tensor(tags):
        return c_crossattn, kwargs, 0

    seq_len = c_crossattn.shape[1]
    in_span = torch.ones(seq_len, dtype=torch.bool, device=tags.device)
    if span is not None:
        a, b = max(0, int(span[0])), min(seq_len, int(span[1]))
        in_span = torch.zeros(seq_len, dtype=torch.bool, device=tags.device)
        if b > a:
            in_span[a:b] = True

    if tags.ndim == 1 and tags.numel() == seq_len:
        keep = ~((tags == 0) & in_span)
        n_vis = int((~keep).sum().item())
        if n_vis == 0 or not bool(keep.any()):
            return c_crossattn, kwargs, 0
        c_plain = c_crossattn[:, keep.to(c_crossattn.device)]
        new_payload = dict(payload)
        new_payload["text_token_tags"] = tags[keep]
        new_kwargs = dict(kwargs)
        new_kwargs["minimax_payload"] = new_payload
        return c_plain, new_kwargs, n_vis

    if tags.ndim == 2 and tags.shape[1] == seq_len:
        keep_2d = ~((tags == 0) & in_span.unsqueeze(0))
        n_vis = int((~keep_2d).sum().item())
        if n_vis == 0 or not bool(keep_2d.any()):
            return c_crossattn, kwargs, 0
        # Homogeneous mask across batch -> slice cleanly; heterogeneous -> zero out vision rows
        if tags.shape[0] == 1 or bool((keep_2d == keep_2d[:1]).all()):
            keep = keep_2d[0]
            if not bool(keep.any()):
                return c_crossattn, kwargs, 0
            c_plain = c_crossattn[:, keep.to(c_crossattn.device)]
            new_payload = dict(payload)
            new_payload["text_token_tags"] = tags[:, keep]
            new_kwargs = dict(kwargs)
            new_kwargs["minimax_payload"] = new_payload
            return c_plain, new_kwargs, int((~keep).sum().item())
        c_plain = c_crossattn * keep_2d.to(device=c_crossattn.device, dtype=c_crossattn.dtype).unsqueeze(-1)
        return c_plain, kwargs, n_vis

    return c_crossattn, kwargs, 0


def _smoothstep(x):
    xc = x.clamp(0.0, 1.0)
    return xc * xc * (3.0 - 2.0 * xc)


def spatial_bandpass_mask(h, w, low_cut, high_cut, g_low, g_mid, g_high, device):
    """Build a smooth [H, W//2+1] 2D rfft2 radial gain mask with exact partition of unity.

    - low_pass (DC + ultra-low frequencies): global color palette & tonal contrast -> g_low
    - mid_pass (mid frequencies): shapes, faces, silhouettes -> g_mid
    - high_pass (high frequencies): line art, hatching, brushwork, surface grain -> g_high
    Exact identity (1.0 everywhere) when g_low == g_mid == g_high == 1.0.
    """
    lc = min(max(float(low_cut), 0.01), 0.90)
    hc = min(max(float(high_cut), lc + 0.05), 0.99)
    fy = torch.fft.fftfreq(int(h), device=device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(int(w), device=device, dtype=torch.float32) * 2.0
    r = torch.sqrt(fy[:, None] * fy[:, None] + fx[None, :] * fx[None, :]).clamp(0.0, 1.0)

    tw_low = max(lc * 0.5, 0.03)
    tw_high = max((hc - lc) * 0.35, 0.05)

    low_pass = 1.0 - _smoothstep((r - (lc - tw_low)) / max(2.0 * tw_low, 1e-6))
    low_pass[0, 0] = 1.0  # pin DC strictly to low band so global color palette stays intact
    high_pass = _smoothstep((r - (hc - tw_high)) / max(2.0 * tw_high, 1e-6))
    high_pass[0, 0] = 0.0
    high_pass = torch.minimum(high_pass, (1.0 - low_pass).clamp_min(0.0))
    mid_pass = (1.0 - low_pass - high_pass).clamp(0.0, 1.0)

    return float(g_low) * low_pass + float(g_mid) * mid_pass + float(g_high) * high_pass


def bandpass_delta(delta_vid, low_cut, high_cut, g_low, g_mid, g_high):
    """Apply smooth per-frame 2D spatial frequency band-pass filtering to video latent delta."""
    if (abs(float(g_low) - 1.0) <= 1e-5
            and abs(float(g_mid) - 1.0) <= 1e-5
            and abs(float(g_high) - 1.0) <= 1e-5):
        return delta_vid
    if delta_vid.ndim < 4 or delta_vid.shape[-2] < 2 or delta_vid.shape[-1] < 2:
        return delta_vid
    h, w = delta_vid.shape[-2], delta_vid.shape[-1]
    mask = spatial_bandpass_mask(h, w, low_cut, high_cut, g_low, g_mid, g_high, delta_vid.device)
    df = delta_vid.float()
    spec = torch.fft.rfft2(df, dim=(-2, -1))
    filtered = torch.fft.irfft2(spec * mask, s=(h, w), dim=(-2, -1))
    return filtered.to(delta_vid.dtype)


def ortho_project_delta(delta_vid, plain_vid, strength, mode="anti_only", eps=1e-6):
    """Score-orthogonal projection of spatially centered style delta against plain layout per frame.

    Preserves 100% of the spatial DC mean (global color/tone shift) per channel & frame.
    - `anti_only`: removes only the negative (layout-erasing) projection along centered `plain_vid`.
    - `full_ortho`: removes the full projection along centered `plain_vid`, leaving pure tangent.
    """
    s = min(max(float(strength), 0.0), 1.0)
    if s <= 1e-6 or delta_vid.ndim < 4:
        return delta_vid
    df = delta_vid.float()
    pf = plain_vid.to(device=df.device, dtype=torch.float32)

    mu_d = df.mean(dim=(-2, -1), keepdim=True)
    d_c = df - mu_d
    p_c = pf - pf.mean(dim=(-2, -1), keepdim=True)

    # Reduce across channels + spatial dims per frame (keeps B and T independent for 5D [B, C, T, H, W])
    reduce_dims = (1, 3, 4) if df.ndim == 5 else (1, 2, 3)
    dot = (d_c * p_c).sum(dim=reduce_dims, keepdim=True)
    p_norm2 = (p_c * p_c).sum(dim=reduce_dims, keepdim=True)
    coeff = dot / (p_norm2 + eps)
    if mode == "anti_only":
        coeff = coeff.clamp_max(0.0)
    elif mode != "full_ortho":
        raise ValueError(f"{LOG_PREFIX} unknown ortho_mode {mode!r}")

    d_proj = d_c - (s * coeff) * p_c
    return (mu_d + d_proj).to(delta_vid.dtype)


def vel_guidance_params(cfg, progress):
    """Return active (s_ortho, g_low, g_mid, g_high, is_active) at current sampling progress."""
    s_ortho = float(cfg.ortho_strength) * cosine_fade(progress, cfg.ortho_end_percent)
    bfade = cosine_fade(progress, cfg.band_end_percent)
    g_low = 1.0 + (float(cfg.band_low_gain) - 1.0) * bfade
    g_mid = 1.0 + (float(cfg.band_mid_start) - 1.0) * bfade
    g_high = 1.0 + (float(cfg.band_high_gain) - 1.0) * bfade
    band_on = (abs(g_low - 1.0) > 1e-5 or abs(g_mid - 1.0) > 1e-5 or abs(g_high - 1.0) > 1e-5)
    ortho_on = s_ortho > 1e-5
    return s_ortho, g_low, g_mid, g_high, (ortho_on or band_on)


def filter_style_delta(plain, styled, cfg, progress, latent_shapes=None, scale=1.0):
    """Apply 2D spatial band-pass + score-orthogonal projection to (styled - plain) video latents."""
    s_ortho, g_low, g_mid, g_high, is_active = vel_guidance_params(cfg, progress)
    if not is_active:
        return guide(plain, styled, scale, latent_shapes) if abs(float(scale) - 1.0) > 1e-5 else styled

    plain_vid = latent_video(plain, latent_shapes)
    styled_vid = latent_video(styled, latent_shapes)
    delta = styled_vid - plain_vid

    delta = bandpass_delta(delta, cfg.band_low_cut, cfg.band_high_cut, g_low, g_mid, g_high)
    if s_ortho > 1e-5:
        delta = ortho_project_delta(delta, plain_vid, s_ortho, mode=cfg.ortho_mode)

    out_vid = plain_vid + float(scale) * delta
    return with_latent_video(styled, out_vid, latent_shapes)


# ---------------------------------------------------------------------------
# v0.23 StyleComposer texture route helpers
# ---------------------------------------------------------------------------

def composer_cap(cfg, progress):
    """Reference-share cap for the current sampling progress (StyleComposer: 0.25 early, 0.50 mid, none late)."""
    p = float(progress)
    if p >= float(cfg.composer_late_at):
        return float(cfg.composer_cap_late)
    if p >= float(cfg.composer_mid_at):
        return float(cfg.composer_cap_mid)
    return float(cfg.composer_cap_early)


def key_adain(k_gen, k_ref, strength=1.0, eps=1e-6):
    """StyleComposer K-only alignment: give k_gen [N, H, D] the per-head, per-channel mean and variance of
    k_ref [M, H, D] (statistics over tokens). `strength` blends from the original (0) to fully aligned (1)."""
    s = min(max(float(strength), 0.0), 1.0)
    if s <= 0.0 or k_gen.shape[0] < 2 or k_ref.shape[0] < 2:
        return k_gen
    g = k_gen.float()
    r = k_ref.to(device=g.device, dtype=torch.float32)
    mg, vg = g.mean(dim=0, keepdim=True), g.var(dim=0, unbiased=False, keepdim=True)
    mr, vr = r.mean(dim=0, keepdim=True), r.var(dim=0, unbiased=False, keepdim=True)
    aligned = (g - mg) * torch.sqrt(vr + eps) / torch.sqrt(vg + eps) + mr
    return torch.lerp(g, aligned, s).to(k_gen.dtype)


def hotspot_share(a_nat, alpha, ratio=2.0, floor=0.0):
    """Inverted StyleComposer cap (v0.23 option): every token keeps the fixed share `alpha` (scalar or [1, H]),
    except tokens whose natural pull toward the style frame a_nat [rows, H] exceeds `ratio` x the frame average for
    that head; those are scaled by (ratio x average / a_nat), never below `floor`. Returns [rows, H]."""
    mean_a = a_nat.mean(dim=0, keepdim=True)
    scale = (float(ratio) * mean_a / a_nat.clamp_min(1e-8)).clamp(min=float(floor), max=1.0)
    return (scale * alpha).clamp(0.0, 1.0)


def natural_ref_share(attn, q, k_cat, v_ind, transformer_options, mask=None):
    """Exact softmax mass that joint attention over k_cat = [native keys; reference keys] puts on the reference
    rows, per query and head. v_ind holds 0 for native rows and 1 for reference rows, so the attention output
    IS that mass. Returns [rows, H] float32 in [0, 1]."""
    heads, d = q.shape[1], q.shape[2]
    out = _sdpa(attn, q, k_cat, v_ind, transformer_options, mask)
    return out.reshape(q.shape[0], heads, d)[..., 0].float().clamp(0.0, 1.0)


def ref_attention_peak(q, k_ref, samples=48, ref_mask=None):
    idx = torch.linspace(0, q.shape[0] - 1, min(samples, q.shape[0])).long().to(q.device)
    logits = torch.einsum("nhd,shd->hns", q[idx], k_ref).float() / math.sqrt(q.shape[-1])
    if ref_mask is not None:
        logits = logits + ref_mask.float().view(1, 1, -1)
    return float(torch.softmax(logits, dim=-1).amax(dim=-1).mean())

# ---------------------------------------------------------------------------
# v0.26 StyleID++ helpers: Position-Decoupled Retrieval (PDR) & Affinity-Coherent Refinement (ACR)
# (arXiv:2611.33323v1 — adapted for 3D video DiTs via per-frame head-chunked ACR + temporal neighbors)
# ---------------------------------------------------------------------------

def acr_dominant_peaks(q_style, k_ref, ref_mask_bias=None, head_chunk=8):
    """Compute dominant style key index `m_j = argmax_k L_cs(j, k)` -> [Nc, H] int64 in head chunks."""
    nc, heads, d = q_style.shape
    ns = k_ref.shape[0]
    inv_sqrt_d = 1.0 / math.sqrt(d)
    chunk = max(1, min(int(head_chunk), heads))
    dom_out = torch.empty((nc, heads), dtype=torch.long, device=q_style.device)
    bias_f = ref_mask_bias.float().view(1, 1, ns) if ref_mask_bias is not None else None
    for h0 in range(0, heads, chunk):
        h1 = min(h0 + chunk, heads)
        qs = q_style[:, h0:h1, :].transpose(0, 1).float()   # [hc, Nc, D]
        kr = k_ref[:, h0:h1, :].transpose(0, 1).float()     # [hc, Ns, D]
        l_cs = torch.bmm(qs, kr.transpose(1, 2)) * inv_sqrt_d
        if bias_f is not None:
            l_cs = l_cs + bias_f
        dom_out[:, h0:h1] = l_cs.argmax(dim=-1).transpose(0, 1)
    return dom_out


def acr_attention_frame(
    q_content,
    k_content,
    q_style,
    k_ref,
    v_ref,
    kappa_q=16,
    kappa_s=32,
    lambda_self=0.20,
    lambda_aff=0.20,
    ref_mask_bias=None,
    temporal_peaks=None,
    head_chunk=8,
    return_attn=False,
):
    """Head-chunked StyleID++ Affinity-Coherent Refinement (Eq. 8-12) for one video frame / image.

    - `q_content`, `k_content`: [Nc, H, D] native RoPE-rotated queries/keys forming content self-attention graph A_c.
    - `q_style`, `k_ref`: [Nc, H, D] & [Ns, H, D] cross-image matching tensors (pre-RoPE when PDR is enabled).
    - `v_ref`: [Ns, H, D] style values.
    - `temporal_peaks`: optional list of [Nc, H] int64 dominant style keys from adjacent frames (t-1, t+1).
    Returns `[1, Nc, H * D]` (or `(out, attn_weights [H, Nc, Ns])` when `return_attn=True`).
    """
    nc, heads, d = q_content.shape
    ns = k_ref.shape[0]
    inv_sqrt_d = 1.0 / math.sqrt(d)
    kq = min(max(1, int(kappa_q)), nc)
    ks = min(max(1, int(kappa_s)), ns)
    chunk = max(1, min(int(head_chunk), heads))
    l_self = float(lambda_self)
    l_aff = float(lambda_aff)

    out = torch.empty((nc, heads, d), device=v_ref.device, dtype=v_ref.dtype)
    attn_all = torch.empty((heads, nc, ns), device=v_ref.device, dtype=torch.float32) if return_attn else None

    bias_f = None
    valid_cols = None
    if ref_mask_bias is not None:
        bias_f = ref_mask_bias.to(device=q_style.device, dtype=torch.float32).view(1, 1, ns)
        v_col = bias_f[0, 0] > -100.0
        if bool(v_col.any()) and not bool(v_col.all()):
            valid_cols = v_col

    for h0 in range(0, heads, chunk):
        h1 = min(h0 + chunk, heads)
        hc = h1 - h0
        qc = q_content[:, h0:h1, :].transpose(0, 1).float()   # [hc, Nc, D]
        kc = k_content[:, h0:h1, :].transpose(0, 1).float()   # [hc, Nc, D]
        qs = q_style[:, h0:h1, :].transpose(0, 1).float()     # [hc, Nc, D]
        kr = k_ref[:, h0:h1, :].transpose(0, 1).float()       # [hc, Ns, D]
        vr = v_ref[:, h0:h1, :].transpose(0, 1).float()       # [hc, Ns, D]

        # 1. Content self-attention neighbor indices N_i = TopK(A_c, kq) == TopK(L_c, kq)
        l_c = torch.bmm(qc, kc.transpose(1, 2)) * inv_sqrt_d
        neigh_idx = torch.topk(l_c, k=kq, dim=-1).indices     # [hc, Nc, kq]
        del l_c

        # 2. Cross-image style logits L_cs & row std sigma_i (computed over unmasked keys only)
        l_cs = torch.bmm(qs, kr.transpose(1, 2)) * inv_sqrt_d
        if valid_cols is not None:
            sigma_i = l_cs[:, :, valid_cols].std(dim=-1, unbiased=False, keepdim=True)
        else:
            sigma_i = l_cs.std(dim=-1, unbiased=False, keepdim=True)
        if bias_f is not None:
            l_cs = l_cs + bias_f

        # 3. Unary top-ks candidates T_i and clipped neighbor dominant peaks {m_j | j in N_i}
        self_top = torch.topk(l_cs, k=ks, dim=-1).indices     # [hc, Nc, ks]
        u_mask = torch.zeros((hc, nc, ns), dtype=torch.bool, device=l_cs.device)
        u_mask.scatter_(-1, self_top, True)

        dom = l_cs.argmax(dim=-1)                             # [hc, Nc]
        neigh_dom = torch.gather(dom, dim=1, index=neigh_idx.reshape(hc, nc * kq)).view(hc, nc, kq)
        g_mask = torch.zeros((hc, nc, ns), dtype=torch.bool, device=l_cs.device)
        g_mask.scatter_(-1, neigh_dom, True)

        if temporal_peaks:
            for tp in temporal_peaks:
                tp_c = tp[:, h0:h1].to(device=l_cs.device).transpose(0, 1).unsqueeze(-1)  # [hc, Nc, 1]
                g_mask.scatter_(-1, tp_c, True)

        cand_mask = u_mask | g_mask

        # 4. Calibrated unary + relational biases & masked softmax over C_i (Eq. 10-12)
        l_ref = l_cs
        if l_self != 0.0:
            l_ref = l_ref + (l_self * sigma_i) * u_mask.float()
        if l_aff != 0.0:
            l_ref = l_ref + (l_aff * sigma_i) * g_mask.float()
        l_ref = l_ref.masked_fill(~cand_mask, float("-inf"))
        attn_w = torch.softmax(l_ref, dim=-1)
        if return_attn:
            attn_all[h0:h1] = attn_w
        out[:, h0:h1, :] = torch.bmm(attn_w, vr).transpose(0, 1).to(v_ref.dtype)

    res = out.reshape(1, nc, heads * d)
    return (res, attn_all) if return_attn else res


def permutation_equivariance_error(attn_orig, attn_perm, perm, eps=1e-12):
    """StyleID++ Eq. (2) Permutation Equivariance Error (PEE) via Jensen-Shannon divergence.

    `attn_orig`, `attn_perm`: [..., Nc, Ns] probability distributions over style keys.
    `perm`: [Ns] int64 index permutation where `X_perm[new_pos] = X_orig[perm[new_pos]]`.
    Aligning `attn_perm` back to original token order puts `attn_perm[..., new_pos]` at column `perm[new_pos]`.
    Returns scalar float PEE >= 0 (0.0 = exact permutation equivariance).
    """
    p = attn_orig.float().clamp_min(eps)
    inv_perm = torch.argsort(perm.to(attn_perm.device))
    q = attn_perm.float()[..., inv_perm].clamp_min(eps)
    m = 0.5 * (p + q)
    js = 0.5 * (p * torch.log(p / m)).sum(dim=-1) + 0.5 * (q * torch.log(q / m)).sum(dim=-1)
    return float(js.clamp_min(0.0).mean().item())





# ---------------------------------------------------------------------------
# per-generation state
# ---------------------------------------------------------------------------

def _align_latent_ndim(lat, target_ndim):
    """Ensure 4D/5D reference latent matches the model's expected video/image latent dimensionality."""
    if target_ndim == 4 and lat.ndim == 5 and lat.shape[2] == 1:
        return lat[:, :, 0]
    if target_ndim == 5 and lat.ndim == 4:
        return lat.unsqueeze(2)
    return lat


def _extract_ref_grid_info(layout, span):
    """Return `(ref_hw_single_frame [rows_per_frame, 2], n_ref_frames, rows_per_frame)`."""
    pos = layout.position_ids[span[0]:span[1]].cpu()
    total = int(span[1] - span[0])
    if pos.ndim >= 2 and pos.shape[1] >= 3:
        t_vals = torch.unique(pos[:, 0], sorted=True)
        n_ref = int(t_vals.numel())
        if n_ref > 1 and total % n_ref == 0:
            rows = total // n_ref
            return _spatial_hw(pos[:rows]).clone(), n_ref, rows
    return _spatial_hw(pos).clone(), 1, total


def _repel_norm_safe(out_f, native_f, anti_f, strength_w, eps=1e-6):
    """Push `out_f` away from `anti_f` relative to `native_f`, preserving per-token RMS norm so nothing explodes."""
    orig_n = out_f.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    delta_anti = (anti_f.float() - native_f.float())
    pushed = out_f.float() - strength_w * delta_anti
    pushed_n = pushed.norm(dim=-1, keepdim=True).clamp_min(eps)
    # Soft energy clamp: never allow repulsion to inflate token RMS above original norm
    scale = torch.minimum(torch.ones_like(orig_n), orig_n / pushed_n)
    return (pushed * scale).to(out_f.dtype)


class SharedState:
    def __init__(self, cfg, ref_latent, ref_context=None, ref_tags=None, ref_mask=None,
                 stream_head_weights=None, pic_head_keep=None, style_token_span=None, style_cond_len=None,
                 is_image_model=False, target_mask=None, anti_ref=None):
        self.cfg = cfg
        self.ref_latent = ref_latent
        self.ref_context = ref_context
        self.ref_tags = ref_tags
        self.ref_mask = ref_mask
        self.ref_row_mask = None
        self.target_mask = target_mask                   # [H, W] or [T, H, W] CPU float or None
        self._target_row_masks = {}
        self.anti_ref = anti_ref                         # extra_reference dict or None
        self.stream_head_weights = stream_head_weights   # [B, H] float32 CPU or None
        self.pic_head_keep = pic_head_keep               # [B, H] float32 CPU in [0, 1] or None
        self.style_token_span = style_token_span         # (start, end) of style tokens in positive, or None
        self.style_cond_len = style_cond_len             # expected cond seq len when style_token_span applies
        self.is_image_model = bool(is_image_model)
        self.dm = None
        self.mode = "idle"
        self.active = False
        self.sigma = 0.0
        self.progress = 0.0
        self.bank = {}
        self.bank_key = None
        self.ref_hw = None
        self.ref_n_frames = 1
        self.ref_rows_per_frame = 0
        self._tables = (None, None)
        self._refined = None
        self.share = {}
        self.peak = {}
        self.natural = {}
        self.logged = set()
        self.gate_rows = None
        self.source_vis_rows = None
        self.weight = 1.0
        self.extra = []
        self.capture_into = None
        self.inversion = {"trajectory": None}
        self.inversion_passes = 0
        self.leak = None
        self.qbank = {}
        self._qmap = (None, None)
        self._vperms = {}

    def update(self, transformer_options, t):
        cfg = self.cfg
        sigmas = transformer_options.get("sigmas")
        self.sigma = float(sigmas.flatten()[0]) if sigmas is not None else float(t.flatten()[0])
        self.progress = step_progress(self.sigma, transformer_options.get("sample_sigmas"))
        cond_or_uncond = transformer_options.get("cond_or_uncond") or []
        if cfg.apply_to == "cond_only" and cond_or_uncond and 0 not in cond_or_uncond:
            self.active = False
            return
        self.active = cfg.start_percent <= self.progress <= cfg.end_percent
        if not self.active and self.progress < float(cfg.start_percent):
            self._log_once(
                "start_pct_skip", logging.INFO,
                f"start_percent={float(cfg.start_percent):g}: skipping Shared Attention at early progress "
                f"{self.progress:.3f} (sigma {self.sigma:.3f}); note: Style Tokens in `positive` use `style_start`."
            )
        elif self.active and float(cfg.start_percent) > 0.0:
            self._log_once(
                "start_pct_on", logging.INFO,
                f"start_percent={float(cfg.start_percent):g}: Shared Attention ACTIVE from progress "
                f"{self.progress:.3f} (sigma {self.sigma:.3f})"
            )

    def target_row_mask(self, layout, va, vb, device, dtype):
        """Cached [vb - va] float mask on `device`/`dtype` for the generated video/image span, or None."""
        if self.target_mask is None or layout is None:
            return None
        key = (getattr(layout, "signature", None), int(va), int(vb), str(device), str(dtype))
        cached = self._target_row_masks.get(key)
        if cached is not None:
            return cached
        cfg = self.cfg
        m = map_target_mask_to_video_rows(
            self.target_mask, layout, va, vb,
            invert=bool(cfg.target_mask_invert),
            feather=float(cfg.target_mask_feather),
            outside_scale=float(cfg.target_mask_outside_scale),
        )
        if m is None:
            return None
        out = m.to(device=device, dtype=dtype)
        if len(self._target_row_masks) >= 16:
            self._target_row_masks.clear()
        self._target_row_masks[key] = out
        frac = float((m > 0.5).float().mean().item()) * 100.0
        self._log_once(
            "target_mask", logging.INFO,
            f"target_mask mapped to {m.numel()} video tokens ({frac:.1f}% styled"
            f"{', bg locked to source' if cfg.target_mask_lock_bg else ''}"
            f"{', inverted' if cfg.target_mask_invert else ''})"
        )
        return out

    def scale_vector(self, head_dim, rot_dim):
        cfg = self.cfg
        t_scale = curve_or_const(cfg.time_scale_points, cfg.time_scale, self.progress)
        n_scale = curve_or_const(cfg.nope_scale_points, cfg.nope_scale, self.progress)
        low = lerp(cfg.low_scale_start, cfg.low_scale_end, self.progress)
        if self.leak in ("freq_contrast", "head_contrast"):
            high = float(cfg.nvqg_high_scale)
            t_scale = max(t_scale, 1.0)
            n_scale = max(n_scale, float(cfg.nvqg_nope_scale))
        else:
            high = lerp(cfg.high_scale_start, cfg.high_scale_end, self.progress)
        return build_scale_vector(head_dim, rot_dim, high, low, cfg.beta, t_scale, n_scale)

    def block_stream_weights(self, block_idx, heads):
        """Per-head multiplier [H] for block `block_idx`, or None (uniform 1.0).
        In `head_contrast` leak pass: keeps Style heads identical (w_pos) while turning Content heads ON
        to max(w_pos, 1 - w_pos) so `out - leak` isolates ONLY the Content heads."""
        if self.stream_head_weights is None or block_idx >= self.stream_head_weights.shape[0]:
            return None
        w = self.stream_head_weights[block_idx]
        if w.numel() != heads:
            return None
        if self.leak == "head_contrast":
            return torch.maximum(w, (1.0 - w).clamp_min(0.0))
        return w

    def block_pic_keep(self, block_idx, heads):
        """Per-head `<Picture 1>` keep weights [H] in [0, 1], or None if no per-head gate applies."""
        if self.gate_rows is None or self.leak in ("freq_contrast", "head_contrast"):
            return None
        if self.pic_head_keep is None or block_idx >= self.pic_head_keep.shape[0]:
            return None
        kh = self.pic_head_keep[block_idx]
        if kh.numel() != heads:
            return None
        if self.cfg.picture_blocks is not None and block_idx not in self.cfg.picture_blocks:
            return torch.zeros_like(kh)
        if bool((kh >= 0.999).all()):
            return None
        return kh

    def ref_video_cut(self, block_idx, layout, n_keys, device):
        """(keep_cols [n_keys] bool, keep weight) for the reference-video/image cut in this block, or None."""
        cfg = self.cfg
        if float(cfg.ref_video_end_percent) >= 1.0 or self.mode not in ("idle", "inject", "inject_anti") or layout is None:
            return None
        if cfg.ref_video_blocks is not None and block_idx not in cfg.ref_video_blocks:
            return None
        w = ref_video_keep(cfg, self.progress)
        if w >= 1.0 or int(getattr(layout, "seq_len", n_keys)) != int(n_keys):
            return None
        include_imgs = bool(cfg.cut_ref_images or self.is_image_model)
        rows = ref_video_rows(layout, include_images=include_imgs)
        src_vis = None
        if bool(cfg.cut_ref_video_vision) and self.source_vis_rows is not None:
            ts = text_span(layout)
            if ts is not None:
                ta, tb = ts
                valid = self.source_vis_rows[self.source_vis_rows < (tb - ta)]
                if valid.numel() > 0:
                    src_vis = (ta + valid).to(device=device)
        if not rows and src_vis is None:
            self._log_once("ref_video_cut_none", logging.WARNING,
                           "ref_video_end_percent is set but there is no reference video/image in this sequence; nothing cut")
            return None
        keep = torch.ones(int(n_keys), dtype=torch.bool, device=device)
        n_lat_cut = 0
        for a, b in rows:
            keep[a:b] = False
            n_lat_cut += int(b - a)
        n_vis_cut = 0
        if src_vis is not None:
            keep[src_vis] = False
            n_vis_cut = int(src_vis.numel())
        self._log_once("ref_video_cut", logging.INFO,
                       f"source reference cut: generated tokens release {n_lat_cut} latent + {n_vis_cut} VLM-vision "
                       f"source tokens from progress {float(cfg.ref_video_end_percent):g}"
                       f"{' (fade ' + format(float(cfg.ref_video_fade), 'g') + ')' if float(cfg.ref_video_fade) > 0 else ''}, "
                       f"blocks {'all' if cfg.ref_video_blocks is None else _block_text(cfg.ref_video_blocks)}")
        return keep, float(w)

    def ref_key_bias(self, device, dtype):
        if self.ref_row_mask is None or self.leak in ("freq_contrast", "head_contrast"):
            return None
        bias = float(self.cfg.subject_mask_bias)
        if bias == 0.0:
            return None
        return (self.ref_row_mask * bias).to(device=device, dtype=dtype).unsqueeze(0)

    def v_perm(self, sr, device):
        key = (int(sr), str(device))
        perm = self._vperms.get(key)
        if perm is None:
            perm = make_derangement(int(sr), int(self.cfg.ref_seed) + 104729 + int(sr)).to(device=device)
            self._vperms[key] = perm
        return perm

    def tables(self, layout, device, dtype):
        key = (layout.signature, tuple(self.ref_hw.shape), str(device), str(dtype), self.cfg.time_mode)
        if self._tables[0] != key:
            self._tables = (key, frame_tables(self.dm, layout, self.ref_hw, device, dtype, self.cfg.time_mode))
        return self._tables[1]

    def query_map(self, layout, va, rows):
        key = (layout.signature, tuple(self.ref_hw.shape))
        if self._qmap[0] != key:
            def norm(p):
                p = p.double()
                lo, hi = p.min(dim=0).values, p.max(dim=0).values
                return (p - lo) / (hi - lo).clamp_min(1e-9)
            frame = norm(_spatial_hw(layout.position_ids[va:va + rows].cpu()))
            ref = norm(_spatial_hw(self.ref_hw))
            self._qmap = (key, torch.cdist(frame, ref).argmin(dim=1))
        return self._qmap[1]

    def extra_tables(self, extra, layout, device, dtype):
        key = (layout.signature, tuple(extra["ref_hw"].shape), str(device), str(dtype), self.cfg.time_mode)
        if extra["tables"][0] != key:
            extra["tables"] = (key, frame_tables(self.dm, layout, extra["ref_hw"], device, dtype, self.cfg.time_mode))
        return extra["tables"][1][0]

    def _reference_text(self, base_model, device, dtype, c_crossattn, payload):
        if self.ref_context is None:
            context = comfy.model_management.cast_to_device(c_crossattn, device, dtype)
            return context, payload.get("text_token_tags")
        if self._refined is None:
            raw = self.ref_context.to(device=device, dtype=dtype)
            self._refined = base_model.diffusion_model.preprocess_text_embeds(raw).to("cpu")
        return self._refined.to(device=device, dtype=dtype), self.ref_tags

    def reference_options(self, transformer_options):
        import comfy.patcher_extension

        opts = dict(transformer_options)
        kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        wrappers = opts.get("wrappers")
        if wrappers and kind in wrappers:
            wrappers = dict(wrappers)
            wrappers.pop(kind)
            opts["wrappers"] = wrappers
        replace = opts.get("patches_replace")
        if replace and "dit" in replace:
            replace = dict(replace)
            replace["dit"] = {key: patch for key, patch in replace["dit"].items()
                              if isinstance(patch, SharedBlockPatch) and patch.state is self}
            opts["patches_replace"] = replace
        return opts

    def _velocity_fn(self, base_model, context, payload, transformer_options, eps_a, shift_v, shift_a, device, dtype):
        dm = base_model.diffusion_model
        img_mode = self.is_image_model or eps_a is None
        time_shift_sigma = None
        if not img_mode:
            from comfy.ldm.minimax.model import time_shift_sigma

        def velocity(z, s):
            s = min(max(float(s), MIN_REF_SIGMA), MAX_REF_SIGMA)
            ts = base_model.model_sampling.timestep(torch.tensor([s], device=device)).float()
            opts = self.reference_options(transformer_options)
            self.mode = "invert"
            try:
                if img_mode:
                    out = dm(z.to(device=device, dtype=dtype), ts, context=context, transformer_options=opts,
                             minimax_payload=dict(payload))
                else:
                    sigma_a = float(time_shift_sigma(torch.tensor(s), shift_v, shift_a))
                    audio = (sigma_a * eps_a).to(device=device, dtype=dtype)
                    out = dm([z.to(device=device, dtype=dtype), audio], ts, context=context, transformer_options=opts,
                             minimax_payload=dict(payload))
            finally:
                self.mode = "idle"
            self.inversion_passes += 1
            vid_out = out[0] if isinstance(out, (list, tuple)) else out
            return vid_out.to(device=device, dtype=torch.float32)
        return velocity

    def _reference_noisy(self, holder, x0, eps, sigma, transformer_options, make_velocity, text_key, device):
        cfg = self.cfg
        mode = cfg.ref_inversion
        sample_sigmas = transformer_options.get("sample_sigmas")
        if mode == "off" or sigma <= MIN_REF_SIGMA:
            return (1.0 - sigma) * x0 + sigma * eps
        if sample_sigmas is None:
            self._log_once("inv_no_sigmas", logging.WARNING, "ref_inversion: no sampling schedule found; using plain noise")
            return (1.0 - sigma) * x0 + sigma * eps
        scaled_sigmas = [float(cfg.ref_sigma_scale) * s for s in sample_sigmas.flatten().tolist()]
        grid = inversion_grid(scaled_sigmas, mode, n_steps=cfg.inversion_steps)
        key = (tuple(round(g, 6) for g in grid), mode, round(float(cfg.inversion_gamma), 6), int(cfg.ref_seed), text_key)
        if holder.get("trajectory") is None or holder["trajectory"][0] != key:
            start, passes = time.time(), self.inversion_passes
            latents = invert_reference(x0.to(device), eps.to(device), grid, make_velocity(), mode, cfg.inversion_gamma)
            holder["trajectory"] = (key, grid, [z.to("cpu") for z in latents])
            logging.info(f"{LOG_PREFIX} reference inverted ({mode}, uniform grid 0..{grid[-1]:.3f}, gamma {float(cfg.inversion_gamma):g}): "
                         f"{len(grid) - 1} steps, {self.inversion_passes - passes} model passes, {time.time() - start:.1f} s")
        _, grid, latents = holder["trajectory"]
        return trajectory_at(grid, latents, sigma)

    def _capture_extra_holder(self, holder, seed_offset, base_model, dm, img_mode, x_ndim, sigma, ts, audio,
                              default_ctx, default_tags, ref_payload, velocity_for, transformer_options, key_txt,
                              device, dtype):
        holder["bank"], holder["ref_hw"] = {}, None
        holder["ref_n_frames"], holder["ref_rows_per_frame"] = 1, 0
        if holder["weight"] <= 0.0:
            return
        if holder["context"] is None:
            context_e, tags_e = default_ctx, default_tags
        else:
            if holder["refined"] is None:
                raw = holder["context"].to(device=device, dtype=dtype)
                holder["refined"] = dm.preprocess_text_embeds(raw).to("cpu")
            context_e, tags_e = holder["refined"].to(device=device, dtype=dtype), holder["tags"]
        payload_e = {"seed": ref_payload["seed"]}
        if tags_e is not None:
            payload_e["text_token_tags"] = tags_e
        x0_e = _align_latent_ndim(holder["latent"].to(torch.float32), x_ndim)
        gen_e = torch.Generator("cpu").manual_seed(int(self.cfg.ref_seed) + 7919 + int(seed_offset))
        eps_e = torch.randn(x0_e.shape, generator=gen_e, dtype=torch.float32)
        z_e = self._reference_noisy(holder, x0_e, eps_e, sigma, transformer_options, velocity_for(context_e, payload_e),
                                    key_txt, device).to(device=device, dtype=dtype)
        opts_e = self.reference_options(transformer_options)
        self.capture_into = holder["bank"]
        self.mode = "capture"
        try:
            dm(z_e if img_mode else [z_e, audio], ts, context=context_e, transformer_options=opts_e, minimax_payload=payload_e)
        finally:
            self.mode = "idle"
            self.capture_into = None
        layout_e = opts_e.get("minimax_h3_layout")
        span_e = video_span(layout_e) if layout_e is not None else None
        if span_e is not None and holder["bank"]:
            hw_e, nf_e, rr_e = _extract_ref_grid_info(layout_e, span_e)
            holder["ref_hw"] = hw_e
            holder["ref_n_frames"] = nf_e
            holder["ref_rows_per_frame"] = rr_e

    def ensure_bank(self, base_model, x, c_crossattn, transformer_options, kwargs):
        cond_or_uncond = transformer_options.get("cond_or_uncond") or []
        sigma = max(float(self.cfg.ref_sigma_scale) * self.sigma, MIN_REF_SIGMA)
        key = (round(sigma, 6), None if self.ref_context is not None else tuple(cond_or_uncond))
        if key == self.bank_key and self.bank:
            return
        dm = base_model.diffusion_model
        img_mode = self.is_image_model or is_h3_image_model(base_model)
        self.is_image_model = img_mode
        shapes = kwargs.get("latent_shapes") or getattr(base_model, "latent_shapes", None)
        x_vid = latent_video(x, shapes)
        x_ndim = int(x_vid.ndim) if torch.is_tensor(x_vid) else (4 if img_mode else 5)
        device = x_vid.device if torch.is_tensor(x_vid) else x.device
        dtype = base_model.get_dtype_inference()
        payload = kwargs.get("minimax_payload") or {}
        context, tags = self._reference_text(base_model, device, dtype, c_crossattn, payload)
        ref_payload = {"seed": int(payload.get("seed", 0))}
        if tags is not None:
            ref_payload["text_token_tags"] = tags

        x0 = _align_latent_ndim(self.ref_latent.to(torch.float32), x_ndim)
        gen = torch.Generator("cpu").manual_seed(int(self.cfg.ref_seed) + 7919)
        eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)
        shift_v = shift_a = 1.0
        eps_a = audio = None
        if not img_mode:
            from comfy.ldm.minimax.model import time_shift_sigma
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", dm.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", dm.sigma_shift_audio))
            sigma_a = float(time_shift_sigma(torch.tensor(max(sigma, 1e-6)), shift_v, shift_a))
            eps_a = torch.randn((1, dm.audio_latents_dim, 2, REF_AUDIO_T), generator=gen, dtype=torch.float32)
            audio = (sigma_a * eps_a).to(device=device, dtype=dtype)
        ts = base_model.model_sampling.timestep(torch.tensor([sigma], device=device)).float()

        def velocity_for(ctx, pl):
            return lambda: self._velocity_fn(base_model, ctx, pl, transformer_options, eps_a, shift_v, shift_a,
                                             device, dtype)
        z = self._reference_noisy(self.inversion, x0, eps, sigma, transformer_options, velocity_for(context, ref_payload),
                                  key[1], device).to(device=device, dtype=dtype)

        opts = self.reference_options(transformer_options)
        self.bank = {}
        self.qbank = {}
        self.bank_key = None
        self.mode = "capture"
        try:
            dm_in = z if img_mode else [z, audio]
            dm(dm_in, ts, context=context, transformer_options=opts, minimax_payload=ref_payload)
        finally:
            self.mode = "idle"
        layout = opts.get("minimax_h3_layout")
        span = video_span(layout) if layout is not None else None
        if span is None or not self.bank:
            self._log_once("no_bank", logging.WARNING,
                           "the reference stream produced no keys/values; the patch is a no-op. "
                           "Update ComfyUI to v0.38.0 or newer.")
            self.bank = {}
            return
        self.ref_hw, self.ref_n_frames, self.ref_rows_per_frame = _extract_ref_grid_info(layout, span)
        if self.ref_mask is not None:
            rm = map_mask_to_ref_rows(self.ref_mask, self.ref_hw)
            if rm is not None and float(rm.min().item()) > 0.99:
                self._log_once("full_mask", logging.WARNING,
                               "subject_mask covers ~100% of the style image; ignoring mask to avoid empty softmax")
                self.ref_row_mask = None
            else:
                self.ref_row_mask = rm
                if rm is not None:
                    frac = float((rm > 0.5).float().mean().item()) * 100.0
                    self._log_once("ref_mask", logging.INFO,
                                   f"subject_mask mapped to {rm.numel()} reference rows ({frac:.1f}% masked, "
                                   f"bias {float(self.cfg.subject_mask_bias):g})")
        self.bank_key = key
        for n, extra in enumerate(self.extra):
            self._capture_extra_holder(
                extra, 101 * (n + 1), base_model, dm, img_mode, x_ndim, sigma, ts, audio,
                context, tags, ref_payload, velocity_for, transformer_options, key[1], device, dtype,
            )
        if self.anti_ref is not None and float(self.cfg.anti_ref_strength) > 0.0:
            self._capture_extra_holder(
                self.anti_ref, 99991, base_model, dm, img_mode, x_ndim, sigma, ts, audio,
                context, tags, ref_payload, velocity_for, transformer_options, key[1], device, dtype,
            )
            if self.anti_ref.get("ref_hw") is not None:
                self._log_once(
                    "anti_ref", logging.INFO,
                    f"anti-reference repulsion {float(self.cfg.anti_ref_strength):g} "
                    f"({self.cfg.anti_ref_mode}, until progress {float(self.cfg.anti_ref_end_percent):g})"
                )
        if self.extra:
            weights = [self.weight] + [e["weight"] if e["ref_hw"] is not None else 0.0 for e in self.extra]
            self._log_once("extra", logging.INFO, f"{len(weights)} style references, weights {weights}")
        anim_note = (f", animated {self.ref_n_frames} frames ({self.cfg.animated_ref_mode}, "
                     f"speed {float(self.cfg.animated_ref_speed):g})" if self.ref_n_frames > 1 else "")
        self._log_once("bank", logging.INFO,
                       f"reference stream: {span[1] - span[0]} rows ({self.ref_rows_per_frame}/frame) banked from "
                       f"{len(self.bank)} blocks{anim_note} "
                       f"(text {'own prompt' if self.ref_context is not None else 'video prompt'}, "
                       f"time_mode {self.cfg.time_mode}, reference sigma {sigma:.3f} at video sigma {self.sigma:.3f})")

    def apply_model_wrapper(self, executor, x, t, c_concat=None, c_crossattn=None, control=None,
                            transformer_options={}, **kwargs):
        if self.mode != "idle":
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        self.update(transformer_options, t)
        self.gate_rows = None
        self.source_vis_rows = None
        if self.active:
            self.ensure_bank(executor.class_obj, x, c_crossattn, transformer_options, kwargs)
            if self.stream_head_weights is not None:
                active_pct = float((self.stream_head_weights > 0.01).float().mean().item()) * 100.0
                self._log_once("head_stream", logging.INFO,
                               f"per-head Shared Attention active: {active_pct:.1f}% heads receiving share "
                               f"(mean mult {float(self.stream_head_weights.mean().item()):.2f}, "
                               f"max mult {float(self.stream_head_weights.max().item()):.2f})")
            if float(self.cfg.v_shuffle) > 0.0:
                self._log_once("v_shuffle", logging.INFO,
                               f"SuRe V-shuffle {float(self.cfg.v_shuffle):g} (until progress {float(self.cfg.v_shuffle_end):g})")
            if float(self.cfg.ref_temp_start) != 1.0 or float(self.cfg.ref_temp_end) != 1.0:
                self._log_once("ref_temp", logging.INFO,
                               f"reference attention temperature {float(self.cfg.ref_temp_start):g} -> {float(self.cfg.ref_temp_end):g}")
            if self.cfg.nope_scale_points or self.cfg.time_scale_points:
                self._log_once("nope_time_pts", logging.INFO,
                               f"scheduled non-spatial key scales: nope={self.cfg.nope_scale_points or self.cfg.nope_scale}, "
                               f"time={self.cfg.time_scale_points or self.cfg.time_scale}")
        inject = self.active and bool(self.bank)
        scale = float(self.cfg.guidance)
        s_ortho, g_low, g_mid, g_high, vel_active = vel_guidance_params(self.cfg, self.progress)
        payload_now = kwargs.get("minimax_payload") or {}
        tags_now = payload_now.get("text_token_tags")
        active_span = self._resolve_style_span(payload_now, tags_now, transformer_options)
        has_pic_tokens = picture_rows(tags_now, span=active_span) is not None
        need_plain = (
            (inject and (scale != 1.0 or vel_active))
            or (self.active and vel_active and bool(self.cfg.vel_guidance_strip_picture) and has_pic_tokens)
        )
        plain = None
        if need_plain:
            if vel_active and self.cfg.vel_guidance_strip_picture:
                c_plain, plain_kwargs, n_stripped = strip_picture_conditioning(c_crossattn, kwargs, span=active_span)
            else:
                c_plain, plain_kwargs, n_stripped = c_crossattn, kwargs, 0
            self.mode = "idle"
            self.gate_rows = None
            plain = executor(x, t, c_concat, c_plain, control, transformer_options, **plain_kwargs)
            if vel_active:
                self._log_once(
                    "vel_guidance", logging.INFO,
                    f"velocity guidance active (ortho={float(self.cfg.ortho_strength):g} {self.cfg.ortho_mode} "
                    f"until {float(self.cfg.ortho_end_percent):g}; band mid={float(self.cfg.band_mid_start):g}, "
                    f"low={float(self.cfg.band_low_gain):g}, high={float(self.cfg.band_high_gain):g} "
                    f"until {float(self.cfg.band_end_percent):g}; stripped {n_stripped} <Picture 1> tokens in plain pass)"
                )
            elif scale != 1.0:
                self._log_once("guidance", logging.INFO,
                               f"style guidance {scale:g}: two passes per step (stripped {n_stripped} vision tokens in plain)")

        if bool(self.cfg.cut_ref_video_vision) and float(self.cfg.ref_video_end_percent) < 1.0:
            self.source_vis_rows = source_vision_rows(tags_now, style_span=active_span)
        else:
            self.source_vis_rows = None

        need_gate = (
            self.pic_head_keep is not None
            or self.cfg.picture_blocks is not None
            or self.cfg.picture_text_blocks is not None
        )
        if need_gate and self.progress <= float(self.cfg.picture_gate_end_percent):
            self.gate_rows = picture_rows(tags_now, span=active_span)
            if self.gate_rows is not None:
                if self.pic_head_keep is not None:
                    open_pct = float((self.pic_head_keep > 0.5).float().mean().item()) * 100.0
                    self._log_once("head_gate", logging.INFO,
                                   f"per-head <Picture 1> gate (until {float(self.cfg.picture_gate_end_percent):g}): "
                                   f"{self.gate_rows.numel()} vision tokens; {open_pct:.1f}% heads open, "
                                   f"{100.0 - open_pct:.1f}% heads sliced out (O(N) FlashAttention)")
                else:
                    self._log_once("gate", logging.INFO,
                                   f"picture-token gate (until {float(self.cfg.picture_gate_end_percent):g}, "
                                   f"bias {float(self.cfg.picture_gate_bias):g}): {self.gate_rows.numel()} picture tokens; "
                                   f"video blocks {'all' if self.cfg.picture_blocks is None else sorted(self.cfg.picture_blocks)}, "
                                   f"text blocks {'all' if self.cfg.picture_text_blocks is None else sorted(self.cfg.picture_text_blocks)}")
        self.mode = "inject" if inject else "idle"
        self.share = {}
        self.peak = {}
        self.natural = {}
        try:
            out = executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            shapes = kwargs.get("latent_shapes") or getattr(executor.class_obj, "latent_shapes", None)
            if plain is not None:
                if vel_active:
                    out = filter_style_delta(plain, out, self.cfg, self.progress, shapes, scale=scale)
                    if self.cfg.debug:
                        logging.info(
                            f"{LOG_PREFIX} sigma {self.sigma:.3f} progress {self.progress:.2f} "
                            f"vel_guidance: ortho={s_ortho:.2f} ({self.cfg.ortho_mode}), "
                            f"band=(low={g_low:.2f}, mid={g_mid:.2f}, high={g_high:.2f})"
                        )
                else:
                    out = guide(plain, out, scale, shapes)

            # Priority 3 (two_pass_cfg mode): extra pass guided toward anti-ref, repelled via CFG
            anti_s = float(self.cfg.anti_ref_strength)
            if (inject and anti_s > 0.0 and self.cfg.anti_ref_mode == "two_pass_cfg"
                    and self.anti_ref is not None and self.anti_ref.get("bank")
                    and self.progress <= float(self.cfg.anti_ref_end_percent)):
                self.mode = "inject_anti"
                try:
                    anti_out = executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
                finally:
                    self.mode = "inject"
                if self.target_mask is not None:
                    v_pos = latent_video(out, shapes)
                    v_ant = latent_video(anti_out, shapes)
                    nt = int(v_pos.shape[2]) if v_pos.ndim == 5 else 1
                    m_thw = _resample_target_mask_thw(
                        self.target_mask, nt, int(v_pos.shape[-2]), int(v_pos.shape[-1]),
                        invert=bool(self.cfg.target_mask_invert),
                        feather=float(self.cfg.target_mask_feather),
                        outside_scale=float(self.cfg.target_mask_outside_scale),
                    ).to(device=v_pos.device, dtype=v_pos.dtype)
                    m_lat = m_thw.view(1, 1, nt, v_pos.shape[-2], v_pos.shape[-1]) if v_pos.ndim == 5 else m_thw.view(1, 1, v_pos.shape[-2], v_pos.shape[-1])
                    v_new = v_pos + (anti_s * m_lat) * (v_pos - v_ant)
                    out = with_latent_video(out, v_new.to(v_pos.dtype), shapes)
                else:
                    out = guide(anti_out, out, 1.0 + anti_s, shapes)

            w = float(self.cfg.nvqg)
            if inject and w > 0.0 and self.progress <= float(self.cfg.nvqg_end_percent):
                self.leak = self.cfg.nvqg_leak
                if self.leak == "head_contrast" and self.stream_head_weights is None and self.pic_head_keep is None:
                    self._log_once("hc_fallback", logging.WARNING,
                                   "nvqg_leak='head_contrast' without an active head profile behaves like 'freq_contrast'")
                try:
                    leak = executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
                finally:
                    self.leak = None
                out = guide(leak, out, 1.0 + w, shapes)
                detail = ""
                if self.cfg.nvqg_leak == "high_share":
                    detail = f", share {self.cfg.nvqg_share:g}"
                elif self.cfg.nvqg_leak in ("freq_contrast", "head_contrast"):
                    detail = f", high {self.cfg.nvqg_high_scale:g}, nope {self.cfg.nvqg_nope_scale:g}"
                self._log_once("nvqg", logging.INFO,
                               f"NVQG {w:g} ({self.cfg.nvqg_leak}{detail}, until progress {float(self.cfg.nvqg_end_percent):g}): "
                               "one extra pass per active step")
            c = float(self.cfg.color_calibration) * adain_ramp(self.cfg.color_calibration_schedule, self.progress)
            if self.active and c > 0.0 and self.ref_latent is not None:
                video = latent_video(out, shapes)
                cal = color_calibrate(
                    video, self.ref_latent, c,
                    ref_mask=self.ref_mask,
                    target_mask=self.target_mask,
                    target_mask_invert=bool(self.cfg.target_mask_invert),
                    target_mask_feather=float(self.cfg.target_mask_feather),
                    target_mask_outside_scale=float(self.cfg.target_mask_outside_scale),
                    preserve_luma=float(self.cfg.preserve_luma),
                )
                out = with_latent_video(out, cal, shapes)
                self._log_once("calib", logging.INFO,
                               f"colour calibration {float(self.cfg.color_calibration):g} "
                               f"({self.cfg.color_calibration_schedule}"
                               f"{', preserve_luma ' + format(float(self.cfg.preserve_luma), 'g') if float(self.cfg.preserve_luma) > 0 else ''})")
            return out
        finally:
            self.mode = "idle"
            self.leak = None
            self.source_vis_rows = None
            if self.share:
                shares = "  ".join(f"b{i}={s:.3f}" for i, s in sorted(self.share.items()))
                peaks = "  ".join(f"b{i}={s:.3f}" for i, s in sorted(self.peak.items()))
                natural = ""
                if self.natural:
                    natural = "  |  uncapped joint share: " + "  ".join(
                        f"b{i}={s:.3f}" for i, s in sorted(self.natural.items()))
                logging.info(f"{LOG_PREFIX} sigma {self.sigma:.3f} progress {self.progress:.2f} "
                             f"reference attention share: {shares}  |  peak: {peaks}{natural}")

    def _resolve_style_span(self, payload, tags, transformer_options):
        """Return `(start, end)` of the style picture tokens inside `tags`, or None if all vision tokens apply."""
        explicit = payload.get("h3_style_token_span") if isinstance(payload, dict) else None
        if explicit is not None:
            return explicit
        if self.style_token_span is None:
            return None
        cond_or_uncond = transformer_options.get("cond_or_uncond") or []
        if cond_or_uncond and 0 not in cond_or_uncond:
            return (0, 0)
        if tags is not None and self.style_cond_len is not None:
            seq_len = int(tags.shape[-1])
            if seq_len != int(self.style_cond_len):
                return (0, 0)
        return self.style_token_span

    def _log_once(self, key, level, message):
        if key not in self.logged:
            self.logged.add(key)
            logging.log(level, f"{LOG_PREFIX} {message}")


# ---------------------------------------------------------------------------
# block patch
# ---------------------------------------------------------------------------

class SharedBlockPatch:
    def __init__(self, state, attn_module, index, previous=None, share_here=True):
        self.state = state
        self.attn = attn_module
        self.index = index
        self.previous = previous
        self.share_here = share_here

    def gated(self):
        st = self.state
        if st.leak in ("freq_contrast", "head_contrast"):
            return False
        if st.gate_rows is None:
            return False
        if st.pic_head_keep is not None:
            return st.block_pic_keep(self.index, self.attn.heads) is not None
        return st.cfg.picture_blocks is not None and self.index not in st.cfg.picture_blocks

    def text_gated(self):
        st = self.state
        if st.leak in ("freq_contrast", "head_contrast"):
            return False
        if st.gate_rows is None:
            return False
        if st.pic_head_keep is not None and st.cfg.head_pic_gate_text:
            return st.block_pic_keep(self.index, self.attn.heads) is not None
        return st.cfg.picture_text_blocks is not None and self.index not in st.cfg.picture_text_blocks

    def ref_cut_here(self):
        cfg = self.state.cfg
        if float(cfg.ref_video_end_percent) >= 1.0 or self.state.mode not in ("idle", "inject", "inject_anti"):
            return False
        if cfg.ref_video_blocks is not None and self.index not in cfg.ref_video_blocks:
            return False
        return ref_video_keep(cfg, self.state.progress) < 1.0

    def __call__(self, args, extra_args):
        mode = self.state.mode
        if mode == "capture":
            args = dict(args)
            args["attention"] = self._capture
            return extra_args["original_block"](args)
        if mode == "invert":
            return extra_args["original_block"](args)
        if mode in ("inject", "inject_anti") and self.index in self.state.bank:
            args = dict(args)
            args["attention"] = self._shared
        elif self.gated() or self.text_gated() or self.ref_cut_here():
            args = dict(args)
            args["attention"] = self._gated
        if self.previous is not None:
            return self.previous(args, extra_args)
        return extra_args["original_block"](args)

    def _capture(self, h, rope_freqs=None, transformer_options={}):
        attn = self.attn
        layout = transformer_options.get("minimax_h3_layout")
        span = video_span(layout) if self.share_here and layout is not None else None
        if span is not None:
            ra, rb = span
            heads, head_dim = attn.heads, attn.head_dim
            _, k, v = attn.qkv_proj(h[ra:rb]).split(heads * head_dim, dim=-1)
            k = k.reshape(rb - ra, heads, head_dim)
            kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device).to(k.dtype)
            kn = F.rms_norm(k, (head_dim,), weight=kw, eps=attn.k_norm.eps)
            target = self.state.bank if self.state.capture_into is None else self.state.capture_into
            entry = (kn.to("cpu"), v.reshape(rb - ra, heads, head_dim).to("cpu"))
            cfg = self.state.cfg
            if cfg.nvqg > 0.0 and cfg.nvqg_leak == "query_swap" and self.state.capture_into is None:
                q = attn.qkv_proj(h[ra:rb]).split(heads * head_dim, dim=-1)[0].reshape(rb - ra, heads, head_dim)
                qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device).to(q.dtype)
                self.state.qbank[self.index] = F.rms_norm(q, (head_dim,), weight=qw, eps=attn.q_norm.eps).to("cpu")
            adain_here = (
                self.state.cfg.output_adain > 0.0
                and rope_freqs is not None
                and (self.state.cfg.output_adain_blocks is None or self.index in self.state.cfg.output_adain_blocks)
            )
            if adain_here:
                q, k, v_all = self._qkv(h, rope_freqs)
                out = _sdpa(attn, q, k, v_all, transformer_options)
                stat_w = None
                if self.state.capture_into is None and self.state.ref_mask is not None:
                    rm = map_mask_to_ref_rows(self.state.ref_mask, _spatial_hw(layout.position_ids[ra:rb].cpu()))
                    if rm is not None and float((1.0 - rm).sum().item()) > 1e-3:
                        stat_w = 1.0 - rm
                target[self.index] = entry + (channel_stats(out[0, ra:rb], weights=stat_w),)
                return attn.out_proj(out.squeeze(0))
            target[self.index] = entry
        return attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)

    def _qkv(self, h, rope_freqs):
        attn = self.attn
        s = h.shape[0]
        heads, head_dim = attn.heads, attn.head_dim
        q, k, v = attn.qkv_proj(h).split(heads * head_dim, dim=-1)
        v = v.view(s, heads, head_dim)
        q = q.view(1, s, heads, head_dim)
        k = k.view(1, s, heads, head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        return q[0], k[0], v

    def _output_adain(self, out, va, spans, t_mask=None):
        st = self.state
        cfg = st.cfg
        strength = float(cfg.output_adain) * adain_ramp(cfg.output_adain_schedule, st.progress)
        if strength <= 0.0 or st.leak is not None or st.mode == "inject_anti" or not spans:
            return out
        if cfg.output_adain_blocks is not None and self.index not in cfg.output_adain_blocks:
            return out
        parts = []
        banked = st.bank.get(self.index)
        if banked is not None and len(banked) > 2 and st.weight > 0.0:
            parts.append((banked[2][0], banked[2][1], float(st.weight)))
        if st.cfg.share_mode == "fixed":
            for extra in st.extra:
                b = extra["bank"].get(self.index)
                if b is not None and len(b) > 2 and extra["ref_hw"] is not None and extra["weight"] > 0.0:
                    parts.append((b[2][0], b[2][1], float(extra["weight"])))
        if not parts:
            st._log_once("adain_none", logging.WARNING, "output_adain is on but no reference statistics were banked")
            return out
        mean, var = parts[0][:2] if len(parts) == 1 else mix_channel_stats(parts)
        mean, var = mean.to(out.device), var.to(out.device)
        pl = float(cfg.preserve_luma)
        st._log_once("adain", logging.INFO,
                     f"output AdaIN {float(cfg.output_adain):g} ({cfg.output_adain_schedule}, {cfg.output_adain_scope}, "
                     f"{cfg.output_adain_mode}{', preserve_luma ' + format(pl, 'g') if pl > 0 else ''}, "
                     f"blocks {'all patched' if cfg.output_adain_blocks is None else sorted(cfg.output_adain_blocks)}) "
                     f"toward {len(parts)} style reference(s)")
        a0, b1 = spans[0][0], spans[-1][1]
        if cfg.output_adain_scope == "spatial_only":
            out[0, a0:b1] = adain_spatial_only(
                out[0, a0:b1], len(spans), mean, var, strength,
                mode=cfg.output_adain_mode, weights=t_mask, preserve_luma=pl,
            )
        elif cfg.output_adain_scope == "whole_clip":
            out[0, a0:b1] = adain_rows(
                out[0, a0:b1], mean, var, strength,
                mode=cfg.output_adain_mode, weights=t_mask, preserve_luma=pl,
            )
        else:
            for a, b in spans:
                wf = t_mask[a - va:b - va] if t_mask is not None else None
                out[0, a:b] = adain_rows(
                    out[0, a:b], mean, var, strength,
                    mode=cfg.output_adain_mode, weights=wf, preserve_luma=pl,
                )
        return out

    def _slice_ref_frame(self, kn_all, v_all, n_ref_frames, rows_per_frame, target_f, n_target_frames):
        """Slice frame `rf` from an animated multi-frame reference bank, or return full tensors for 1-frame ref."""
        if n_ref_frames <= 1 or rows_per_frame <= 0 or kn_all.shape[0] < n_ref_frames * rows_per_frame:
            return kn_all, v_all
        cfg = self.state.cfg
        rf = map_ref_frame_index(
            target_f, n_target_frames, n_ref_frames,
            mode=cfg.animated_ref_mode, speed=cfg.animated_ref_speed,
            offset=cfg.animated_ref_offset, seed=cfg.ref_seed,
        )
        ra = rf * rows_per_frame
        rb = ra + rows_per_frame
        return kn_all[ra:rb], v_all[ra:rb]

    def _shared(self, h, rope_freqs=None, transformer_options={}):
        st = self.state
        attn = self.attn
        layout = transformer_options.get("minimax_h3_layout")
        span = video_span(layout) if layout is not None else None
        is_anti_pass = (st.mode == "inject_anti")
        if is_anti_pass and st.anti_ref is not None and self.index in st.anti_ref["bank"]:
            banked = st.anti_ref["bank"].get(self.index)
            ref_n_frames = int(st.anti_ref.get("ref_n_frames", 1))
            ref_rows_pf = int(st.anti_ref.get("ref_rows_per_frame", 0))
        else:
            banked = st.bank.get(self.index)
            ref_n_frames = int(st.ref_n_frames)
            ref_rows_pf = int(st.ref_rows_per_frame)
        s = h.shape[0]
        if rope_freqs is None or span is None or span[1] != s or banked is None:
            return attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        va = span[0]

        heads, head_dim = attn.heads, attn.head_dim
        q, k, v = attn.qkv_proj(h).split(heads * head_dim, dim=-1)
        v = v.view(s, heads, head_dim)
        q = q.view(1, s, heads, head_dim)
        k = k.view(1, s, heads, head_dim)
        composer = (bool(st.cfg.composer) and st.leak is None and not is_anti_pass and st.cfg.share_mode == "fixed")
        use_pdr = (
            bool(st.cfg.pdr_no_rope)
            and not composer
            and st.cfg.share_mode == "fixed"
            and st.leak not in ("freq_contrast", "head_contrast")
        )
        use_acr = (
            bool(st.cfg.acr_enabled)
            and not composer
            and not is_anti_pass
            and st.leak is None
            and st.cfg.share_mode == "fixed"
            and st.progress <= float(st.cfg.acr_end_percent)
            and (st.cfg.acr_blocks is None or self.index in st.cfg.acr_blocks)
        )
        k_raw_vid = k[0, va:].clone() if composer and float(st.cfg.composer_key_adain) > 0.0 else None
        q_raw_vid = q[0, va:].clone() if use_pdr else None
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q, k = q[0], k[0]

        qn_vid = None
        if q_raw_vid is not None:
            qn_vid = F.rms_norm(q_raw_vid, (head_dim,), weight=qw.to(q_raw_vid.dtype), eps=attn.q_norm.eps)
            del q_raw_vid
        kn_ref = banked[0].to(device=k.device, dtype=k.dtype)
        if k_raw_vid is not None:
            kn_vid = F.rms_norm(k_raw_vid, (head_dim,), weight=kw.to(k_raw_vid.dtype), eps=attn.k_norm.eps)
            if st.cfg.debug and "composer_rope_check" not in st.logged:
                diff = (apply_partial_rope(kn_vid, rope_freqs[:, va:s], rot).float() - k[va:].float()).abs().max()
                rel = float(diff) / max(float(k[va:].float().abs().max()), 1e-6)
                st._log_once("composer_rope_check", logging.INFO,
                             f"StyleComposer key alignment: re-rotated keys match the model's own keys to "
                             f"{float(diff):.2e} ({rel * 100:.2f}% of the largest key; under ~1% is bf16 rounding)")
            aligned = key_adain(kn_vid, kn_ref, st.cfg.composer_key_adain)
            k[va:] = apply_partial_rope(aligned, rope_freqs[:, va:s], rot).to(k.dtype)
            del kn_vid, aligned, k_raw_vid
        v_ref = banked[1].to(device=v.device, dtype=v.dtype)
        if is_anti_pass and st.anti_ref is not None and st.anti_ref.get("ref_hw") is not None:
            tables = st.extra_tables(st.anti_ref, layout, h.device, rope_freqs.dtype)
            _, rows, n_frames = st.tables(layout, h.device, rope_freqs.dtype)
        else:
            tables, rows, n_frames = st.tables(layout, h.device, rope_freqs.dtype)
        temp = ref_temp_at(st.cfg, st.progress, st.leak)
        scale = st.scale_vector(head_dim, rot).to(device=k.device, dtype=k.dtype)
        if temp != 1.0:
            scale = scale / temp
        v_shuf = v_shuffle_strength(st.cfg, st.progress, st.leak)
        ref_mask_bias = None if is_anti_pass else st.ref_key_bias(k.device, k.dtype)
        t_mask = st.target_row_mask(layout, va, s, k.device, k.dtype)
        measure = st.cfg.debug and self.index in DEBUG_BLOCKS and st.leak is None and not is_anti_pass
        frames = [(va + f * rows, va + (f + 1) * rows) for f in range(n_frames)]

        if st.leak == "query_swap":
            qn_ref = st.qbank.get(self.index)
            if qn_ref is None:
                return attn.out_proj(self._native(q, k, v, va, transformer_options, t_mask=t_mask).squeeze(0))
            idx = st.query_map(layout, va, rows).to(q.device)
            q_leak = q.clone()
            q_res = qn_ref[:ref_rows_pf if ref_rows_pf > 0 else qn_ref.shape[0]].to(device=q.device, dtype=q.dtype)[idx]
            for a, b in frames:
                q_leak[a:b] = apply_partial_rope(q_res, rope_freqs[:, a:b], rot).to(q.dtype)
            return attn.out_proj(self._native(q_leak, k, v, va, transformer_options, t_mask=t_mask).squeeze(0))

        if st.cfg.share_mode == "fixed" or st.leak == "high_share":
            alpha = float(st.cfg.nvqg_share) if st.leak == "high_share" else share_at(st.cfg, st.progress)
            alpha = min(max(alpha, 0.0), 1.0)
            out = self._native(q, k, v, va, transformer_options, t_mask=t_mask)
            pm = preserve_motion_at(st.cfg, st.progress)
            head_w = None if st.leak == "high_share" else st.block_stream_weights(self.index, heads)
            hotspot = composer and st.cfg.composer_share == "fixed_hotspot"
            if composer and not hotspot:
                alpha = 1.0
            if head_w is not None:
                alpha_h = (alpha * head_w).clamp(0.0, 1.0 if composer and not hotspot else float(st.cfg.head_max_share))
                if float(alpha_h.max().item()) <= 1e-6:
                    if measure:
                        st.share[self.index] = 0.0
                        st.peak[self.index] = 0.0
                    return attn.out_proj(self._output_adain(out, va, frames, t_mask=t_mask).squeeze(0))
                alpha_vec = alpha_h.to(device=out.device, dtype=out.dtype).view(1, 1, heads, 1)
                mean_alpha = float(alpha_h.mean().item())
            else:
                alpha_vec = None
                mean_alpha = alpha

            if mean_alpha > 0.0:
                any_anim = (ref_n_frames > 1) or any(int(e.get("ref_n_frames", 1)) > 1 for e in st.extra)
                spans = [(va, s)] if ((len(tables) == 1 or use_pdr) and not any_anim and not use_acr and not composer) else frames
                if use_pdr:
                    st._log_once("styleidpp_pdr", logging.INFO,
                                 f"StyleID++ PDR active: injection-only RoPE removal on cross-image Q/K"
                                 f"{' (temp ' + format(float(temp), 'g') + ')' if temp != 1.0 else ''}")
                if use_acr:
                    st._log_once("styleidpp_acr", logging.INFO,
                                 f"StyleID++ ACR active: kq={int(st.cfg.acr_kappa_q)}, ks={int(st.cfg.acr_kappa_s)}, "
                                 f"lambda_self={float(st.cfg.acr_lambda_self):g}, lambda_aff={float(st.cfg.acr_lambda_aff):g}, "
                                 f"temporal={bool(st.cfg.acr_temporal_neighbors)}, chunk={int(st.cfg.acr_head_chunk)}, "
                                 f"blocks={'all' if st.cfg.acr_blocks is None else _block_text(st.cfg.acr_blocks)}")
                refs = [(kn_ref, v_ref, tables, float(st.weight), ref_mask_bias, ref_n_frames, ref_rows_pf)]
                if not is_anti_pass:
                    for extra in st.extra:
                        banked_e = extra["bank"].get(self.index)
                        if banked_e is None or extra["ref_hw"] is None or extra["weight"] <= 0.0:
                            continue
                        refs.append((
                            banked_e[0].to(device=k.device, dtype=k.dtype),
                            banked_e[1].to(device=v.device, dtype=v.dtype),
                            st.extra_tables(extra, layout, h.device, rope_freqs.dtype),
                            float(extra["weight"]),
                            None,
                            int(extra.get("ref_n_frames", 1)),
                            int(extra.get("ref_rows_per_frame", 0)),
                        ))
                total = sum(w for _, _, _, w, _, _, _ in refs if w > 0.0)
                if total <= 0.0:
                    return attn.out_proj(self._output_adain(out, va, frames, t_mask=t_mask).squeeze(0))

                # Optional single-pass fast anti-reference repulsion
                fast_anti = (
                    not is_anti_pass
                    and st.leak is None
                    and st.anti_ref is not None
                    and st.cfg.anti_ref_mode == "single_pass_fast"
                    and float(st.cfg.anti_ref_strength) > 0.0
                    and st.progress <= float(st.cfg.anti_ref_end_percent)
                    and st.anti_ref.get("ref_hw") is not None
                    and self.index in st.anti_ref["bank"]
                )
                if fast_anti:
                    ab = st.anti_ref["bank"][self.index]
                    kn_anti_all = ab[0].to(device=k.device, dtype=k.dtype)
                    v_anti_all = ab[1].to(device=v.device, dtype=v.dtype)
                    anti_tables = st.extra_tables(st.anti_ref, layout, h.device, rope_freqs.dtype)
                    anti_nf = int(st.anti_ref.get("ref_n_frames", 1))
                    anti_rr = int(st.anti_ref.get("ref_rows_per_frame", 0))
                    if anti_nf > 1 and len(spans) == 1:
                        spans = frames

                sr0 = ref_rows_pf if ref_n_frames > 1 and ref_rows_pf > 0 else kn_ref.shape[0]
                k_cat = v_ind = comp_mask = None
                if composer:
                    k_cat = torch.cat((k, k.new_empty(sr0, heads, head_dim)))
                    v_ind = torch.zeros((s + sr0, heads, head_dim), device=v.device, dtype=v.dtype)
                    v_ind[s:] = 1.0
                    bias = float(st.cfg.ref_bias)
                    gate_block = st.pic_head_keep is None and self.gated()
                    if bias != 0.0 or ref_mask_bias is not None or gate_block:
                        comp_mask = torch.zeros(1, s + sr0, device=k.device, dtype=k.dtype)
                        comp_mask[:, s:] = bias
                        if ref_mask_bias is not None:
                            comp_mask[:, s:] = comp_mask[:, s:] + ref_mask_bias
                        if gate_block:
                            comp_mask[:, st.gate_rows.to(k.device)] = float(st.cfg.picture_gate_bias)
                    cap = composer_cap(st.cfg, st.progress)
                    if hotspot:
                        st._log_once("composer_hot", logging.INFO,
                                     f"StyleComposer hot-spot share: fixed ref_share scaled down over "
                                     f"{float(st.cfg.composer_hot_ratio):g}x (floor {float(st.cfg.composer_hot_floor):g}); "
                                     f"key AdaIN {float(st.cfg.composer_key_adain):g}")
                    else:
                        st._log_once("composer", logging.INFO,
                                     f"StyleComposer texture route: key AdaIN {float(st.cfg.composer_key_adain):g}, "
                                     f"caps {float(st.cfg.composer_cap_early):g}/{float(st.cfg.composer_cap_mid):g}/{float(st.cfg.composer_cap_late):g}")

                # Precompute per-frame dominant style peaks when temporal ACR is enabled on multi-frame video
                acr_temp_peaks = None
                acr_ref_fids = None
                if use_acr and bool(st.cfg.acr_temporal_neighbors) and len(spans) > 1:
                    acr_temp_peaks = []
                    acr_ref_fids = []
                    for n, (kn_i, v_i, tables_i, w_i, m_i, nf_i, rr_i) in enumerate(refs):
                        if w_i <= 0.0:
                            acr_temp_peaks.append(None)
                            acr_ref_fids.append(None)
                            continue
                        pks_n, fids_n = [], []
                        for f_t, (a_t, b_t) in enumerate(spans):
                            rf_idx = (
                                map_ref_frame_index(
                                    f_t, n_frames, nf_i,
                                    mode=st.cfg.animated_ref_mode, speed=st.cfg.animated_ref_speed,
                                    offset=st.cfg.animated_ref_offset, seed=st.cfg.ref_seed,
                                ) if nf_i > 1 else 0
                            )
                            fids_n.append(rf_idx)
                            kn_tf, _ = self._slice_ref_frame(kn_i, v_i, nf_i, rr_i, f_t, n_frames)
                            k_tf = (
                                (kn_tf / temp if temp != 1.0 else kn_tf) if use_pdr
                                else apply_partial_rope(kn_tf, tables_i[min(f_t, len(tables_i) - 1)], rot) * scale
                            )
                            q_st_t = qn_vid[a_t - va:b_t - va] if use_pdr else q[a_t:b_t]
                            pks_n.append(acr_dominant_peaks(q_st_t, k_tf, ref_mask_bias=m_i, head_chunk=st.cfg.acr_head_chunk))
                        acr_temp_peaks.append(pks_n)
                        acr_ref_fids.append(fids_n)

                static = None
                for f, (a, b) in enumerate(spans):
                    tb0 = tables[min(f, len(tables) - 1)]
                    kn0_f, v0_f = self._slice_ref_frame(kn_ref, v_ref, ref_n_frames, ref_rows_pf, f, n_frames)
                    if v_shuf > 0.0:
                        v0_f = v_shuffle_apply(v0_f, st.v_perm(v0_f.shape[0], v0_f.device), v_shuf)
                    if use_pdr:
                        k_ref = (kn0_f / temp) if temp != 1.0 else kn0_f
                    else:
                        k_ref = apply_partial_rope(kn0_f, tb0, rot) * scale
                    q_style_f = qn_vid[a - va:b - va] if use_pdr else q[a:b]
                    ref_out = None
                    for n, (kn_i, v_i, tables_i, w_i, m_i, nf_i, rr_i) in enumerate(refs):
                        if w_i <= 0.0:
                            continue
                        if n == 0:
                            k_use, v_use = k_ref, v0_f
                        else:
                            kn_if, v_if = self._slice_ref_frame(kn_i, v_i, nf_i, rr_i, f, n_frames)
                            if v_shuf > 0.0:
                                v_if = v_shuffle_apply(v_if, st.v_perm(v_if.shape[0], v_if.device), v_shuf)
                            if use_pdr:
                                k_use = (kn_if / temp) if temp != 1.0 else kn_if
                            else:
                                k_use = apply_partial_rope(kn_if, tables_i[min(f, len(tables_i) - 1)], rot) * scale
                            v_use = v_if
                        if use_acr:
                            t_pks = []
                            if acr_temp_peaks is not None and acr_temp_peaks[n] is not None:
                                my_fid = acr_ref_fids[n][f]
                                if f > 0 and acr_ref_fids[n][f - 1] == my_fid:
                                    t_pks.append(acr_temp_peaks[n][f - 1])
                                if f + 1 < len(spans) and acr_ref_fids[n][f + 1] == my_fid:
                                    t_pks.append(acr_temp_peaks[n][f + 1])
                            part = acr_attention_frame(
                                q[a:b], k[a:b], q_style_f, k_use, v_use,
                                kappa_q=st.cfg.acr_kappa_q, kappa_s=st.cfg.acr_kappa_s,
                                lambda_self=st.cfg.acr_lambda_self, lambda_aff=st.cfg.acr_lambda_aff,
                                ref_mask_bias=m_i, temporal_peaks=t_pks or None,
                                head_chunk=st.cfg.acr_head_chunk,
                            )
                        else:
                            part = _sdpa(attn, q_style_f, k_use, v_use, transformer_options, mask=m_i)
                        if len(refs) > 1:
                            part = part * (w_i / total)
                        ref_out = part if ref_out is None else ref_out + part

                    m_f = t_mask[a - va:b - va].to(out.dtype).view(1, b - a, 1, 1) if t_mask is not None else None
                    native_f_saved = out[:, a:b].view(1, b - a, heads, head_dim) if fast_anti else None

                    if composer:
                        k_cat[s:] = k_ref
                        a_nat = natural_ref_share(attn, q[a:b], k_cat, v_ind, transformer_options, comp_mask)
                        if hotspot:
                            a_t = hotspot_share(a_nat, alpha if alpha_vec is None else alpha_vec.view(1, heads).float(),
                                                st.cfg.composer_hot_ratio, st.cfg.composer_hot_floor)
                        else:
                            a_t = a_nat.clamp(max=cap)
                            if alpha_vec is not None:
                                a_t = (a_t * alpha_vec.view(1, heads).float()).clamp(0.0, 1.0)
                        out_f = out[:, a:b].view(1, b - a, heads, head_dim)
                        ref_f = ref_out.to(out.dtype).view(1, b - a, heads, head_dim)
                        w_t = a_t.to(out.dtype).view(1, b - a, heads, 1)
                        if m_f is not None:
                            w_t = w_t * m_f
                        blended_f = out_f + w_t * (ref_f - out_f)
                        if measure and f == len(spans) // 2:
                            st.share[self.index] = float(a_t.mean())
                            st.natural[self.index] = float(a_nat.mean())
                            st.peak[self.index] = ref_attention_peak(q[a:b], k_ref, ref_mask=ref_mask_bias)
                    elif pm > 0.0:
                        if static is None:
                            static = temporal_static(out[:, va:s], n_frames, pm).clone()
                            st._log_once("preserve_motion", logging.INFO,
                                         f"preserve_motion {pm:g}: style blend on per-position mean over {n_frames} frames")
                        base_f = static[:, a - va:b - va]
                        w = alpha_vec if alpha_vec is not None else alpha
                        if m_f is not None:
                            w = w * m_f
                        out_f = out[:, a:b].view(1, b - a, heads, head_dim)
                        ref_f = ref_out.to(out.dtype).view(1, b - a, heads, head_dim)
                        base_v = base_f.view(1, b - a, heads, head_dim)
                        blended_f = out_f + w * (ref_f - base_v)
                    else:
                        out_f = out[:, a:b].view(1, b - a, heads, head_dim)
                        ref_f = ref_out.to(out.dtype).view(1, b - a, heads, head_dim)
                        w = alpha_vec if alpha_vec is not None else alpha
                        if m_f is not None:
                            w = w * m_f
                        blended_f = torch.lerp(out_f, ref_f, w)

                    if fast_anti:
                        kn_af, v_af = self._slice_ref_frame(kn_anti_all, v_anti_all, anti_nf, anti_rr, f, n_frames)
                        k_af = (
                            ((kn_af / temp) if temp != 1.0 else kn_af) if use_pdr
                            else apply_partial_rope(kn_af, anti_tables[min(f, len(anti_tables) - 1)], rot) * scale
                        )
                        anti_out = _sdpa(attn, q_style_f, k_af, v_af, transformer_options).to(out.dtype).view(1, b - a, heads, head_dim)
                        w_rep = float(st.cfg.anti_ref_strength) * (alpha_vec.float() if alpha_vec is not None else float(alpha))
                        if m_f is not None:
                            w_rep = w_rep * m_f.float()
                        blended_f = _repel_norm_safe(blended_f, native_f_saved, anti_out, w_rep)

                    out[:, a:b] = blended_f.reshape(1, b - a, heads * head_dim)
                    if not composer and measure and f == len(spans) // 2:
                        st.share[self.index] = mean_alpha
                        st.peak[self.index] = ref_attention_peak(q_style_f, k_ref, ref_mask=ref_mask_bias)
            return attn.out_proj(self._output_adain(out, va, frames, t_mask=t_mask).squeeze(0))

        # bias mode (block-level picture gate)
        outs = [self._head(q, k, v, va, transformer_options)]
        sr0 = ref_rows_pf if ref_n_frames > 1 and ref_rows_pf > 0 else kn_ref.shape[0]
        k_cat = torch.cat((k, k.new_empty(sr0, heads, head_dim)))
        v_cat = torch.cat((v, v.new_empty(sr0, heads, head_dim)))
        bias = float(st.cfg.ref_bias)
        mask = None
        if bias != 0.0 or self.gated() or ref_mask_bias is not None:
            mask = torch.zeros(1, s + sr0, device=k.device, dtype=k.dtype)
            mask[:, s:] = bias
            if ref_mask_bias is not None:
                mask[:, s:] = mask[:, s:] + ref_mask_bias
            if self.gated():
                mask[:, st.gate_rows.to(k.device)] = float(st.cfg.picture_gate_bias)
        cut = st.ref_video_cut(self.index, layout, s, k.device)
        if cut is not None and t_mask is None:
            if mask is None:
                mask = torch.zeros(1, s + sr0, device=k.device, dtype=k.dtype)
            cols = (~cut[0]).nonzero().flatten()
            mask[:, cols] = mask[:, cols] + (GATE_MASK_BIAS if cut[1] <= 1e-4 else math.log(cut[1]))
        if len(tables) == 1 and ref_n_frames <= 1:
            kn0_f, v0_f = kn_ref, (v_shuffle_apply(v_ref, st.v_perm(sr0, v_ref.device), v_shuf) if v_shuf > 0.0 else v_ref)
            k_cat[s:] = apply_partial_rope(kn0_f, tables[0], rot) * scale
            v_cat[s:] = v0_f
            vid_shared = _sdpa(attn, q[va:], k_cat, v_cat, transformer_options, mask)
            outs.append(vid_shared)
            if measure:
                st.share[self.index] = ref_attention_share(q[va:], k_cat, s, bias)
                st.peak[self.index] = ref_attention_peak(q[va:], k_cat[s:], ref_mask=ref_mask_bias)
        else:
            for f in range(n_frames):
                kn0_f, v0_f = self._slice_ref_frame(kn_ref, v_ref, ref_n_frames, ref_rows_pf, f, n_frames)
                if v_shuf > 0.0:
                    v0_f = v_shuffle_apply(v0_f, st.v_perm(v0_f.shape[0], v0_f.device), v_shuf)
                k_cat[s:] = apply_partial_rope(kn0_f, tables[min(f, len(tables) - 1)], rot) * scale
                v_cat[s:] = v0_f
                qf = q[va + f * rows:va + (f + 1) * rows]
                outs.append(_sdpa(attn, qf, k_cat, v_cat, transformer_options, mask))
                if measure and f == n_frames // 2:
                    st.share[self.index] = ref_attention_share(qf, k_cat, s, bias)
                    st.peak[self.index] = ref_attention_peak(qf, k_cat[s:], ref_mask=ref_mask_bias)
        out = torch.cat(outs, dim=1)
        if t_mask is not None:
            nat = self._native(q, k, v, va, transformer_options, t_mask=t_mask)
            out[:, va:] = torch.lerp(nat[:, va:], out[:, va:], t_mask.to(out.dtype).view(1, -1, 1))
        return attn.out_proj(self._output_adain(out, va, frames, t_mask=t_mask).squeeze(0))

    def _native(self, q, k, v, va, transformer_options, t_mask=None):
        st = self.state
        cut = st.ref_video_cut(self.index, transformer_options.get("minimax_h3_layout"), k.shape[0], k.device)
        if cut is not None:
            return self._native_cut(q, k, v, va, transformer_options, cut, t_mask=t_mask)
        kh = st.block_pic_keep(self.index, self.attn.heads)
        if kh is not None:
            head = self._head_per_head(q, k, v, va, kh, transformer_options)
            vid = sdpa_head_gated(self.attn, q[va:], k, v, st.gate_rows, kh, transformer_options)
            return torch.cat((head, vid), dim=1)
        if not self.gated() and not self.text_gated():
            return _sdpa(self.attn, q, k, v, transformer_options)
        head = self._head(q, k, v, va, transformer_options)
        mask = self._gate_mask(k) if self.gated() else None
        return torch.cat((head, _sdpa(self.attn, q[va:], k, v, transformer_options, mask)), dim=1)

    def _native_cut(self, q, k, v, va, transformer_options, cut, t_mask=None):
        """_native with generated video/image queries released from source reference keys (no strip_sparse slowdown).
        When `target_mask` is active with `target_mask_lock_bg=True`, ONLY masked tokens release `<Video 1>` while
        unmasked background stays locked 100% to source footage."""
        st = self.state
        keep_cols, w = cut
        opts = transformer_options
        kh = st.block_pic_keep(self.index, self.attn.heads)
        gated, text_gated = self.gated(), self.text_gated()
        if kh is not None:
            head = self._head_per_head(q, k, v, va, kh, opts)
        elif gated or text_gated:
            head = self._head(q, k, v, va, opts)
        else:
            head = _sdpa(self.attn, q[:va], k, v, opts)

        def video(kk, vv, rows, o):
            if kh is not None:
                return sdpa_head_gated(self.attn, q[va:], kk, vv, rows, kh, o)
            if gated:
                mask = torch.zeros(1, kk.shape[0], device=kk.device, dtype=kk.dtype)
                mask[:, rows] = float(st.cfg.picture_gate_bias)
                return _sdpa(self.attn, q[va:], kk, vv, o, mask)
            return _sdpa(self.attn, q[va:], kk, vv, o)

        rows_full = st.gate_rows.to(k.device) if st.gate_rows is not None else None
        rows_cut = None
        if rows_full is not None:
            idx_map = torch.cumsum(keep_cols.long(), 0) - 1
            rows_cut = idx_map[rows_full[keep_cols[rows_full]]]
        vid = video(k[keep_cols], v[keep_cols], rows_cut, opts)
        lock_bg = (t_mask is not None and bool(st.cfg.target_mask_lock_bg))
        if lock_bg:
            full = video(k, v, rows_full, opts)
            # Inside mask (m=1) -> keep w (0 after cut); outside mask (m=0) -> keep 1.0 (100% locked to source)
            keep_row = (1.0 - t_mask.to(full.dtype) * (1.0 - float(w))).view(1, -1, 1)
            vid = torch.lerp(vid.to(full.dtype), full, keep_row)
        elif w > 0.0:
            full = video(k, v, rows_full, opts)
            vid = torch.lerp(vid.to(full.dtype), full, float(w))
        return torch.cat((head, vid.to(head.dtype)), dim=1)

    def _head_per_head(self, q, k, v, va, kh, transformer_options):
        out = _sdpa(self.attn, q[:va], k, v, transformer_options)
        if not self.state.cfg.head_pic_gate_text:
            return out
        others = torch.ones(va, dtype=torch.bool, device=k.device)
        others[self.state.gate_rows.to(k.device)] = False
        if bool(others.any()):
            out[:, others] = sdpa_head_gated(
                self.attn, q[:va][others], k, v, self.state.gate_rows, kh, transformer_options
            ).to(out.dtype)
        return out

    def _gate_mask(self, k):
        mask = torch.zeros(1, k.shape[0], device=k.device, dtype=k.dtype)
        mask[:, self.state.gate_rows.to(k.device)] = float(self.state.cfg.picture_gate_bias)
        return mask

    def _head(self, q, k, v, va, transformer_options):
        out = _sdpa(self.attn, q[:va], k, v, transformer_options)
        if not self.text_gated():
            return out
        others = torch.ones(va, dtype=torch.bool, device=k.device)
        others[self.state.gate_rows.to(k.device)] = False
        out[:, others] = _sdpa(self.attn, q[:va][others], k, v, transformer_options, self._gate_mask(k)).to(out.dtype)
        return out

    def _gated(self, h, rope_freqs=None, transformer_options={}):
        attn = self.attn
        layout = transformer_options.get("minimax_h3_layout")
        span = video_span(layout) if layout is not None else None
        s = h.shape[0]
        if rope_freqs is None or span is None or span[1] != s:
            return attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        heads, head_dim = attn.heads, attn.head_dim
        q, k, v = attn.qkv_proj(h).split(heads * head_dim, dim=-1)
        v = v.view(s, heads, head_dim)
        q = q.view(1, s, heads, head_dim)
        k = k.view(1, s, heads, head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        t_mask = self.state.target_row_mask(layout, span[0], s, k.device, k.dtype)
        return attn.out_proj(self._native(q[0], k[0], v, span[0], transformer_options, t_mask=t_mask).squeeze(0))

    def to(self, device_or_dtype):
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self):
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self):
        return self.previous.models() if hasattr(self.previous, "models") else []


def check_comfy_support():
    import inspect
    from comfy.ldm.minimax import model as h3

    if "attention" not in inspect.signature(h3.DiTBlock.forward).parameters:
        raise RuntimeError(f"{LOG_PREFIX} this ComfyUI's MiniMax H3 code has no block attention override; "
                           "update ComfyUI to v0.38.0 or newer.")


def extra_reference(latent, weight=1.0, context=None, tags=None):
    return {"latent": latent, "weight": float(weight), "context": context, "tags": tags,
            "bank": {}, "ref_hw": None, "ref_n_frames": 1, "ref_rows_per_frame": 0,
            "refined": None, "tables": (None, None), "trajectory": None}


def register(model_patcher, cfg, ref_latent, ref_context=None, ref_tags=None, weight=1.0, extra=None,
             ref_mask=None, stream_head_weights=None, pic_head_keep=None, style_token_span=None,
             style_cond_len=None, is_image_model=False, target_mask=None, anti_ref=None):
    import comfy.patcher_extension

    check_comfy_support()
    if cfg.time_mode not in TIME_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown time_mode {cfg.time_mode!r}")
    if cfg.share_mode not in SHARE_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown share_mode {cfg.share_mode!r}")
    if cfg.ref_inversion not in INVERSION_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown ref_inversion {cfg.ref_inversion!r}")
    if cfg.output_adain_schedule not in OUTPUT_ADAIN_SCHEDULES:
        raise ValueError(f"{LOG_PREFIX} unknown output_adain_schedule {cfg.output_adain_schedule!r}")
    if cfg.output_adain_scope not in OUTPUT_ADAIN_SCOPES:
        raise ValueError(f"{LOG_PREFIX} unknown output_adain_scope {cfg.output_adain_scope!r}")
    if cfg.output_adain_mode not in OUTPUT_ADAIN_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown output_adain_mode {cfg.output_adain_mode!r}")
    if cfg.color_calibration_schedule not in OUTPUT_ADAIN_SCHEDULES:
        raise ValueError(f"{LOG_PREFIX} unknown color_calibration_schedule {cfg.color_calibration_schedule!r}")
    if cfg.nvqg_leak not in NVQG_LEAKS:
        raise ValueError(f"{LOG_PREFIX} unknown nvqg_leak {cfg.nvqg_leak!r}")
    if cfg.ortho_mode not in ORTHO_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown ortho_mode {cfg.ortho_mode!r}")
    if cfg.composer_share not in COMPOSER_SHARES:
        raise ValueError(f"{LOG_PREFIX} unknown composer_share {cfg.composer_share!r}")
    if cfg.animated_ref_mode not in ANIMATED_REF_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown animated_ref_mode {cfg.animated_ref_mode!r}")
    if cfg.anti_ref_mode not in ANTI_REF_MODES:
        raise ValueError(f"{LOG_PREFIX} unknown anti_ref_mode {cfg.anti_ref_mode!r}")
    if cfg.composer and cfg.share_mode != "fixed":
        logging.warning(f"{LOG_PREFIX} the StyleComposer texture route needs share_mode 'fixed'; it is off in bias mode")
    if (cfg.pdr_no_rope or cfg.acr_enabled) and cfg.share_mode != "fixed":
        logging.warning(f"{LOG_PREFIX} StyleID++ (PDR / ACR) requires share_mode='fixed'; ignored in bias mode")
    if (cfg.pdr_no_rope or cfg.acr_enabled) and cfg.composer:
        logging.warning(f"{LOG_PREFIX} StyleComposer is active; StyleID++ (PDR / ACR) is skipped while StyleComposer is enabled")
    if cfg.composer and cfg.composer_share == "joint" and (cfg.ref_share_curve or cfg.ref_share_points):
        logging.warning(f"{LOG_PREFIX} the StyleComposer texture route sets the share itself; the share curve is ignored")
    if stream_head_weights is not None and cfg.share_mode != "fixed":
        logging.warning(f"{LOG_PREFIX} per-head stream weighting requires share_mode='fixed'; ignored in bias mode")
    if anti_ref is not None and float(cfg.anti_ref_strength) > 0.0 and cfg.anti_ref_mode == "single_pass_fast" and cfg.share_mode != "fixed":
        logging.warning(f"{LOG_PREFIX} single_pass_fast anti-reference requires share_mode='fixed'; use two_pass_cfg in bias mode")
    if cfg.ref_share_curve or cfg.ref_share_points:
        if cfg.share_mode != "fixed":
            logging.warning(f"{LOG_PREFIX} a share curve only drives share_mode 'fixed'; bias mode ignores it")
        else:
            logging.info(f"{LOG_PREFIX} reference share from "
                         f"{'ref_share_curve (' + str(len(cfg.ref_share_curve)) + ' points)' if cfg.ref_share_curve else 'ref_share_points ' + str(cfg.ref_share_points)}")
    if (cfg.output_adain > 0.0 and cfg.output_adain_blocks is not None and cfg.blocks is not None
            and not (cfg.output_adain_blocks & cfg.blocks)):
        logging.warning(f"{LOG_PREFIX} output_adain_blocks has no block in common with blocks: output AdaIN is off")
    if cfg.ref_inversion != "off" and cfg.ref_sigma_scale <= 0.0:
        logging.warning(f"{LOG_PREFIX} ref_inversion has no effect with ref_sigma_scale 0 (a clean style image); "
                        "set ref_sigma_scale to 1")
    dm = model_patcher.get_model_object("diffusion_model")
    state = SharedState(
        cfg, ref_latent, ref_context, ref_tags, ref_mask=ref_mask,
        stream_head_weights=stream_head_weights, pic_head_keep=pic_head_keep,
        style_token_span=style_token_span, style_cond_len=style_cond_len,
        is_image_model=is_image_model, target_mask=target_mask, anti_ref=anti_ref,
    )
    state.dm = dm
    state.weight = float(weight)
    state.extra = list(extra or [])
    if state.extra and cfg.share_mode != "fixed":
        logging.warning(f"{LOG_PREFIX} several style images need share_mode 'fixed'; only the first is used in bias mode")
    model_patcher.add_wrapper(comfy.patcher_extension.WrappersMP.APPLY_MODEL, state.apply_model_wrapper)
    blocks_replace = model_patcher.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    if cfg.picture_blocks is not None and all(i in cfg.picture_blocks for i in range(len(dm.blocks))):
        cfg.picture_blocks = None
    if cfg.picture_text_blocks is not None and all(i in cfg.picture_text_blocks for i in range(len(dm.blocks))):
        cfg.picture_text_blocks = None
    if cfg.ref_video_blocks is not None and all(i in cfg.ref_video_blocks for i in range(len(dm.blocks))):
        cfg.ref_video_blocks = None
    if cfg.acr_blocks is not None and all(i in cfg.acr_blocks for i in range(len(dm.blocks))):
        cfg.acr_blocks = None
    if float(cfg.preserve_motion_end) >= 0.0:
        logging.info(f"{LOG_PREFIX} preserve_motion {float(cfg.preserve_motion):g} -> {float(cfg.preserve_motion_end):g} "
                     "over sampling")
    patched = []
    for i, block in enumerate(dm.blocks):
        share_here = cfg.blocks is None or i in cfg.blocks
        head_gate_here = (pic_head_keep is not None and i < pic_head_keep.shape[0]
                          and bool((pic_head_keep[i] < 0.999).any()))
        gate_here = (head_gate_here
                     or (cfg.picture_blocks is not None and i not in cfg.picture_blocks)
                     or (cfg.picture_text_blocks is not None and i not in cfg.picture_text_blocks))
        cut_here = (float(cfg.ref_video_end_percent) < 1.0
                    and (cfg.ref_video_blocks is None or i in cfg.ref_video_blocks))
        if not share_here and not gate_here and not cut_here:
            continue
        previous = blocks_replace.get(("double_block", i))
        model_patcher.set_model_patch_replace(SharedBlockPatch(state, block.attn, i, previous, share_here),
                                              "dit", "double_block", i)
        if share_here:
            patched.append(i)
    return state, patched


# ---------------------------------------------------------------------------
# Offline probe runner (supports both MiniMax H3 Video and MiniMax H3 Image)
# ---------------------------------------------------------------------------

class _ProbeBlockPatch:
    """Lightweight temporary block replacement used ONLY during offline Head Style-Purity probing."""

    def __init__(self, attn_module, index, sink):
        self.attn = attn_module
        self.index = index
        self.sink = sink

    def __call__(self, args, extra_args):
        args = dict(args)
        args["attention"] = self._run
        return extra_args["original_block"](args)

    def _run(self, h, rope_freqs=None, transformer_options={}):
        from . import h3_head_probe as hp

        attn = self.attn
        mode = self.sink.get("mode", "idle")
        layout = transformer_options.get("minimax_h3_layout")
        span = video_span(layout) if layout is not None else None
        if mode == "idle" or span is None or rope_freqs is None:
            return attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        va, vb = span
        s = h.shape[0]
        heads, head_dim = attn.heads, attn.head_dim
        q, k, v = attn.qkv_proj(h).split(heads * head_dim, dim=-1)
        v = v.view(s, heads, head_dim)
        q = q.view(1, s, heads, head_dim)
        k = k.view(1, s, heads, head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q, k = q[0], k[0]

        if mode == "stream":
            out = _sdpa(attn, q, k, v, transformer_options)
            self.sink["v_desc"][self.index] = hp.head_descriptor(v[va:vb])
            self.sink["out_desc"][self.index] = hp.head_descriptor(out[0, va:vb].view(vb - va, heads, head_dim))
            return attn.out_proj(out.squeeze(0))

        if mode == "pic":
            pic_rows = self.sink.get("pic_rows")
            if pic_rows is not None and pic_rows.numel() > 0:
                mass, desc = hp.compute_pic_cross_metrics(q[va:vb], k, v, pic_rows)
                self.sink["pic_mass"][self.index] = mass
                self.sink["pic_desc"][self.index] = desc
            out = _sdpa(attn, q, k, v, transformer_options)
            return attn.out_proj(out.squeeze(0))

        return attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)


def run_h3_head_probe(
    model_patcher,
    vae,
    clip,
    dataset_dir,
    profile_name="h3_ref2va_default",
    probe_side=512,
    probe_fit="crop",
    token_side=448,
    stream_sigmas=(0.001, 0.75),
    pic_sigma=0.85,
    seed=0,
):
    """Run the two-pass factorial (block, head) Style-Purity probe on MiniMax H3 Video or H3 Image."""
    from PIL import Image
    from . import h3_head_probe as hp
    from . import h3_style_tokens as st

    check_comfy_support()
    items = hp.discover_probe_grid(dataset_dir)
    n_imgs = len(items)
    styles = [it["style"] for it in items]
    subjects = [it["subject"] for it in items]
    probe_side = max(64, round(int(probe_side) / 32) * 32)

    logging.info(f"{hp.LOG_PREFIX} probing {n_imgs} images ({len(set(styles))} styles x {len(set(subjects))} subjects) "
                 f"at side={probe_side}, stream_sigmas={stream_sigmas}, pic_sigma={pic_sigma}")
    t_start = time.time()

    pil_tensors = []
    import numpy as np
    for it in items:
        im = Image.open(it["path"]).convert("RGB")
        arr = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)
        pil_tensors.append(arr)

    latents = []
    for arr in pil_tensors:
        w = h = probe_side
        if probe_fit == "keep aspect":
            sh, sw = arr.shape[1], arr.shape[2]
            sc = math.sqrt((w * h) / (sw * sh))
            w = max(32, round(sw * sc / 32) * 32)
            h = max(32, round(sh * sc / 32) * 32)
        samples = arr[:1, ..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, w, h, "lanczos", "center" if probe_fit == "crop" else "disabled")
        enc = vae.encode(samples.movedim(1, -1))
        latents.append(enc.to(device="cpu", dtype=torch.float32))

    neutral_cond = clip.encode_from_tokens_scheduled(clip.tokenize("a picture"))
    neutral_raw = neutral_cond[0][0].to("cpu")
    neutral_tags = neutral_cond[0][1].get("minimax_token_tags")

    pic_conds = []
    for arr in pil_tensors:
        fitted = st.fit_image(arr, int(token_side))
        c = clip.encode_from_tokens_scheduled(clip.tokenize("", images=[fitted]))
        states_c, extra_c = c[0][0].to("cpu"), c[0][1]
        tags_c = st.flat_tags(extra_c.get("minimax_token_tags"), states_c.shape[1])
        cut = st.split_presentation(states_c, tags_c)
        if cut == 0:
            raise ValueError(f"{hp.LOG_PREFIX} encoder returned no vision tokens; connect the MiniMax H3 CLIP")
        pic_conds.append((states_c[:, :cut], tags_c[:cut]))

    patched = model_patcher.clone()
    comfy.model_management.load_models_gpu([patched])
    base_model = patched.model
    dm = base_model.diffusion_model
    img_mode = is_h3_image_model(base_model)
    device = patched.load_device
    dtype = base_model.get_dtype_inference()
    n_blocks = len(dm.blocks)
    n_heads = int(dm.blocks[0].attn.heads)
    time_shift_sigma = None
    shift_v = shift_a = 1.0
    if not img_mode:
        from comfy.ldm.minimax.model import time_shift_sigma
        shift_v = float(dm.sigma_shift_video)
        shift_a = float(dm.sigma_shift_audio)

    sink = {"mode": "idle"}
    dit_patches = {("double_block", i): _ProbeBlockPatch(dm.blocks[i].attn, i, sink) for i in range(n_blocks)}

    with torch.inference_mode():
        neutral_ctx = dm.preprocess_text_embeds(neutral_raw.to(device=device, dtype=dtype))
        neutral_payload = {"seed": int(seed)}
        if neutral_tags is not None:
            neutral_payload["text_token_tags"] = neutral_tags

        sig_list = [max(float(s), MIN_REF_SIGMA) for s in stream_sigmas] or [0.75]
        acc_stream_purity = torch.zeros((n_blocks, n_heads), dtype=torch.float32)
        acc_stream_sg = torch.zeros((n_blocks, n_heads), dtype=torch.float32)
        acc_stream_cg = torch.zeros((n_blocks, n_heads), dtype=torch.float32)

        for s_idx, sig in enumerate(sig_list):
            v_descs = []
            out_descs = []
            sigma_a = 0.0 if img_mode else float(time_shift_sigma(torch.tensor(max(sig, 1e-6)), shift_v, shift_a))
            ts = base_model.model_sampling.timestep(torch.tensor([sig], device=device)).float()
            for i in range(n_imgs):
                x0 = latents[i]
                gen = torch.Generator("cpu").manual_seed(int(seed) + 7919 + 31 * s_idx)
                eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32)
                z = ((1.0 - sig) * x0 + sig * eps).to(device=device, dtype=dtype)
                if img_mode:
                    dm_in = z
                else:
                    eps_a = torch.randn((1, dm.audio_latents_dim, 2, REF_AUDIO_T), generator=gen, dtype=torch.float32)
                    dm_in = [z, (sigma_a * eps_a).to(device=device, dtype=dtype)]
                sink["mode"] = "stream"
                sink["v_desc"] = {}
                sink["out_desc"] = {}
                opts = {"patches_replace": {"dit": dit_patches}}
                dm(dm_in, ts, context=neutral_ctx, transformer_options=opts, minimax_payload=dict(neutral_payload))
                v_descs.append(torch.stack([sink["v_desc"][b] for b in range(n_blocks)], dim=0))
                out_descs.append(torch.stack([sink["out_desc"][b] for b in range(n_blocks)], dim=0))

            v_scores = hp.score_factorial_descriptors(torch.stack(v_descs, dim=0), styles, subjects)
            o_scores = hp.score_factorial_descriptors(torch.stack(out_descs, dim=0), styles, subjects)
            acc_stream_purity += 0.5 * (v_scores["purity"] + o_scores["purity"])
            acc_stream_sg += 0.5 * (v_scores["style_gain"] + o_scores["style_gain"])
            acc_stream_cg += 0.5 * (v_scores["content_gain"] + o_scores["content_gain"])

        stream_purity = acc_stream_purity / len(sig_list)
        stream_sg = acc_stream_sg / len(sig_list)
        stream_cg = acc_stream_cg / len(sig_list)

        p_sig = min(max(float(pic_sigma), 0.05), MAX_REF_SIGMA)
        gen_p = torch.Generator("cpu").manual_seed(int(seed) + 424242)
        z_probe = (p_sig * torch.randn(latents[0].shape, generator=gen_p, dtype=torch.float32)).to(device=device, dtype=dtype)
        if img_mode:
            dm_in_pic = z_probe
        else:
            sigma_ap = float(time_shift_sigma(torch.tensor(p_sig), shift_v, shift_a))
            eps_ap = torch.randn((1, dm.audio_latents_dim, 2, REF_AUDIO_T), generator=gen_p, dtype=torch.float32)
            dm_in_pic = [z_probe, (sigma_ap * eps_ap).to(device=device, dtype=dtype)]
        ts_pic = base_model.model_sampling.timestep(torch.tensor([p_sig], device=device)).float()

        pic_descs = []
        pic_masses = []
        for i in range(n_imgs):
            raw_i, tags_i = pic_conds[i]
            ctx_i = dm.preprocess_text_embeds(raw_i.to(device=device, dtype=dtype))
            p_rows = picture_rows(tags_i)
            sink["mode"] = "pic"
            sink["pic_rows"] = p_rows
            sink["pic_mass"] = {}
            sink["pic_desc"] = {}
            opts = {"patches_replace": {"dit": dit_patches}}
            payload_i = {"seed": int(seed), "text_token_tags": tags_i}
            dm(dm_in_pic, ts_pic, context=ctx_i, transformer_options=opts, minimax_payload=payload_i)
            pic_descs.append(torch.stack([sink["pic_desc"][b] for b in range(n_blocks)], dim=0))
            pic_masses.append(torch.stack([sink["pic_mass"][b] for b in range(n_blocks)], dim=0))

        pic_scores = hp.score_factorial_descriptors(torch.stack(pic_descs, dim=0), styles, subjects)
        pic_mass = torch.stack(pic_masses, dim=0).mean(dim=0)

    clean_name = (profile_name or "h3_ref2va_default").strip()
    if not clean_name.lower().endswith(".json"):
        clean_name += ".json"
    out_path = os.path.join(hp.PROFILES_DIR, clean_name)

    profile_json = {
        "version": "0.26",
        "model_kind": "image" if img_mode else "video",
        "name": os.path.splitext(clean_name)[0],
        "n_blocks": n_blocks,
        "n_heads": n_heads,
        "n_images": n_imgs,
        "styles": sorted(set(styles)),
        "subjects": sorted(set(subjects)),
        "probe_side": probe_side,
        "stream_sigmas": sig_list,
        "pic_sigma": p_sig,
        "stream_purity": stream_purity.tolist(),
        "stream_style_gain": stream_sg.tolist(),
        "stream_content_gain": stream_cg.tolist(),
        "pic_purity": pic_scores["purity"].tolist(),
        "pic_style_gain": pic_scores["style_gain"].tolist(),
        "pic_content_gain": pic_scores["content_gain"].tolist(),
        "pic_mass": pic_mass.tolist(),
    }
    hp.save_profile(out_path, profile_json)

    loaded = hp.load_profile(out_path)
    heatmap = hp.render_profile_heatmap(loaded)
    png_path = os.path.splitext(out_path)[0] + "_heatmap.png"
    try:
        hm_u8 = (heatmap[0].clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(hm_u8).save(png_path)
    except Exception as exc:
        logging.warning(f"{hp.LOG_PREFIX} could not save heatmap PNG {png_path}: {exc}")
    report = hp.format_profile_report(loaded)
    logging.info(f"{hp.LOG_PREFIX} saved profile to {out_path} in {time.time() - t_start:.1f} s\n{report}")
    return out_path, heatmap, report
