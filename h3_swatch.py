"""Seamless style swatch generator (Efros-Freeman Image Quilting + subject mask avoidance).

Replaces grid-artefact tile scrambling with overlapping minimum-error boundary cut quilting:
- Avoids regions marked in `subject_mask` (1 = subject to exclude, 0 = clean style region).
- Enforces an anti-reassembly rule so adjacent source patches cannot stitch the original object back together.
- Uses dynamic programming minimum-error boundary cuts + soft seam feathering so no grid edges appear.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

LOG_PREFIX = "[AshMoTV-H3_StyleSuite | Style Swatch]"
CANVAS_MULTIPLE = 32


def _min_cut_vertical(err_2d):
    """Minimum-cost vertical path through a 2D error strip [H, W].
    Returns boolean mask [H, W] where True means 'take new patch (right side of cut)'."""
    h, w = err_2d.shape
    if w <= 1:
        return torch.ones((h, w), dtype=torch.bool)
    e = err_2d.detach().cpu().numpy().astype(np.float32, copy=False)
    prev = e[0].copy()
    back = np.zeros((h, w), dtype=np.int8)
    buf = np.empty((3, w), dtype=np.float32)
    buf[0, 0] = np.inf
    buf[2, w - 1] = np.inf
    for y in range(1, h):
        buf[0, 1:] = prev[:-1]
        buf[1, :] = prev
        buf[2, :-1] = prev[1:]
        d = np.argmin(buf, axis=0)
        prev = e[y] + buf[d, np.arange(w)]
        back[y] = d - 1
    path = np.empty(h, dtype=np.int64)
    x = int(np.argmin(prev))
    path[h - 1] = x
    for y in range(h - 1, 0, -1):
        x = max(0, min(w - 1, x + int(back[y, x])))
        path[y - 1] = x
    xs = np.arange(w, dtype=np.int64)[None, :]
    return torch.from_numpy(xs >= path[:, None])


def _min_cut_horizontal(err_2d):
    """Minimum-cost horizontal path through a 2D error strip [H, W].
    Returns boolean mask [H, W] where True means 'take new patch (bottom side of cut)'."""
    return _min_cut_vertical(err_2d.T).T


def _feather_mask(mask_2d, feather_px):
    """Soften a binary cut mask [H, W] with separable box blur so transitions have zero visible edge."""
    m = mask_2d.float().unsqueeze(0).unsqueeze(0)
    r = int(feather_px)
    if r <= 0:
        return m[0, 0]
    k = 2 * r + 1
    m = F.pad(m, (r, r, r, r), mode="replicate")
    m = F.avg_pool2d(m, kernel_size=k, stride=1)
    return m[0, 0].clamp(0.0, 1.0)


def fit_mask_to_image(mask, h, w):
    """Normalize ComfyUI MASK ([B, H, W] or [H, W]) to [H, W] float32 in [0, 1] on CPU."""
    if mask is None:
        return None
    m = mask.detach().cpu().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m[:1].unsqueeze(0)
    elif m.ndim == 4:
        m = m[:1, :1]
    else:
        raise ValueError(f"{LOG_PREFIX} expected 2D/3D/4D mask, got shape {tuple(mask.shape)}")
    if m.shape[-2] != h or m.shape[-1] != w:
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return m[0, 0].clamp(0.0, 1.0)


def build_seamless_swatch(
    image,
    subject_mask=None,
    patch_size=128,
    overlap_ratio=0.25,
    out_width=0,
    out_height=0,
    randomness=0.25,
    allow_flip=True,
    avoid_reassembly=True,
    feather=3,
    seed=0,
    max_candidates=160,
):
    """Generate a seamless style swatch [1, out_h, out_w, 3] from `image` [B, H, W, C].

    - `subject_mask`: optional [B, H, W] or [H, W] where 1.0 = subject to exclude, 0.0 = clean style.
    - `patch_size`: patch side in pixels (clamped safely to <= 60% of the source's shorter side).
    - `overlap_ratio`: overlap fraction between adjacent quilted patches (0.15 - 0.40).
    - `out_width`, `out_height`: 0 = keep input image dimensions (rounded to multiple of 32).
    - `randomness`: candidate tolerance above the minimum overlap error (0 = strictly best seam, 0.25 = natural variety).
    - `avoid_reassembly`: blocks picking the original spatial neighbor of the left/top placed patch.
    """
    src = image[:1, ..., :3].detach().cpu().float().clamp(0.0, 1.0)[0]   # [H, W, 3]
    sh, sw, _ = src.shape

    ow = int(out_width) if int(out_width) > 0 else sw
    oh = int(out_height) if int(out_height) > 0 else sh
    ow = max(CANVAS_MULTIPLE, round(ow / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    oh = max(CANVAS_MULTIPLE, round(oh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

    # Clamp patch size so there is enough room to sample multiple non-overlapping positions
    max_p = max(32, int(min(sh, sw) * 0.65))
    p = max(32, min(int(patch_size), max_p))
    if p > min(sh, sw):
        p = min(sh, sw)
    ov = max(8, min(p // 2, int(round(p * float(overlap_ratio)))))
    stride = max(8, p - ov)

    mask_2d = fit_mask_to_image(subject_mask, sh, sw)

    # Build dense candidate coordinates on a coarse step grid (fast & covers full image)
    max_y = max(0, sh - p)
    max_x = max(0, sw - p)
    step_y = max(4, min(16, max_y // 16 if max_y >= 16 else 4))
    step_x = max(4, min(16, max_x // 16 if max_x >= 16 else 4))
    ys = list(range(0, max_y + 1, step_y))
    xs = list(range(0, max_x + 1, step_x))
    if max_y not in ys:
        ys.append(max_y)
    if max_x not in xs:
        xs.append(max_x)

    # Precompute patch mean mask scores via integral/avg_pool if mask is provided
    coords = []
    if mask_2d is not None:
        # O(H*W) 2D integral image instead of O(H*W*p^2) avg_pool2d on CPU
        ii = F.pad(mask_2d.double(), (1, 0, 1, 0), value=0.0).cumsum(dim=0).cumsum(dim=1)
        m_pool = (ii[p:, p:] - ii[:-p, p:] - ii[p:, :-p] + ii[:-p, :-p]) / float(p * p)
        scored = [(float(m_pool[y, x].item()), y, x) for y in ys for x in xs]
        scored.sort(key=lambda t: t[0])
        strict = [(y, x) for sc, y, x in scored if sc <= 1e-4]
        clean = [(y, x) for sc, y, x in scored if sc <= 0.05]
        if len(strict) >= 8:
            coords = strict
        elif len(clean) >= 8:
            coords = clean
        else:
            # Relax gracefully to the cleanest 35% of candidate patches (at least 8)
            keep_n = max(min(8, len(scored)), int(math.ceil(len(scored) * 0.35)))
            coords = [(y, x) for _, y, x in scored[:keep_n]]
    else:
        coords = [(y, x) for y in ys for x in xs]

    if not coords:
        coords = [(0, 0)]

    gen = torch.Generator("cpu").manual_seed(int(seed) + 31337)

    # Expand candidate pool with horizontal flips if requested
    pool = [(y, x, False) for (y, x) in coords]
    if allow_flip:
        pool.extend((y, x, True) for (y, x) in coords)

    # Subsample pool if very large to keep runtime ~50-150 ms on CPU
    if len(pool) > max_candidates:
        idx = torch.randperm(len(pool), generator=gen)[:max_candidates].tolist()
        pool = [pool[i] for i in idx]

    # Materialize candidate patches [N, p, p, 3]
    patches = []
    for y, x, fl in pool:
        patch = src[y:y + p, x:x + p]
        if fl:
            patch = torch.flip(patch, dims=[1])
        patches.append(patch)
    patch_bank = torch.stack(patches, dim=0)   # [N, p, p, 3]
    n_pool = patch_bank.shape[0]
    left_flat = patch_bank[:, :, :ov, :].reshape(n_pool, -1).contiguous()
    left_n2 = (left_flat * left_flat).mean(dim=1)
    top_flat = patch_bank[:, :ov, :, :].reshape(n_pool, -1).contiguous()
    top_n2 = (top_flat * top_flat).mean(dim=1)
    pool_y = torch.tensor([c[0] for c in pool], dtype=torch.float32)
    pool_x = torch.tensor([c[1] for c in pool], dtype=torch.float32)
    pool_f = torch.tensor([1 if c[2] else 0 for c in pool], dtype=torch.long)

    # Determine output grid dimensions covering (oh, ow)
    ny = 1 if oh <= p else math.ceil((oh - p) / stride) + 1
    nx = 1 if ow <= p else math.ceil((ow - p) / stride) + 1
    canvas_h = p + (ny - 1) * stride
    canvas_w = p + (nx - 1) * stride
    canvas = torch.zeros((canvas_h, canvas_w, 3), dtype=torch.float32)
    placed = [[None for _ in range(nx)] for _ in range(ny)]

    for gy in range(ny):
        cy = gy * stride
        for gx in range(nx):
            cx = gx * stride
            allowed = torch.ones(n_pool, dtype=torch.bool)
            if avoid_reassembly and n_pool > 4:
                if gx > 0 and placed[gy][gx - 1] is not None:
                    ly, lx, lf = placed[gy][gx - 1]
                    # Block exact repeat of left neighbor
                    same = (pool_f == lf) & ((pool_y - ly).abs() < p * 0.35) & ((pool_x - lx).abs() < p * 0.35)
                    # Block natural right-continuation of left neighbor (prevents stitching subject back)
                    expected_x = lx - stride if lf else lx + stride
                    cont = (pool_f == lf) & ((pool_y - ly).abs() < p * 0.5) & ((pool_x - expected_x).abs() < p * 0.5)
                    allowed &= ~(same | cont)
                if gy > 0 and placed[gy - 1][gx] is not None:
                    ty, tx, tf = placed[gy - 1][gx]
                    same = (pool_f == tf) & ((pool_y - ty).abs() < p * 0.35) & ((pool_x - tx).abs() < p * 0.35)
                    cont = (pool_f == tf) & ((pool_y - (ty + stride)).abs() < p * 0.5) & ((pool_x - tx).abs() < p * 0.5)
                    allowed &= ~(same | cont)
                if not bool(allowed.any()):
                    allowed = torch.ones(n_pool, dtype=torch.bool)

            if gy == 0 and gx == 0:
                valid_idx = allowed.nonzero().flatten()
                pick = int(valid_idx[int(torch.randint(0, valid_idx.numel(), (1,), generator=gen).item())].item())
                canvas[0:p, 0:p] = patch_bank[pick]
                placed[0][0] = (int(pool[pick][0]), int(pool[pick][1]), int(pool[pick][2]))
                continue

            # Compute overlap L2 error against already-placed canvas
            err = torch.zeros(n_pool, dtype=torch.float32)
            if gx > 0:
                q = canvas[cy:cy + p, cx:cx + ov].reshape(-1)
                err = err + (left_n2 + (q * q).mean() - 2.0 * (left_flat @ q) / q.numel()).clamp_min(0.0)
            if gy > 0:
                q = canvas[cy:cy + ov, cx:cx + p].reshape(-1)
                err = err + (top_n2 + (q * q).mean() - 2.0 * (top_flat @ q) / q.numel()).clamp_min(0.0)

            err = err.masked_fill(~allowed, float("inf"))
            min_e = float(err.min().item())
            tol = min_e * (1.0 + max(0.0, float(randomness))) + 1e-6
            good = (err <= tol).nonzero().flatten()
            if good.numel() == 0:
                pick = int(err.argmin().item())
            else:
                pick = int(good[int(torch.randint(0, good.numel(), (1,), generator=gen).item())].item())

            chosen = patch_bank[pick]
            placed[gy][gx] = (int(pool[pick][0]), int(pool[pick][1]), int(pool[pick][2]))

            # Minimum-error boundary cut mask over the patch [p, p]
            keep_new = torch.ones((p, p), dtype=torch.bool)
            if gx > 0:
                left_diff = (chosen[:, :ov, :] - canvas[cy:cy + p, cx:cx + ov, :]).pow(2).sum(dim=-1)
                keep_new[:, :ov] &= _min_cut_vertical(left_diff)
            if gy > 0:
                top_diff = (chosen[:ov, :, :] - canvas[cy:cy + ov, cx:cx + p, :]).pow(2).sum(dim=-1)
                keep_new[:ov, :] &= _min_cut_horizontal(top_diff)

            alpha = _feather_mask(keep_new, feather).unsqueeze(-1)  # [p, p, 1]
            # Outside the overlap strips, always take 100% of the new patch
            if gx == 0 and gy > 0:
                alpha[ov:, :, :] = 1.0
            elif gy == 0 and gx > 0:
                alpha[:, ov:, :] = 1.0
            elif gx > 0 and gy > 0:
                alpha[ov:, ov:, :] = 1.0

            existing = canvas[cy:cy + p, cx:cx + p]
            canvas[cy:cy + p, cx:cx + p] = existing * (1.0 - alpha) + chosen * alpha

    # Center-crop canvas to exact (oh, ow)
    y0 = (canvas_h - oh) // 2
    x0 = (canvas_w - ow) // 2
    out = canvas[y0:y0 + oh, x0:x0 + ow].clamp(0.0, 1.0).unsqueeze(0)
    return out.to(dtype=image.dtype)
