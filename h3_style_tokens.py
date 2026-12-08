"""Style conditioning straight from the style image, through the MiniMax H3 text encoder (v0.19).

v0.19 root-cause anti-leak upgrades:
- Contrastive Style-Delta Boost (`boost_style_delta`):
  Encodes the same text (joint_prompt or probe_text) WITH and WITHOUT the style image, isolates the
  pure visual style shift `delta = with_image - without_image` on the text tokens, and amplifies it
  (`plain + boost * delta`, preserving per-token L2 norms). Makes picture-free Route B
  (`joint_keep_picture=False`) and `probe text` strong enough to match raw `image tokens` without
  passing a single spatial `<Picture 1>` vision token into `positive`.
- Spatial `subject_mask` on vision tokens (`mask_vision_tokens`):
  When vision tokens are kept, resamples `subject_mask` (1 = subject, 0 = clean style) onto the
  Qwen3-VL (H/32 x W/32) vision grid and replaces masked subject tokens with the mean of unmasked
  style tokens (preserving token count and L2 norms).
- Keeps v0.18 CleanStyle SVD purification and contrastive `drop_subject_text` projection.
"""

import torch
import torch.nn.functional as F

import comfy.utils

LOG_PREFIX = "[AshMoTV-H3-StyleSuite | Style Tokens]"
CANVAS_MULTIPLE = 32   # Qwen3-VL: 16 px patches merged 2x2, one token per 32 px
VISION_TAG = 0
TEXT_TAG = 1
SUBJECT_BASE_PROMPT = "a picture of something"


def fit_image(image, token_side):
    img = image[:1, ..., :3]
    h, w = img.shape[1], img.shape[2]
    scale = token_side / max(h, w)
    tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    out = comfy.utils.common_upscale(img.movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)
    return out.clamp(0.0, 1.0)


def flat_tags(tags, length):
    if tags is None:
        return torch.full((length,), TEXT_TAG, dtype=torch.long)
    return tags.reshape(-1).to(device="cpu", dtype=torch.long)


def split_presentation(states, tags):
    vision = (flat_tags(tags, states.shape[1]) == VISION_TAG).nonzero()
    if vision.numel() == 0:
        return 0
    return int(vision[-1]) + 1


def style_vision_indices(tags, length, span=None):
    """Indices of VISION_TAG rows, restricted to `span = (start, end)` when provided.
    Keeps `ref_video_1` / `ref_image_1` vision tokens untouched when chaining with MiniMaxH3ReferenceToVideo."""
    t = flat_tags(tags, length)
    idx = (t == VISION_TAG).nonzero().flatten()
    if span is not None and idx.numel() > 0:
        a, b = int(span[0]), int(span[1])
        idx = idx[(idx >= a) & (idx < b)]
    return idx


def merge_conditioning(positive, style_states, style_tags, placement="after prompt", drop_sink=True):
    if placement not in ("after prompt", "before prompt"):
        raise ValueError(f"{LOG_PREFIX} unknown placement {placement!r}")
    out = []
    for cond, extra in positive:
        extra = dict(extra)
        tags = flat_tags(extra.get("minimax_token_tags"), cond.shape[1])
        s = style_states.to(device=cond.device, dtype=cond.dtype)
        if s.shape[0] != cond.shape[0]:
            s = s.expand(cond.shape[0], -1, -1)
        st = flat_tags(style_tags, s.shape[1])
        if placement == "after prompt":
            if drop_sink:
                s, st = s[:, 1:], st[1:]
            span = (int(cond.shape[1]), int(cond.shape[1] + s.shape[1]))
            merged, merged_tags = torch.cat([cond, s], dim=1), torch.cat([tags, st])
        else:
            if drop_sink:
                cond, tags = cond[:, 1:], tags[1:]
            span = (0, int(s.shape[1]))
            merged, merged_tags = torch.cat([s, cond], dim=1), torch.cat([st, tags])
        extra["minimax_token_tags"] = merged_tags
        extra["h3_style_token_span"] = span
        out.append([merged, extra])
    return out


def describe(states, tags):
    norms = states[0].float().norm(dim=-1)
    t = flat_tags(tags, states.shape[1])
    vis, txt = norms[t == VISION_TAG], norms[t == TEXT_TAG]
    head = ", ".join(f"{v:.0f}" for v in norms[:5].tolist())
    return (f"{states.shape[1]} tokens ({int((t == VISION_TAG).sum())} vision, {int((t == TEXT_TAG).sum())} text); "
            f"norms first five [{head}], vision mean {vis.mean().item() if vis.numel() else 0:.0f}, "
            f"text mean (without the first) {txt[1:].mean().item() if txt.numel() > 1 else 0:.0f}")


def stage(plain, styled, start, set_values):
    early = set_values(plain, {"start_percent": 0.0, "end_percent": start})
    late = []
    for cond, extra in styled:
        begin, end = max(start, extra.get("start_percent", 0.0)), extra.get("end_percent", 1.0)
        if end > begin:
            late.append([cond, dict(extra, start_percent=begin, end_percent=end)])
    return early + late


def scramble_tiles(image, tile, seed=0):
    tile = max(CANVAS_MULTIPLE, int(tile) // CANVAS_MULTIPLE * CANVAS_MULTIPLE)
    _, h, w, c = image.shape
    ny, nx = h // tile, w // tile
    if ny * nx < 2:
        return image
    tiles = image[:, :ny * tile, :nx * tile].reshape(ny, tile, nx, tile, c).permute(0, 2, 1, 3, 4).reshape(ny * nx, tile, tile, c)
    order = torch.randperm(ny * nx, generator=torch.Generator().manual_seed(seed))
    if torch.equal(order, torch.arange(ny * nx)):
        order = order.roll(1)
    tiles = tiles[order].reshape(ny, nx, tile, tile, c).permute(0, 2, 1, 3, 4)
    return tiles.reshape(1, ny * tile, nx * tile, c).contiguous()



# ---------------------------------------------------------------------------
# v0.19 Contrastive Style-Delta Boost (picture-free style amplification)
# ---------------------------------------------------------------------------

_PLAIN_TEXT_CACHE = {}
_PLAIN_TEXT_CACHE_MAX = 32


def encode_plain_text_cached(clip, text):
    """Encode `text` without images, cached on CPU so slider tweaks do not re-run Qwen3-VL-32B."""
    clip_key = id(getattr(clip, "cond_stage_model", clip))
    key = (clip_key, text)
    cached = _PLAIN_TEXT_CACHE.get(key)
    if cached is not None:
        return cached
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    states = cond[0][0].to("cpu")
    if len(_PLAIN_TEXT_CACHE) >= _PLAIN_TEXT_CACHE_MAX:
        _PLAIN_TEXT_CACHE.pop(next(iter(_PLAIN_TEXT_CACHE)))
    _PLAIN_TEXT_CACHE[key] = states
    return states


def boost_style_delta(states, cut, plain_states, boost=1.0, preserve_norm=True, return_stats=False):
    """Amplify the visual style shift injected into post-picture text tokens `states[:, cut:]`.

    Computes `delta = text_with_image - text_without_image` by right-aligning the text tokens
    (skipping the causal sink token 0 of `plain_states`), then sets:
        boosted = text_without_image + boost * delta
    When `preserve_norm=True`, rescales each token back to its original L2 norm so H3's
    `condition_proj` stays in-distribution even at boost = 3.0..5.0.
    """
    b_val = float(boost)
    if abs(b_val - 1.0) < 1e-6 or plain_states is None or states.shape[1] <= cut:
        return (states, None) if return_stats else states

    out = states.clone()
    with_txt = out[:, cut:].float()                                           # [B, L_w, C]
    pl = plain_states.to(device=with_txt.device, dtype=torch.float32)         # [B_p, L_p, C]
    if pl.shape[0] != with_txt.shape[0]:
        pl = pl.expand(with_txt.shape[0], -1, -1)
    # Strip causal sink token 0 from plain_states if it makes lengths match or leaves >= 1 token
    pl_nosink = pl[:, 1:] if pl.shape[1] > 1 else pl
    lw = with_txt.shape[1]
    lp = pl_nosink.shape[1]
    m = min(lw, lp)
    if m == 0:
        return (out, None) if return_stats else out

    # Right-align text suffix (identical tokens in both causal sequences)
    w_tail = with_txt[:, lw - m:]
    p_tail = pl_nosink[:, lp - m:]
    delta = w_tail - p_tail
    boosted_tail = p_tail + b_val * delta

    if preserve_norm:
        orig_norm = w_tail.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        boosted_tail = boosted_tail * (orig_norm / boosted_tail.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    new_txt = with_txt.clone()
    new_txt[:, lw - m:] = boosted_tail
    if lw > m:
        # Any unmatched leading separator tokens between vision block and text: contrast against plain mean
        p_mean = pl_nosink.mean(dim=1, keepdim=True)
        head = with_txt[:, :lw - m]
        b_head = p_mean + b_val * (head - p_mean)
        if preserve_norm:
            h_norm = head.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            b_head = b_head * (h_norm / b_head.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        new_txt[:, :lw - m] = b_head

    out[:, cut:] = new_txt.to(out.dtype)
    stats = None
    if return_stats:
        d_ratio = float((delta.norm(dim=-1) / w_tail.norm(dim=-1).clamp_min(1e-6)).mean().item())
        cos = float(F.cosine_similarity(w_tail[0], boosted_tail[0], dim=-1).mean().item())
        stats = {"aligned": int(m), "total_text": int(lw), "delta_ratio": d_ratio, "mean_cos": cos}
    return (out, stats) if return_stats else out


# ---------------------------------------------------------------------------
# v0.19 Spatial Subject Mask on Vision Tokens
# ---------------------------------------------------------------------------

def mask_vision_tokens(states, tags, subject_mask, grid_hw, strength=1.0, return_stats=False, span=None):
    """Replace masked VISION_TAG tokens (subject_mask == 1) with the mean of unmasked style tokens,
    preserving token count and per-token L2 norms. Restricts edits to `span` when provided."""
    s = min(max(float(strength), 0.0), 1.0)
    if subject_mask is None or s <= 0.0:
        return (states, None) if return_stats else states
    out = states.clone()
    vis_idx = style_vision_indices(tags, states.shape[1], span=span).to(out.device)
    n_vis = int(vis_idx.numel())
    if n_vis < 2:
        return (out, None) if return_stats else out

    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    m = subject_mask.detach().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m[:1].unsqueeze(0)
    elif m.ndim == 4:
        m = m[:1, :1]
    if gh * gw == n_vis:
        m_flat = F.adaptive_avg_pool2d(m, (gh, gw)).reshape(-1)
    else:
        # Fallback if encoder emitted extra image delimiters inside VISION_TAG
        side = max(1, int(round(n_vis ** 0.5)))
        m_flat = F.interpolate(F.adaptive_avg_pool2d(m, (side, side)).reshape(1, 1, -1),
                               size=n_vis, mode="linear", align_corners=False).reshape(-1)
    m_flat = m_flat.to(device=out.device, dtype=torch.float32).clamp(0.0, 1.0)
    keep_w = (1.0 - m_flat).clamp_min(0.0)
    total_keep = float(keep_w.sum().item())
    if total_keep <= 1e-4:
        return (out, None) if return_stats else out

    stats = None
    for b in range(out.shape[0]):
        orig = out[b, vis_idx].float()
        orig_norm = orig.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        style_mean = (orig * (keep_w / total_keep).unsqueeze(1)).sum(dim=0, keepdim=True)
        blend = (m_flat * s).unsqueeze(1)
        x = orig * (1.0 - blend) + style_mean * blend
        x = x * (orig_norm / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if b == 0 and return_stats:
            masked_frac = float((m_flat > 0.5).float().mean().item())
            cos = float(F.cosine_similarity(orig, x, dim=-1).mean().item())
            stats = {"n_vis": n_vis, "masked_frac": masked_frac, "mean_cos": cos}
        out[b, vis_idx] = x.to(out.dtype)
    return (out, stats) if return_stats else out


# ---------------------------------------------------------------------------
# v0.18 vision-token purification (CleanStyle SVD + contrastive subject drop)
# ---------------------------------------------------------------------------

def purify_vision_tokens(states, tags, keep_rank=0, tail_decay=0.0, mean_mix=0.0, return_stats=False, span=None):
    use_svd = int(keep_rank) > 0 and float(tail_decay) > 0.0
    mm = min(max(float(mean_mix), 0.0), 1.0)
    if not use_svd and mm <= 0.0:
        return (states, None) if return_stats else states

    out = states.clone()
    vis_idx = style_vision_indices(tags, states.shape[1], span=span).to(out.device)
    if vis_idx.numel() < 2:
        return (out, None) if return_stats else out

    stats = None
    for b in range(out.shape[0]):
        orig = out[b, vis_idx].float()
        orig_norm = orig.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x = orig
        topk_energy = None
        if use_svd:
            mu = x.mean(dim=0, keepdim=True)
            xc = x - mu
            u, s, vh = torch.linalg.svd(xc, full_matrices=False)
            k = max(1, min(int(keep_rank), s.numel()))
            total_e = (s * s).sum().clamp_min(1e-12)
            topk_energy = float((s[:k] * s[:k]).sum() / total_e)
            idx = torch.arange(s.numel(), device=s.device, dtype=s.dtype)
            decay = torch.where(idx < k, torch.ones_like(s),
                                torch.exp(-float(tail_decay) * (idx - k + 1)))
            x = mu + (u * (s * decay)) @ vh
        if mm > 0.0:
            mu = x.mean(dim=0, keepdim=True)
            x = torch.lerp(x, mu.expand_as(x), mm)
        x = x * (orig_norm / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if b == 0 and return_stats:
            cos = float(F.cosine_similarity(orig, x, dim=-1).mean())
            stats = {"n_vis": int(vis_idx.numel()), "topk_energy": topk_energy, "mean_cos": cos}
        out[b, vis_idx] = x.to(out.dtype)
    return (out, stats) if return_stats else out


_TERM_VEC_CACHE = {}
_TERM_VEC_CACHE_MAX = 64


def _encode_mean_no_sink(clip, text):
    clip_key = id(getattr(clip, "cond_stage_model", clip))
    key = (clip_key, text)
    cached = _TERM_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    s = cond[0][0][0].float()
    if s.shape[0] > 1:
        s = s[1:]
    vec = s.mean(dim=0).to("cpu")
    if len(_TERM_VEC_CACHE) >= _TERM_VEC_CACHE_MAX:
        _TERM_VEC_CACHE.pop(next(iter(_TERM_VEC_CACHE)))
    _TERM_VEC_CACHE[key] = vec
    return vec


def build_subject_basis(clip, drop_subject_text, base_prompt=SUBJECT_BASE_PROMPT):
    terms = [part.strip() for part in (drop_subject_text or "").replace(";", ",").split(",") if part.strip()]
    if not terms:
        return None
    base_vec = _encode_mean_no_sink(clip, base_prompt)
    dirs = []
    for term in terms:
        vec = _encode_mean_no_sink(clip, f"a picture of {term}") - base_vec
        n = vec.norm()
        if float(n) > 1e-6:
            dirs.append(vec / n)
    if not dirs:
        return None
    mat = torch.stack(dirs, dim=1)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q


def project_out_subject(states, tags, basis, strength=1.0, return_stats=False, span=None):
    s = float(strength)
    if basis is None or s <= 0.0:
        return (states, None) if return_stats else states
    out = states.clone()
    vis_idx = style_vision_indices(tags, states.shape[1], span=span).to(out.device)
    if vis_idx.numel() == 0:
        return (out, None) if return_stats else out

    stats = None
    for b in range(out.shape[0]):
        orig = out[b, vis_idx].float()
        orig_norm = orig.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = basis.to(device=orig.device, dtype=torch.float32)
        proj = (orig @ q) @ q.T
        x = orig - s * proj
        x = x * (orig_norm / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if b == 0 and return_stats:
            removed_frac = float((proj.norm(dim=-1) / orig_norm.squeeze(-1)).mean())
            cos = float(F.cosine_similarity(orig, x, dim=-1).mean())
            stats = {"rank": int(q.shape[1]), "removed_frac": removed_frac, "mean_cos": cos}
        out[b, vis_idx] = x.to(out.dtype)
    return (out, stats) if return_stats else out


# ---------------------------------------------------------------------------
# Style Tokens inspector: see what the subject-removal settings change
# ---------------------------------------------------------------------------

def picture_grid_rows(n_vis, grid_hw):
    """Rows (start, end) inside the vision tokens that hold the first picture's (gh x gw) patch grid.
    Qwen3-VL wraps each picture's patch tokens in a start and an end token that are also tagged vision."""
    g = int(grid_hw[0]) * int(grid_hw[1])
    if n_vis == g:
        return 0, g
    if n_vis >= g + 2:
        return 1, 1 + g
    return None


def vision_tokens(states, tags, span=None):
    """[n_vis, C] float32 CPU copy of the vision-tagged rows of the first batch item (within `span` if given), or None."""
    if states is None:
        return None
    idx = style_vision_indices(tags, states.shape[1], span=span)
    if idx.numel() == 0:
        return None
    return states[0, idx.to(states.device)].detach().float().cpu()


def make_inspect(image, grid_hw, before, after, basis=None, settings=None, note="", extra_lines=None):
    return {"image": image.detach().float().cpu(), "grid_hw": (int(grid_hw[0]), int(grid_hw[1])),
            "before": before, "after": after, "basis": basis, "settings": dict(settings or {}), "note": note,
            "extra_lines": list(extra_lines or [])}


def subject_scores(tokens, basis):
    """Per-token match to the subject words: cosine between the centred token and each basis direction
    (max over words). Centring removes what all patches share, so the map shows where, not whether."""
    x = tokens.float()
    xc = x - x.mean(dim=0, keepdim=True)
    q = basis.to(dtype=torch.float32)
    return ((xc @ q) / xc.norm(dim=-1, keepdim=True).clamp_min(1e-6)).max(dim=1).values


def _heat_rgb(values):
    """values [gh, gw] in [0, 1] -> [gh, gw, 3] (dark blue -> yellow -> red)."""
    v = values.clamp(0.0, 1.0).unsqueeze(-1)
    stops = torch.tensor([[0.10, 0.10, 0.45], [0.95, 0.85, 0.20], [0.85, 0.10, 0.10]])
    low = stops[0] + (stops[1] - stops[0]) * (v / 0.5).clamp(max=1.0)
    return torch.where(v < 0.5, low, stops[1] + (stops[2] - stops[1]) * ((v - 0.5) / 0.5))


def _overlay(image, grid_values, alpha=0.6):
    """image [H, W, 3] in [0, 1]; grid_values [gh, gw] in [0, 1] -> blended [H, W, 3] with a patch grid."""
    h, w = image.shape[0], image.shape[1]
    heat = _heat_rgb(grid_values).permute(2, 0, 1).unsqueeze(0)
    heat = F.interpolate(heat, size=(h, w), mode="nearest")[0].permute(1, 2, 0)
    grey = image.mean(dim=-1, keepdim=True).expand(-1, -1, 3)
    return (grey * (1.0 - alpha) + heat * alpha).clamp(0.0, 1.0)


def _norm01(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, 1e-8)


def render_inspect(payload, basis=None, words=""):
    """Build the inspector panel and report. Returns (image [1, H, W', 3], report str)."""
    from PIL import Image, ImageDraw

    image = payload["image"][0]
    before, after = payload["before"], payload["after"]
    gh, gw = payload["grid_hw"]
    settings = payload["settings"]
    lines = [f"{LOG_PREFIX} inspector"]
    if payload.get("note"):
        lines.append(payload["note"])
    extra_lines = list(payload.get("extra_lines") or [])
    if before is None:
        lines.append("No picture tokens in this conditioning (picture-free route), so there is nothing to inspect.")
        if extra_lines:
            lines.extend(extra_lines)
        return payload["image"][:1], "\n".join(lines)
    span = picture_grid_rows(before.shape[0], (gh, gw))
    lines.append(f"picture tokens: {before.shape[0]} (grid {gh} x {gw} = {gh * gw} patches"
                 + (", plus start/end tokens)" if span and span[0] == 1 else ")"))
    if span is None:
        lines.append("Token count does not match the picture grid; maps skipped.")
        return payload["image"][:1], "\n".join(lines)
    a, b = span
    xb, xa = before[a:b], after[a:b]
    change = (xa - xb).norm(dim=-1) / xb.norm(dim=-1).clamp_min(1e-6)
    cos = F.cosine_similarity(xa, xb, dim=-1)
    norms = xb.norm(dim=-1)
    active = {k: v for k, v in settings.items() if v not in (None, "", 0, 0.0, False)}
    lines.append("subject-removal settings: " + (", ".join(f"{k}={v}" for k, v in active.items()) or "none"))
    lines.append(f"change per patch: mean {float(change.mean()) * 100:.1f}%, max {float(change.max()) * 100:.1f}%, "
                 f"patches changed > 10%: {int((change > 0.10).sum())}/{change.numel()}, mean cosine {float(cos.mean()):.3f}")

    panels = [("style image (as encoded)", image)]
    if basis is not None:
        subj = subject_scores(xb, basis)
        top = subj >= torch.quantile(subj, 0.75)
        lines.append(f"subject words: {words or '(from drop_subject_text)'}; strongest-matching quarter of patches "
                     f"changed {float(change[top].mean()) * 100:.1f}% vs {float(change[~top].mean()) * 100:.1f}% elsewhere")
        if float(change.max()) > 1e-6:
            ratio = float(change[top].mean()) / max(float(change[~top].mean()), 1e-6)
            verdict = ("removal lands mostly on the subject" if ratio > 1.5 else
                       "removal is spread evenly (style and subject alike)" if ratio > 0.67 else
                       "removal lands mostly OFF the subject")
            lines.append(f"  -> {verdict} (ratio {ratio:.2f})")
        panels.append(("match to subject words", _overlay(image, _norm01(subj.view(gh, gw)))))
    else:
        lines.append("No subject words given: connect clip and type words (e.g. 'woman, face') for the subject map.")
    if float(change.max()) > 1e-6:
        panels.append((f"how much each patch changed (max {float(change.max()) * 100:.0f}%)",
                       _overlay(image, (change / change.max()).view(gh, gw))))
    else:
        panels.append(("no change (no subject removal active)", _overlay(image, torch.zeros(gh, gw))))
    panels.append(("token strength (norm)", _overlay(image, _norm01(norms.view(gh, gw)))))

    h, w = image.shape[0], image.shape[1]
    label_h, gap = 26, 8
    canvas = Image.new("RGB", (len(panels) * (w + gap) + gap, h + label_h + gap), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = None
    for i, (label, img) in enumerate(panels):
        x = gap + i * (w + gap)
        arr = (img.clamp(0.0, 1.0).numpy() * 255.0).round().astype("uint8")
        canvas.paste(Image.fromarray(arr), (x, label_h))
        draw.text((x, 5), label, fill=(0, 0, 0), font=font)
    if extra_lines:
        lines.extend(extra_lines)
    import numpy as np
    out = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)
    return out, "\n".join(lines)
