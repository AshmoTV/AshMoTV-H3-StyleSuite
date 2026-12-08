"""Automatic VLM style & craft captioning add-on for AshMoTV-H3-StyleSuite (MiniMax H3 Style Tokens).

Key capabilities:
- Removed Auto Medium Tag (H3) and `style_mediums.json` (modality-gap bias produced repetitive tags).
- Added `caption_focus` presets on `Auto Caption (VLM)`:
    * `art style & medium` (default — strict zero-anatomy style transfer)
    * `style + character design language` (captures 2D/3D/infographic figure proportions & silhouette grammar)
    * `surface material only` (for VFX masked material replacement — ignores scene & lighting)
    * `lighting & colour grade` (for relighting & cinematography transfer — ignores art medium)
    * `animation & craft physics` (for stop-motion, cut-paper pop-up, boiling ink, claymation cadence)
    * `custom` (uses the node's `instruction` text box verbatim)
- Multi-frame clip support: when `style_image` is a video batch (`B > 1`), automatically tiles up to 4
  evenly-spaced frames into a clean 2x2 (or 1x2) contact sheet so the VLM reads temporal craft & animation cues.
"""

from __future__ import annotations

import inspect
import logging
import re
import time

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

LOG_PREFIX = "[AshMoTV-H3-StyleSuite | Auto Style]"

MERGE_MODES = (
    "auto (image + probe)",
    "probe text (image-conditioned)",
    "pure text (Route A, zero bleed)",
    "keep node merge",
)

WORLD_PREFIX = "Every person, object, vehicle, and building in the video is made in this exact style and material: "

DEFAULT_VLM_INSTRUCTION = (
    "Describe ONLY the artistic medium, physical craft or material, line quality, brushwork or surface texture, "
    "shading technique, colour palette, and lighting of this image in 1 to 2 concise sentences. "
    "Do NOT mention any people, faces, characters, animals, objects, clothing, poses, or scene content. "
    "Write a single plain paragraph with no headings, bullet points, or preamble."
)

CAPTION_FOCUS_PRESETS = {
    "art style & medium": (
        DEFAULT_VLM_INSTRUCTION,
        WORLD_PREFIX,
    ),
    "style + character design language": (
        "Describe the artistic medium, surface texture, line weight, shading, colour palette, AND the abstract "
        "character-design grammar (such as stylized body proportions, geometric silhouette simplification, "
        "eye and facial abstraction, or flat-vector/infographic figure design) in 2 concise sentences. "
        "Do NOT mention any specific person's identity, gender, age, hair colour, specific clothing, poses, "
        "animals, or scene objects. Write a single plain paragraph with no headings, bullet points, or preamble.",
        "Every character, object, vehicle, and environment in the video follows this exact visual style and "
        "stylized character-design language: ",
    ),
    "surface material only": (
        "Describe ONLY the physical surface material, shader finish (matte, glossy, metallic, hammered, woven, "
        "carved, glazed, translucent), micro-texture, grain, and material colour of this reference in 1 to 2 "
        "concise sentences. Do NOT mention camera angle, background, lighting setup, people, faces, or object shapes. "
        "Write a single plain paragraph with no headings, bullet points, or preamble.",
        "The target surface is fabricated from this exact physical material and finish: ",
    ),
    "lighting & colour grade": (
        "Describe ONLY the lighting direction, light quality (hard, soft, rim, practical glow, ambient fill), "
        "exposure contrast, shadow rolloff, atmospheric haze, film grain, and colour grading palette of this "
        "image in 1 to 2 concise sentences. Do NOT mention any art medium, brushwork, people, objects, or scene "
        "content. Write a single plain paragraph with no headings, bullet points, or preamble.",
        "The entire scene is lit and colour-graded with this exact cinematography and atmosphere: ",
    ),
    "animation & craft physics": (
        "Describe the physical craft medium, materials, lighting, AND the animation grammar and motion feel "
        "shown across these frames (such as stop-motion cadence on 2s, rigid cut-paper standees or pop-up folds, "
        "tactile claymation shifts, boiling hand-drawn ink lines, or miniature tilt-shift focus) in 2 concise "
        "sentences. Do NOT mention specific characters, names, clothing, or plot objects. Write a single plain "
        "paragraph with no headings, bullet points, or preamble.",
        "The entire video is animated in this exact physical craft medium and animation grammar: ",
    ),
    "custom": (
        DEFAULT_VLM_INSTRUCTION,
        WORLD_PREFIX,
    ),
}

CAPTION_FOCUS_MODES = tuple(CAPTION_FOCUS_PRESETS.keys())

DEFAULT_FALLBACK_DESC = (
    "handcrafted stylized artwork with the exact medium, surface texture, line quality, shading, "
    "and colour palette of the reference image, not a photograph."
)

_REFUSAL_PATTERNS = (
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "cannot assist",
    "unable to describe",
    "unable to analyze",
    "unable to process",
    "as an ai",
    "sorry, i",
    "i apologize",
    "cannot fulfill",
)

_LEADIN_RE = re.compile(
    r"^(?:(?:art\s+)?style(?:\s+description)?|description|medium|caption|answer|output)\s*[:\-]\s*",
    flags=re.IGNORECASE,
)


def resolve_merge_mode(node_merge, addon_merge_mode):
    """Map the unified add-on `merge_mode` onto the effective Style Tokens merge mode."""
    if addon_merge_mode == "auto (image + probe)":
        return "image tokens + probe text"
    if addon_merge_mode == "probe text (image-conditioned)":
        return "probe text"
    if addon_merge_mode == "pure text (Route A, zero bleed)":
        return "pure text"
    return node_merge


def resolve_caption_focus(caption_focus="art style & medium", custom_instruction=""):
    """Return `(instruction, world_prefix)` for the selected `caption_focus` preset."""
    focus = caption_focus if caption_focus in CAPTION_FOCUS_PRESETS else "art style & medium"
    preset_inst, preset_prefix = CAPTION_FOCUS_PRESETS[focus]
    if focus == "custom":
        inst = (custom_instruction or "").strip() or preset_inst
        return inst, preset_prefix
    return preset_inst, preset_prefix


# ---------------------------------------------------------------------------
# Image prep (single-frame + multi-frame contact sheet), safeguards, VRAM offload
# ---------------------------------------------------------------------------

def _fit_mask_2d(mask, h, w, frame_idx=0):
    m = mask.detach().cpu().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        idx = min(max(int(frame_idx), 0), m.shape[0] - 1)
        m = m[idx:idx + 1].unsqueeze(0)
    elif m.ndim == 4:
        idx = min(max(int(frame_idx), 0), m.shape[0] - 1)
        m = m[idx:idx + 1, :1]
    else:
        raise ValueError(f"{LOG_PREFIX} expected a 2D/3D/4D subject_mask, got {tuple(mask.shape)}")
    if m.shape[-2] != h or m.shape[-1] != w:
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return m[0, 0].clamp(0.0, 1.0)


def _apply_subject_mask_to_frame(frame_hwc, subject_mask, frame_idx=0):
    nh, nw, _ = frame_hwc.shape
    m = _fit_mask_2d(subject_mask, nh, nw, frame_idx=frame_idx)
    keep = (1.0 - m).clamp(0.0, 1.0)
    keep_sum = float(keep.sum().item())
    if keep_sum > 1e-4:
        fill = (frame_hwc * keep.unsqueeze(-1)).sum(dim=(0, 1), keepdim=True) / keep_sum
        return (frame_hwc * keep.unsqueeze(-1) + fill * m.unsqueeze(-1)).clamp(0.0, 1.0)
    return frame_hwc


def prepare_vlm_image(style_image, max_side=512, subject_mask=None, apply_mask=False, multi_frame=True):
    """Resize `style_image` for VLM captioning and optionally neutralize masked subject pixels (1 = hide).

    When `style_image` is a video batch (`B > 1`) and `multi_frame=True`, samples up to 4 evenly-spaced
    frames and tiles them into a 1x2 or 2x2 contact sheet so the VLM can inspect temporal craft & animation cues.
    """
    n_frames = int(style_image.shape[0])
    target_side = max(64, int(max_side))

    if multi_frame and n_frames > 1:
        n_pick = 2 if n_frames == 2 else 4
        indices = torch.linspace(0, n_frames - 1, n_pick).round().long().tolist()
        frames = []
        for idx in indices:
            fr = style_image[idx, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
            if apply_mask and subject_mask is not None:
                fr = _apply_subject_mask_to_frame(fr, subject_mask, frame_idx=idx)
            frames.append(fr)
        if n_pick == 2:
            sheet = torch.cat(frames, dim=1)
        else:
            top = torch.cat((frames[0], frames[1]), dim=1)
            bot = torch.cat((frames[2], frames[3]), dim=1)
            sheet = torch.cat((top, bot), dim=0)
        img = sheet.unsqueeze(0)
        h, w = int(img.shape[1]), int(img.shape[2])
        if max(h, w) > target_side or (h % 32 != 0) or (w % 32 != 0):
            scale = min(1.0, target_side / max(h, w))
            tw = max(32, round(w * scale / 32) * 32)
            th = max(32, round(h * scale / 32) * 32)
            img = comfy.utils.common_upscale(
                img.movedim(-1, 1), tw, th, "lanczos", "disabled"
            ).movedim(1, -1).clamp(0.0, 1.0)
        return img

    img = style_image[:1, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
    h, w = int(img.shape[1]), int(img.shape[2])
    if max(h, w) > target_side or (h % 32 != 0) or (w % 32 != 0):
        scale = min(1.0, target_side / max(h, w))
        tw = max(32, round(w * scale / 32) * 32)
        th = max(32, round(h * scale / 32) * 32)
        img = comfy.utils.common_upscale(
            img.movedim(-1, 1), tw, th, "lanczos", "disabled"
        ).movedim(1, -1).clamp(0.0, 1.0)
    if apply_mask and subject_mask is not None:
        img = _apply_subject_mask_to_frame(img[0], subject_mask, frame_idx=0).unsqueeze(0)
    return img


def _trim_repetition_loop(text):
    """Trim degenerate Qwen3-VL-4B word/phrase repeat loops if any slip past repetition_penalty."""
    cleaned = re.sub(r"\b((?:\w+(?:[\s,\-]+|$)){2,8}?)\1{2,}", r"\1", text, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    seen = set()
    kept = []
    for p in parts:
        key = re.sub(r"\W+", " ", p.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(p)
    return " ".join(kept) if kept else cleaned


def clean_vlm_caption(raw_text, fallback=DEFAULT_FALLBACK_DESC, prefix=WORLD_PREFIX):
    """Sanitize raw VLM output: strip `<think>` blocks, handle refusals/empty/loops, enforce focus prefix."""
    text = str(raw_text or "")
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if "<think>" in text.lower():
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    text = re.sub(r"<\|[^|>]+?\|>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("\"'` ")
    text = _LEADIN_RE.sub("", text).strip().strip("\"'` ")
    text = _trim_repetition_loop(text).strip()

    low = text.lower()
    is_refusal = any(pat in low for pat in _REFUSAL_PATTERNS)
    words = re.findall(r"[A-Za-z0-9]+", text)
    if is_refusal or len(words) < 4:
        body = fallback.strip()
        used_fallback = True
    else:
        body = text
        used_fallback = False

    if prefix:
        p_norm = prefix.strip()
        if not body.lower().startswith(p_norm.lower()):
            body = f"{prefix}{body}"
    return body, used_fallback


def _filter_kwargs(fn, kwargs):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def unload_vlm_clip(vlm_clip):
    """Best-effort KV-cache cleanup and GPU unload of ONLY the VLM CLIP model so H3's 32B/DiT get full VRAM."""
    try:
        csm = getattr(vlm_clip, "cond_stage_model", None)
        if csm is not None:
            for attr in ("past_key_values", "kv_cache", "_kv_cache"):
                if hasattr(csm, attr):
                    try:
                        setattr(csm, attr, None)
                    except Exception:
                        pass
        patcher = getattr(vlm_clip, "patcher", None)
        if patcher is not None:
            unload = getattr(comfy.model_management, "unload_model_and_clones", None)
            if callable(unload):
                unload(patcher)
            elif hasattr(patcher, "unpatch_model"):
                patcher.unpatch_model(device_to=getattr(patcher, "offload_device", torch.device("cpu")))
        soft_empty = getattr(comfy.model_management, "soft_empty_cache", None)
        if callable(soft_empty):
            soft_empty()
    except Exception as exc:
        logging.debug(f"{LOG_PREFIX} VLM unload skipped: {exc}")


def run_vlm_caption(
    vlm_clip,
    style_image,
    caption_focus="art style & medium",
    instruction="",
    max_side=512,
    max_length=160,
    do_sample=False,
    repetition_penalty=1.1,
    thinking=False,
    seed=0,
    subject_mask=None,
    apply_mask=False,
    unload_after=True,
    multi_frame=True,
):
    """Run ComfyUI's native `clip.tokenize -> clip.generate -> clip.decode` captioning on `vlm_clip`."""
    if not (hasattr(vlm_clip, "tokenize") and hasattr(vlm_clip, "generate") and hasattr(vlm_clip, "decode")):
        raise ValueError(
            f"{LOG_PREFIX} vlm_clip does not expose ComfyUI's native tokenize/generate/decode API. "
            "Load your Qwen3-VL-4B checkpoint with ComfyUI's built-in CLIPLoader (type='krea2')."
        )

    prompt, prefix = resolve_caption_focus(caption_focus, custom_instruction=instruction)
    img = prepare_vlm_image(
        style_image, max_side=max_side, subject_mask=subject_mask,
        apply_mask=apply_mask, multi_frame=multi_frame,
    )
    t0 = time.time()
    raw_text = ""
    try:
        tok_kw = _filter_kwargs(
            vlm_clip.tokenize,
            {"images": [img], "min_length": 1, "thinking": bool(thinking)},
        )
        tokens = vlm_clip.tokenize(prompt, **tok_kw)

        gen_kw = _filter_kwargs(
            vlm_clip.generate,
            {
                "do_sample": bool(do_sample),
                "max_length": int(max_length),
                "repetition_penalty": float(repetition_penalty),
                "seed": int(seed),
            },
        )
        with torch.inference_mode():
            gen_out = vlm_clip.generate(tokens, **gen_kw)

        dec_kw = _filter_kwargs(vlm_clip.decode, {"skip_special_tokens": True})
        decoded = vlm_clip.decode(gen_out, **dec_kw)
        if isinstance(decoded, (list, tuple)):
            raw_text = " ".join(str(x) for x in decoded if x is not None)
        else:
            raw_text = str(decoded or "")
    finally:
        if unload_after:
            unload_vlm_clip(vlm_clip)

    caption, used_fallback = clean_vlm_caption(raw_text, prefix=prefix)
    elapsed = time.time() - t0
    meta = {
        "raw": raw_text,
        "used_fallback": used_fallback,
        "elapsed_s": elapsed,
        "focus": caption_focus,
        "masked": bool(apply_mask and subject_mask is not None),
        "multi_frame": bool(multi_frame and int(style_image.shape[0]) > 1),
        "img_hw": (int(img.shape[1]), int(img.shape[2])),
    }
    logging.info(
        f"{LOG_PREFIX} VLM caption [{caption_focus}] ({elapsed:.2f}s, {img.shape[2]}x{img.shape[1]}"
        f"{', multi-frame' if meta['multi_frame'] else ''}"
        f"{', masked' if meta['masked'] else ''}{', fallback' if used_fallback else ''}): {caption}"
    )
    return caption, meta


# ---------------------------------------------------------------------------
# Structured Single-Pass VLM Director Analysis (4-Regime Classifier)
# ---------------------------------------------------------------------------

DIRECTOR_REGIMES = ("linework", "2d_art", "3d_craft", "photo_grade")

_REGIME_KEYWORDS = (
    ("3d_craft", (
        "3d_craft", "3d craft", "embroidery", "embroidered", "stitch", "woven", "linen", "burlap",
        "fabric", "textile", "crochet", "knit", "yarn", "wool", "felt", "clay", "plasticine",
        "ceramic", "porcelain", "glaze", "woodcarving", "carved wood", "wooden", "papercraft",
        "paper craft", "origami", "diorama", "miniature", "stop-motion", "stop motion", "puppet",
        "figurine", "sculpt", "bead", "mosaic", "stained glass", "lego", "plush", "macrame", "3d render",
    )),
    ("linework", (
        "linework", "line work", "line art", "line-art", "woodcut", "linocut", "engraving", "etching",
        "hatching", "crosshatch", "calligram", "typography", "letterform", "ink drawing", "pen sketch",
        "pencil sketch", "charcoal sketch", "pixel art", "pixel-art", "cel-shaded", "cel shaded",
        "manga", "black ink", "monochrome ink",
    )),
    ("photo_grade", (
        "photo_grade", "photo grade", "photograph", "cinematic lighting", "film still", "live-action",
        "live action", "color grade", "colour grade", "film grain", "anamorphic", "editorial photo",
    )),
)


def _director_vlm_prompt(caption_focus="art style & medium"):
    if caption_focus == "surface material only":
        cap_goal = "1 to 2 concise sentences describing ONLY the physical surface material, finish, micro-texture, and colour"
    elif caption_focus == "lighting & colour grade":
        cap_goal = "1 to 2 concise sentences describing ONLY the lighting direction, contrast, atmosphere, and colour grade"
    elif caption_focus == "animation & craft physics":
        cap_goal = "1 to 2 concise sentences describing ONLY the physical craft medium, materials, and stop-motion or animation feel"
    else:
        cap_goal = ("1 to 2 concise sentences describing ONLY the artistic medium, physical craft or material, "
                    "surface texture, shading, colour palette, and abstract character-design grammar")

    return (
        "Analyze the visual style of this reference image. "
        "Reply in EXACTLY these 4 lines with no extra text or markdown:\n"
        "REGIME: <choose exactly one: linework | 2d_art | 3d_craft | photo_grade>\n"
        "CLUTTERED_BG: <yes if an isolated 3D craft figurine/object sits in front of a busy/blurry bokeh photo background, otherwise no>\n"
        "TINY_DETAIL: <yes if the style consists of very fine small typography, dense tiny text, or razor-thin sparse lines on a vast empty background, otherwise no>\n"
        f"CAPTION: <{cap_goal}. Do NOT mention specific people, animals, objects, or quote any words from the image.>\n"
        "Definitions: linework = 2D ink, woodcut, engraving, sketch, typography, pixel art, crisp cel-anime; "
        "2d_art = watercolor, gouache, oil, pastel, crayon, flat vector, comic, collage; "
        "3d_craft = real or 3D-rendered tactile materials like embroidery, felt, crochet, clay, ceramic, carved wood, papercraft, sculpts, textiles; "
        "photo_grade = realistic photography or cinematic live-action lighting/colour grade."
    )


def _normalize_regime_token(val, fallback_text=""):
    low = str(val or "").strip().lower().replace("-", "_")
    if low in DIRECTOR_REGIMES:
        return low
    for regime, kws in _REGIME_KEYWORDS:
        if any(k in low for k in kws):
            return regime
    if "2d" in low or "paint" in low or "vector" in low or "illustrat" in low or "comic" in low or "watercolor" in low:
        return "2d_art"
    # Secondary heuristic on caption prose only if header token was missing/unparseable
    ft = str(fallback_text or "").lower()
    if ft:
        for regime, kws in _REGIME_KEYWORDS:
            if any(k in ft for k in kws):
                return regime
    return "2d_art"


def parse_vlm_director_output(raw_text, prefix=WORLD_PREFIX):
    """Parse structured 4-line VLM Director response into `(regime, cluttered_bg, tiny_detail, caption, parsed_ok)`."""
    text = str(raw_text or "")
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if "<think>" in text.lower():
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    text = re.sub(r"<\|[^|>]+?\|>", " ", text).strip()

    m_reg = re.search(r"^\s*REGIME\s*[:\-]\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    m_bg = re.search(r"^\s*CLUTTERED_BG\s*[:\-]\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    m_td = re.search(r"^\s*TINY_DETAIL\s*[:\-]\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    m_cap = re.search(r"^\s*CAPTION\s*[:\-]\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)

    if m_cap:
        cap_raw = m_cap.group(1).strip()
        # Strip any accidental trailing header lines if the model repeated them
        cap_raw = re.split(r"\n\s*(?:REGIME|CLUTTERED_BG|TINY_DETAIL)\s*[:\-]", cap_raw, maxsplit=1, flags=re.IGNORECASE)[0]
    else:
        # Remove any header lines so they never leak into the caption prose
        cap_lines = [
            ln for ln in text.splitlines()
            if not re.match(r"^\s*(?:REGIME|CLUTTERED_BG|TINY_DETAIL)\s*[:\-]", ln, flags=re.IGNORECASE)
        ]
        cap_raw = " ".join(ln.strip() for ln in cap_lines if ln.strip())

    caption, used_fallback = clean_vlm_caption(cap_raw, prefix=prefix)
    parsed_ok = bool(m_reg)
    regime = _normalize_regime_token(m_reg.group(1) if m_reg else "", fallback_text="" if used_fallback else cap_raw)
    cluttered_bg = bool(m_bg and m_bg.group(1).strip().lower().startswith(("y", "true", "1")))
    tiny_detail = bool(m_td and m_td.group(1).strip().lower().startswith(("y", "true", "1")))
    return {
        "regime": regime,
        "cluttered_bg": cluttered_bg,
        "tiny_detail": tiny_detail,
        "caption": caption,
        "parsed_ok": parsed_ok,
        "used_fallback": used_fallback,
        "raw": raw_text,
    }


def run_vlm_director_analysis(
    vlm_clip,
    style_image,
    caption_focus="art style & medium",
    max_side=512,
    max_length=192,
    subject_mask=None,
    apply_mask=False,
    unload_after=True,
    multi_frame=True,
):
    """Single-pass VLM call returning structured regime classification + cluttered BG + tiny detail + clean caption."""
    if not (hasattr(vlm_clip, "tokenize") and hasattr(vlm_clip, "generate") and hasattr(vlm_clip, "decode")):
        raise ValueError(
            f"{LOG_PREFIX} vlm_clip does not expose ComfyUI's native tokenize/generate/decode API. "
            "Load your Qwen3-VL-4B checkpoint with ComfyUI's built-in CLIPLoader (type='krea2')."
        )

    _, prefix = resolve_caption_focus(caption_focus)
    prompt = _director_vlm_prompt(caption_focus)
    img = prepare_vlm_image(
        style_image, max_side=max_side, subject_mask=subject_mask,
        apply_mask=apply_mask, multi_frame=multi_frame,
    )
    t0 = time.time()
    raw_text = ""
    try:
        tok_kw = _filter_kwargs(
            vlm_clip.tokenize,
            {"images": [img], "min_length": 1, "thinking": False},
        )
        tokens = vlm_clip.tokenize(prompt, **tok_kw)
        gen_kw = _filter_kwargs(
            vlm_clip.generate,
            {"do_sample": False, "max_length": int(max_length), "repetition_penalty": 1.1, "seed": 0},
        )
        with torch.inference_mode():
            gen_out = vlm_clip.generate(tokens, **gen_kw)
        dec_kw = _filter_kwargs(vlm_clip.decode, {"skip_special_tokens": True})
        decoded = vlm_clip.decode(gen_out, **dec_kw)
        raw_text = " ".join(str(x) for x in decoded if x is not None) if isinstance(decoded, (list, tuple)) else str(decoded or "")
    finally:
        if unload_after:
            unload_vlm_clip(vlm_clip)

    parsed = parse_vlm_director_output(raw_text, prefix=prefix)
    parsed["elapsed_s"] = time.time() - t0
    logging.info(
        f"{LOG_PREFIX} VLM Director ({parsed['elapsed_s']:.2f}s, {img.shape[2]}x{img.shape[1]}): "
        f"regime={parsed['regime']}, cluttered_bg={parsed['cluttered_bg']}, tiny_detail={parsed['tiny_detail']} | "
        f"caption: {parsed['caption']}"
    )
    return parsed
