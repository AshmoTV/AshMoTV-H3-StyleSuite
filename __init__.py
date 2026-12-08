"""AshMoTV-H3-StyleSuite: MiniMax H3 Video & Image Style Transfer, VFX Masked Reskin, Animated Reference & Identity Lock.

Menu layout (`AshMoTV-H3-StyleSuite`):
- Core (`AshMoTV-H3-StyleSuite`):
    * AshMoTV H3 Auto Style Director (3-control all-in-one planner)
    * AshMoTV H3 Shared Attention (Simple / Advanced)
    * AshMoTV H3 Style Tokens (Simple / Advanced)
    * AshMoTV H3 Prompt Builder
    * AshMoTV H3 Style Tokens Inspector
- Add-ons (`AshMoTV-H3-StyleSuite/add-ons`):
    * SA: StyleID++ (PDR + ACR), Target Mask (VFX), Animated Reference, Anti-Reference, Head Profile (Style / Content)
    * ST: Auto Caption (VLM) (with caption_focus & multi-frame contact sheets)
- Advanced Overrides (`AshMoTV-H3-StyleSuite/advanced-overrides`):
    * SA: V2V / I2I Restyle, Output AdaIN & Colour, Extra Styles, Anti-Leak, Schedules
    * ST: Subject Removal
- Tools (`AshMoTV-H3-StyleSuite/tools`):
    * Head Probe (H3 Video & H3 Image), Style Swatch, Frame Hold (Animate on 2s/3s)
- Experimental (`AshMoTV-H3-StyleSuite/experimental`):
    * NVQG, StyleComposer Texture, Ref Inversion, Picture Token Gate, Velocity Guidance, Style Delta Boost

Every add-on is off until connected. Connecting the same add-on twice: the later one wins.
Legacy V026 node IDs remain registered (hidden/deprecated) so existing workflows continue to load and execute seamlessly.
"""

import inspect
import logging
import math

from typing_extensions import override

import torch

import comfy.model_base
import comfy.utils
import node_helpers
from comfy_api.latest import ComfyExtension, io

from . import h3_auto_director as ad
from . import h3_auto_style as auto_st
from . import h3_head_probe as hp
from . import h3_prompts as pr
from . import h3_shared as hs
from . import h3_style_tokens as st
from . import h3_swatch as sw
from . import h3_tooltips as tt

SUITE_NAME = "AshMoTV-H3-StyleSuite"
CANVAS_MULTIPLE = 32
CAT = "AshMoTV-H3-StyleSuite"
CAT_ADD = CAT + "/add-ons"
CAT_OVR = CAT + "/advanced-overrides"
CAT_TOOLS = CAT + "/tools"
CAT_EXP = CAT + "/experimental"

SA_ADDONS_TYPE = "ASHMOTV_H3_SA_ADDONS"
ST_ADDONS_TYPE = "ASHMOTV_H3_ST_ADDONS"
ST_INSPECT_TYPE = "ASHMOTV_H3_ST_INSPECT"

SA_ADDONS_LEGACY_TYPE = "H3_SA_ADDONS_V026"
ST_ADDONS_LEGACY_TYPE = "H3_ST_ADDONS_V026"
ST_INSPECT_LEGACY_TYPE = "H3_ST_INSPECT_V026"

SA_ADDONS = io.Custom(SA_ADDONS_TYPE)
ST_ADDONS = io.Custom(ST_ADDONS_TYPE)
ST_INSPECT = io.Custom(ST_INSPECT_TYPE)

SA_ADDONS_IN = io.Custom(f"{SA_ADDONS_TYPE},{SA_ADDONS_LEGACY_TYPE}")
ST_ADDONS_IN = io.Custom(f"{ST_ADDONS_TYPE},{ST_ADDONS_LEGACY_TYPE}")
ST_INSPECT_IN = io.Custom(f"{ST_INSPECT_TYPE},{ST_INSPECT_LEGACY_TYPE}")

SA_ADDONS_LEGACY = io.Custom(SA_ADDONS_LEGACY_TYPE)
ST_ADDONS_LEGACY = io.Custom(ST_ADDONS_LEGACY_TYPE)
ST_INSPECT_LEGACY = io.Custom(ST_INSPECT_LEGACY_TYPE)

PROBE_TEXT = (
    "Every frame of the video is drawn in exactly the art style of this picture: the same medium and technique, "
    "the same line quality and outlines, the same colour palette, the same shading and the same paper and print "
    "texture. The people, the vehicles and the buildings are all rendered in this picture's art style, not as a "
    "photograph."
)

# Core defaults (r157 baseline). Everything an add-on does not set keeps these values.
SA_BASE = dict(
    high_scale_start=0.0, high_scale_end=0.1, low_scale_start=1.4, low_scale_end=1.6, beta=2.5,
    time_scale=1.0, nope_scale=1.0, time_mode="every_frame", blocks="0-999", start_percent=0.05, end_percent=1.0,
    apply_to="cond_and_uncond", ref_seed=0, debug=False, ref_bias=0.0, share_mode="fixed",
    ref_share_start=0.20, ref_share_end=0.25, guidance=1.0, ref_sigma_scale=0.75,
    picture_token_blocks="0-999", picture_token_text_blocks="0-999", picture_gate_end_percent=1.0,
    picture_gate_bias=-10000.0, ref_inversion="off", inversion_gamma=0.5, inversion_steps=0,
    output_adain=0.0, output_adain_schedule="late", output_adain_scope="spatial_only", output_adain_blocks="40-49",
    output_adain_mode="full", color_calibration=0.0, color_calibration_schedule="late", preserve_luma=0.0,
    ref_share_curve=None, ref_share_points="", nope_scale_points="", time_scale_points="",
    nvqg=0.0, nvqg_leak="freq_contrast", nvqg_share=0.7, nvqg_end_percent=0.5, nvqg_high_scale=1.2,
    nvqg_nope_scale=1.5, v_shuffle=0.0, v_shuffle_end=0.6, ref_temp_start=1.0, ref_temp_end=1.0,
    subject_mask_bias=-10000.0, head_pic_gate_text=True, head_max_share=0.45,
    ortho_strength=0.0, ortho_mode="anti_only", ortho_end_percent=0.45, band_mid_start=1.0, band_low_gain=1.0,
    band_high_gain=1.0, band_end_percent=0.5, band_low_cut=0.08, band_high_cut=0.40, vel_guidance_strip_picture=True,
    composer=False, composer_key_adain=1.0, composer_cap_early=0.25, composer_cap_mid=0.50, composer_cap_late=1.0,
    composer_mid_at=0.43, composer_late_at=0.71, composer_share="joint", composer_hot_ratio=2.0, composer_hot_floor=0.0,
    preserve_motion=0.0, preserve_motion_end=-1.0,
    ref_video_end_percent=1.0, ref_video_fade=0.0, ref_video_blocks="0-999", cut_ref_images=False, cut_ref_video_vision=True,
    target_mask_invert=False, target_mask_feather=0.0, target_mask_outside_scale=0.0, target_mask_lock_bg=True,
    animated_ref_mode="cycle", animated_ref_speed=1.0, animated_ref_offset=0,
    anti_ref_strength=0.0, anti_ref_mode="single_pass_fast", anti_ref_end_percent=0.7,
    pdr_no_rope=False, acr_enabled=False, acr_kappa_q=16, acr_kappa_s=32,
    acr_lambda_self=0.20, acr_lambda_aff=0.20, acr_blocks="18-45", acr_end_percent=1.0,
    acr_temporal_neighbors=True, acr_head_chunk=8,
)

# Node-facing name -> (SharedConfig field, parser)
SA_PARSE = {
    "blocks": ("blocks", hs.parse_blocks),
    "picture_token_blocks": ("picture_blocks", hs.parse_blocks),
    "picture_token_text_blocks": ("picture_text_blocks", hs.parse_blocks),
    "output_adain_blocks": ("output_adain_blocks", hs.parse_blocks),
    "ref_video_blocks": ("ref_video_blocks", hs.parse_blocks),
    "acr_blocks": ("acr_blocks", hs.parse_blocks),
    "ref_share_curve": ("ref_share_curve", hs.curve_values),
    "ref_share_points": ("ref_share_points", hs.parse_share_points),
    "nope_scale_points": ("nope_scale_points", lambda t: hs.parse_curve_points(t, "nope_scale_points")),
    "time_scale_points": ("time_scale_points", lambda t: hs.parse_curve_points(t, "time_scale_points")),
}


def chain(addons, name, cfg=None, **objects):
    """Merge one add-on into the incoming chain (a new dict; the input is not modified)."""
    out = {"cfg": {}, "obj": {}, "names": [], "soft_keys": set()}
    if addons:
        out["cfg"].update(addons.get("cfg", {}))
        out["obj"].update(addons.get("obj", {}))
        out["names"] = list(addons.get("names", []))
        out["soft_keys"] = set(addons.get("soft_keys") or ())
    if name in out["names"]:
        logging.warning(f"[{SUITE_NAME}] add-on '{name}' is connected twice; the later one wins")
    out["names"].append(name)
    new_cfg = cfg or {}
    out["cfg"].update(new_cfg)
    # Any key explicitly set by a later manual add-on ceases to be a soft Auto Director default
    out["soft_keys"].difference_update(new_cfg.keys())
    out["obj"].update(objects)
    return out


def addons_input(kind=SA_ADDONS_IN):
    return kind.Input("addons", optional=True, tooltip="Chain add-on nodes here (optional).")


def _snap(n):
    return max(CANVAS_MULTIPLE, round(n / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


def _target_size(image, width, height, fit):
    src_h, src_w = image.shape[1], image.shape[2]
    if width <= 0 or height <= 0:
        return _snap(src_w), _snap(src_h)
    w, h = _snap(width), _snap(height)
    if fit == "keep aspect":
        scale = math.sqrt((w * h) / (src_w * src_h))
        w, h = _snap(src_w * scale), _snap(src_h * scale)
    return w, h


def _encode_style(vae, image, width, height, fit, is_image_model=False, max_frames=16):
    """VAE-encode a single style image or multi-frame animated style clip."""
    w, h = _target_size(image, width, height, fit)
    n_in = int(image.shape[0])
    if is_image_model or n_in <= 1 or int(max_frames) <= 1:
        frames = image[:1, ..., :3]
    else:
        mf = max(1, int(max_frames))
        if n_in > mf:
            idx = torch.linspace(0, n_in - 1, mf).round().long()
            frames = image[idx, ..., :3]
        else:
            frames = image[..., :3]
    samples = frames.movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, w, h, "lanczos", "center" if fit == "crop" else "disabled")
    encoded = vae.encode(samples.movedim(1, -1))
    if is_image_model:
        if encoded.ndim not in (4, 5) or (encoded.ndim == 5 and encoded.shape[2] != 1):
            raise ValueError(f"{hs.LOG_PREFIX} expected a single-image latent from the VAE, got {tuple(encoded.shape)}")
    elif encoded.ndim != 5 or encoded.shape[2] < 1:
        raise ValueError(f"{hs.LOG_PREFIX} expected a 5D video latent from the VAE, got {tuple(encoded.shape)}")
    return encoded.to(device="cpu", dtype=torch.float32)


def _resize_mask(mask, image, width, height, fit):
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
        raise ValueError(f"{hs.LOG_PREFIX} expected a 2D/3D/4D subject_mask, got {tuple(mask.shape)}")
    w, h = _target_size(image, width, height, fit)
    resized = comfy.utils.common_upscale(m.expand(1, 3, -1, -1), w, h, "area", "center" if fit == "crop" else "disabled")
    return resized[:, :1].clamp(0.0, 1.0)


def _differs_from_base(key, value):
    if key not in SA_BASE:
        return True
    base = SA_BASE[key]
    if isinstance(base, float) and isinstance(value, (int, float)):
        return abs(float(value) - float(base)) > 1e-6
    return value != base


def resolve_fields(core, addons):
    """Core settings + add-on settings -> (SharedConfig keyword fields, add-on objects).

    Keys listed in `addons['soft_keys']` (emitted by H3 Auto Style Director) act as soft defaults:
    they apply when the Shared Attention node slider is still at its default (`SA_BASE`), while any
    slider the user explicitly edits on H3 Shared Attention (e.g. `start_percent`, `ref_share_start`,
    `ref_sigma_scale`, `blocks`) takes precedence over Auto Style Director.
    """
    raw = dict(SA_BASE)
    raw.update(core)
    obj = {}
    if addons:
        soft = set(addons.get("soft_keys") or ())
        user_overrides = []
        for k, v in addons.get("cfg", {}).items():
            if k in soft and k in core and _differs_from_base(k, core[k]):
                user_overrides.append(f"{k}={core[k]} (overrode Auto Director {v})")
                continue
            raw[k] = v
        if user_overrides:
            logging.info(f"{hs.LOG_PREFIX} user Shared Attention slider(s) took precedence: " + ", ".join(user_overrides))
        obj = addons.get("obj", {})
    fields = {}
    for key, value in raw.items():
        if key in SA_PARSE:
            name, parse = SA_PARSE[key]
            fields[name] = parse(value)
        else:
            fields[key] = value
    return fields, obj


def build_shared(model, vae, style_image, style_prompt, width, height, fit, core, addons):
    """Shared by the Simple and Advanced nodes: core settings + add-ons -> patched model."""
    h3_cls = getattr(comfy.model_base, "MiniMaxH3", None)
    h3_img_cls = getattr(comfy.model_base, "MiniMaxH3Image", None)
    valid_types = tuple(c for c in (h3_cls, h3_img_cls) if c is not None)
    if valid_types and not isinstance(model.model, valid_types):
        raise ValueError(f"{hs.LOG_PREFIX} expects a MiniMax H3 video or image model, got {type(model.model).__name__}")
    is_image_model = hs.is_h3_image_model(model.model)
    fields, obj = resolve_fields(core, addons)
    if addons:
        logging.info(f"{hs.LOG_PREFIX} add-ons: {', '.join(addons.get('names', [])) or 'none'}")

    max_ref_frames = int(fields.pop("max_ref_frames", 1))
    if not is_image_model and int(style_image.shape[0]) > 1 and max_ref_frames <= 1:
        logging.info(f"{hs.LOG_PREFIX} style_image has {int(style_image.shape[0])} frames; using frame 0 only "
                     "(connect AshMoTV H3 SA Add-on: Animated Reference to use all frames)")
    style_weight_1 = float(fields.pop("style_weight_1", 1.0))

    latent = _encode_style(vae, style_image, width, height, fit, is_image_model=is_image_model, max_frames=max_ref_frames)
    ref_mask = _resize_mask(obj.get("subject_mask"), style_image, width, height, fit)
    target_mask = obj.get("target_mask")

    ref_context = ref_tags = style_token_span = style_cond_len = None
    if style_prompt:
        ref_context = style_prompt[0][0].to("cpu")
        sp_meta = style_prompt[0][1]
        ref_tags = sp_meta.get("minimax_token_tags")
        style_token_span = sp_meta.get("h3_style_token_span")
        style_cond_len = sp_meta.get("h3_style_cond_len")

    stream_head_weights = pic_head_keep = None
    head = obj.get("head")
    if head:
        prof_file = hp.resolve_profile_path(head["profile"], head.get("path", ""))
        if prof_file is None:
            logging.warning(f"{hs.LOG_PREFIX} Head Profile add-on is connected but no profile is selected")
        else:
            prof = hp.load_profile(prof_file)
            polarity = head.get("polarity", "style")
            stream_head_weights = hp.compute_stream_head_weights(
                prof.get("stream_purity"), mode=head["stream_mode"], strength=head["stream_strength"],
                keep_frac=head["stream_keep_frac"], preserve_share=head["preserve_share"],
                blocks=fields["blocks"], max_mult=head["max_mult"], polarity=polarity)
            pic_head_keep = hp.compute_pic_head_keep(
                prof.get("pic_purity"), pic_mass=prof.get("pic_mass"), mode=head["pic_mode"],
                keep_frac=head["pic_keep_frac"], polarity=polarity)

    cfg = hs.SharedConfig(**fields)

    extra = []
    for n, (image, weight) in enumerate(obj.get("extra_styles", []), start=1):
        if image is None or weight <= 0.0:
            continue
        own = style_prompt[n] if style_prompt and len(style_prompt) > n else None
        extra.append(hs.extra_reference(
            _encode_style(vae, image, width, height, fit, is_image_model=is_image_model, max_frames=max_ref_frames),
            weight,
            own[0].to("cpu") if own else None,
            own[1].get("minimax_token_tags") if own else None,
        ))

    anti_ref = None
    anti_img = obj.get("anti_style_image")
    if anti_img is not None and float(cfg.anti_ref_strength) > 0.0:
        anti_sp = obj.get("anti_style_prompt")
        anti_lat = _encode_style(vae, anti_img, width, height, fit, is_image_model=is_image_model, max_frames=max_ref_frames)
        anti_ref = hs.extra_reference(
            anti_lat, 1.0,
            anti_sp[0][0].to("cpu") if anti_sp else None,
            anti_sp[0][1].get("minimax_token_tags") if anti_sp else None,
        )

    patched = model.clone()
    hs.register(
        patched, cfg, latent, ref_context, ref_tags, weight=style_weight_1, extra=extra, ref_mask=ref_mask,
        stream_head_weights=stream_head_weights, pic_head_keep=pic_head_keep,
        style_token_span=style_token_span, style_cond_len=style_cond_len,
        is_image_model=is_image_model, target_mask=target_mask, anti_ref=anti_ref,
    )
    return patched


def _size_inputs():
    return [
        io.Int.Input("width", default=0, min=0, max=8192, step=32),
        io.Int.Input("height", default=0, min=0, max=8192, step=32),
        io.Combo.Input("fit", options=["crop", "stretch", "keep aspect"], default="keep aspect"),
    ]


# ---------------------------------------------------------------------------
# Core: AshMoTV H3 Auto Style Director (3-Control All-in-One Planner)
# ---------------------------------------------------------------------------

class AshMoTVH3AutoStyleDirector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3AutoStyleDirector",
            display_name="AshMoTV H3 Auto Style Director",
            description=("All-in-one smart planner that collapses ~40 manual knobs into 3 controls "
                         "(task, style_strength, source_lock). Analyzes style_image & source_video in pure PyTorch "
                         "to auto-select PDR/ACR, noise scale, luma preservation, structural block lock, aspect ratio, "
                         "H3 length, optional zoom-crop for fine typography, and automatic cluttered-BG exclusion."),
            search_aliases=["ashmotv", "stylesuite", "h3 auto director", "auto style", "easy style", "simple v2v", "one click"],
            category=CAT,
            inputs=[
                io.Image.Input("style_image"),
                io.Combo.Input("task", options=list(ad.DIRECTOR_TASKS), default=ad.DIRECTOR_TASKS[0]),
                io.Float.Input("style_strength", default=0.65, min=0.0, max=1.0, step=0.05),
                io.Float.Input("source_lock", default=0.60, min=0.0, max=1.0, step=0.05),
                io.Combo.Input("attention_mode", options=list(ad.ATTENTION_MODES), default=ad.ATTENTION_MODES[0]),
                io.Image.Input("source_video", optional=True),
                io.String.Input("scene_or_subject", multiline=True, default=""),
                io.Clip.Input("vlm_clip", optional=True),
                io.Mask.Input("target_mask", optional=True),
                io.Mask.Input("style_mask", optional=True),
                io.Int.Input("max_side", default=832, min=256, max=1536, step=32, advanced=True),
                io.Combo.Input("style_mask_mode", options=list(ad.STYLE_MASK_MODES),
                               default=ad.STYLE_MASK_MODES[0], advanced=True),
                io.Boolean.Input("auto_prep_style", default=True, advanced=True),
                io.Boolean.Input("auto_bg_mask", default=True, advanced=True),
                io.Combo.Input("style_type", options=list(ad.STYLE_TYPES), default=ad.STYLE_TYPES[0]),
            ],
            outputs=[
                SA_ADDONS.Output(display_name="sa_addons"),
                ST_ADDONS.Output(display_name="st_addons"),
                io.Image.Output(display_name="style_image"),
                io.String.Output(display_name="prompt"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="length"),
                io.String.Output(display_name="plan_report"),
            ],
        )

    @classmethod
    def execute(cls, style_image, task, style_strength, source_lock, style_type, attention_mode, scene_or_subject,
                max_side, style_mask_mode, auto_prep_style, auto_bg_mask, source_video=None, vlm_clip=None,
                target_mask=None, style_mask=None) -> io.NodeOutput:
        plan = ad.build_director_plan(
            style_image=style_image,
            task=task,
            style_strength=style_strength,
            source_lock=source_lock,
            style_type=style_type,
            attention_mode=attention_mode,
            source_video=source_video,
            scene_or_subject=scene_or_subject,
            style_mask=style_mask,
            style_mask_mode=style_mask_mode,
            target_mask=target_mask,
            vlm_clip=vlm_clip,
            max_side=max_side,
            auto_prep_style=auto_prep_style,
            auto_bg_mask=auto_bg_mask,
        )
        return io.NodeOutput(
            plan["sa_addons"],
            plan["st_addons"],
            plan["style_image"],
            plan["prompt"],
            plan["width"],
            plan["height"],
            plan["length"],
            plan["report"],
        )


# ---------------------------------------------------------------------------
# Core: AshMoTV H3 Shared Attention (Simple & Advanced)
# ---------------------------------------------------------------------------

class AshMoTVH3SharedAttentionSimple(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3SharedAttentionSimple",
            display_name="AshMoTV H3 Shared Attention (Simple)",
            description=("Two-stream style transfer for MiniMax H3 Video & H3 Image with base controls only (r157 defaults). "
                         "Uses frame 0 of style_image unless the Animated Reference add-on is connected. Chain add-ons into `addons`."),
            search_aliases=["ashmotv", "stylesuite", "h3 shared attention", "style stream", "untwisting rope"],
            category=CAT,
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Image.Input("style_image"),
                io.Conditioning.Input("style_prompt", optional=True),
                *_size_inputs(),
                io.Float.Input("ref_share_start", default=0.20, min=0.0, max=1.0, step=0.01),
                io.Float.Input("ref_share_end", default=0.25, min=0.0, max=1.0, step=0.01),
                io.Float.Input("high_scale_start", default=0.0, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("high_scale_end", default=0.1, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("low_scale_start", default=1.4, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("low_scale_end", default=1.6, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("ref_sigma_scale", default=0.75, min=0.0, max=1.0, step=0.01),
                io.String.Input("blocks", default="0-999"),
                io.Float.Input("start_percent", default=0.05, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True),
                addons_input(),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, vae, style_image, width, height, fit, ref_share_start, ref_share_end, high_scale_start,
                high_scale_end, low_scale_start, low_scale_end, ref_sigma_scale, blocks, start_percent,
                end_percent=1.0, style_prompt=None, addons=None) -> io.NodeOutput:
        core = dict(ref_share_start=ref_share_start, ref_share_end=ref_share_end, high_scale_start=high_scale_start,
                    high_scale_end=high_scale_end, low_scale_start=low_scale_start, low_scale_end=low_scale_end,
                    ref_sigma_scale=ref_sigma_scale, blocks=blocks, start_percent=start_percent,
                    end_percent=end_percent)
        return io.NodeOutput(build_shared(model, vae, style_image, style_prompt, width, height, fit, core, addons))


class AshMoTVH3SharedAttentionAdvanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3SharedAttentionAdvanced",
            display_name="AshMoTV H3 Shared Attention (Advanced)",
            description=("Full core controls for MiniMax H3 Video & H3 Image Shared Attention (share mode, RoPE bands, "
                         "reference noise, blocks, and step window). For V2V/I2I restyling controls, chain AshMoTV H3 SA Add-on: V2V / I2I Restyle."),
            search_aliases=["ashmotv", "stylesuite", "h3 shared attention advanced", "style stream", "untwisting rope"],
            category=CAT,
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Image.Input("style_image"),
                io.Conditioning.Input("style_prompt", optional=True),
                *_size_inputs(),
                io.Combo.Input("share_mode", options=list(hs.SHARE_MODES), default="fixed"),
                io.Float.Input("ref_share_start", default=0.20, min=0.0, max=1.0, step=0.01),
                io.Float.Input("ref_share_end", default=0.25, min=0.0, max=1.0, step=0.01),
                io.Float.Input("ref_bias", default=0.0, min=-10.0, max=10.0, step=0.05),
                io.Float.Input("guidance", default=1.0, min=0.0, max=10.0, step=0.05),
                io.Float.Input("high_scale_start", default=0.0, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("high_scale_end", default=0.1, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("low_scale_start", default=1.4, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("low_scale_end", default=1.6, min=-4.0, max=8.0, step=0.01),
                io.Float.Input("beta", default=2.5, min=0.01, max=100.0, step=0.01),
                io.Float.Input("time_scale", default=1.0, min=-4.0, max=8.0, step=0.01, advanced=True),
                io.Float.Input("nope_scale", default=1.0, min=-4.0, max=8.0, step=0.01, advanced=True),
                io.Combo.Input("time_mode", options=list(hs.TIME_MODES), default="every_frame", advanced=True),
                io.Float.Input("ref_sigma_scale", default=0.75, min=0.0, max=1.0, step=0.01),
                io.Int.Input("ref_seed", default=0, min=0, max=2**31 - 1, advanced=True),
                io.String.Input("blocks", default="0-999"),
                io.Float.Input("start_percent", default=0.05, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("apply_to", options=list(hs.APPLY_TO), default="cond_and_uncond", advanced=True),
                io.Boolean.Input("debug", default=False),
                addons_input(),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, vae, style_image, width, height, fit, share_mode, ref_share_start, ref_share_end,
                ref_bias, guidance, high_scale_start, high_scale_end, low_scale_start, low_scale_end, beta,
                time_scale, nope_scale, time_mode, ref_sigma_scale, ref_seed, blocks, start_percent, end_percent,
                apply_to, debug, style_prompt=None, addons=None) -> io.NodeOutput:
        core = dict(share_mode=share_mode, ref_share_start=ref_share_start, ref_share_end=ref_share_end,
                    ref_bias=ref_bias, guidance=guidance, high_scale_start=high_scale_start,
                    high_scale_end=high_scale_end, low_scale_start=low_scale_start, low_scale_end=low_scale_end,
                    beta=beta, time_scale=time_scale, nope_scale=nope_scale, time_mode=time_mode,
                    ref_sigma_scale=ref_sigma_scale, ref_seed=ref_seed, blocks=blocks, start_percent=start_percent,
                    end_percent=end_percent, apply_to=apply_to, debug=debug)
        return io.NodeOutput(build_shared(model, vae, style_image, style_prompt, width, height, fit, core, addons))


# ---------------------------------------------------------------------------
# Main SA Add-ons (`AshMoTV-H3-StyleSuite/add-ons`)
# ---------------------------------------------------------------------------

def _addon_schema(node_id, title, description, inputs, category=CAT_ADD, aliases=None):
    return io.Schema(
        node_id=node_id,
        display_name=f"AshMoTV H3 SA Add-on: {title}",
        description=description,
        search_aliases=list(aliases or ["ashmotv", "stylesuite", "h3 add-on", "h3 addon", title.lower()]),
        category=category,
        inputs=[*inputs, addons_input()],
        outputs=[SA_ADDONS.Output(display_name="addons")],
    )


class AshMoTVH3SAStyleIDPlusPlus(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAStyleIDPlusPlus", "StyleID++ (PDR + ACR)",
            "Position-Decoupled Retrieval (PDR: removes RoPE only on cross-image Q/K matching to eliminate "
            "layout/coordinate leakage at zero extra cost) + head-chunked Affinity-Coherent Refinement (ACR: "
            "uses content self-attention and optional adjacent-frame peaks to keep brushstrokes coherent; arXiv:2611.33323).",
            [
                io.Boolean.Input("pdr_no_rope", default=True),
                io.Boolean.Input("acr_enabled", default=True),
                io.Int.Input("acr_kappa_q", default=16, min=1, max=512, step=4),
                io.Int.Input("acr_kappa_s", default=32, min=1, max=512, step=4),
                io.Float.Input("acr_lambda_self", default=0.20, min=0.0, max=2.0, step=0.05),
                io.Float.Input("acr_lambda_aff", default=0.20, min=0.0, max=2.0, step=0.05),
                io.String.Input("acr_blocks", default="18-45"),
                io.Float.Input("acr_end_percent", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Boolean.Input("acr_temporal_neighbors", default=True),
                io.Int.Input("acr_head_chunk", default=8, min=1, max=56, step=1, advanced=True),
            ],
            aliases=["ashmotv", "stylesuite", "h3 styleid++", "pdr", "acr", "position decoupled", "affinity coherent"],
        )

    @classmethod
    def execute(cls, pdr_no_rope, acr_enabled, acr_kappa_q, acr_kappa_s, acr_lambda_self, acr_lambda_aff,
                acr_blocks, acr_end_percent, acr_temporal_neighbors, acr_head_chunk, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "StyleID++ (PDR + ACR)", {
            "pdr_no_rope": pdr_no_rope,
            "acr_enabled": acr_enabled,
            "acr_kappa_q": acr_kappa_q,
            "acr_kappa_s": acr_kappa_s,
            "acr_lambda_self": acr_lambda_self,
            "acr_lambda_aff": acr_lambda_aff,
            "acr_blocks": acr_blocks,
            "acr_end_percent": acr_end_percent,
            "acr_temporal_neighbors": acr_temporal_neighbors,
            "acr_head_chunk": acr_head_chunk,
        }))


class AshMoTVH3SAV2VRestyle(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAV2VRestyle", "V2V / I2I Restyle",
            "Video-to-Video and H3-Image Image-to-Image restyling controls: locks motion and layout to "
            "<Video 1> / <Picture 1> early, then releases it so H3 re-renders cleanly in the target style. "
            "Every slider is always live. Suggested starting values: V2V Balanced (end 0.40, pm 0.60->0.20), "
            "Heavy Craft/2D (end 0.30, pm 0.45->0.10), Relight (end 0.65, blocks 20-49, vision False), "
            "H3-Image I2I (end 0.40, cut_ref_images True, pm 0).",
            [
                io.Float.Input("ref_video_end_percent", default=0.40, min=0.0, max=1.0, step=0.01),
                io.Float.Input("ref_video_fade", default=0.10, min=0.0, max=1.0, step=0.01),
                io.String.Input("ref_video_blocks", default="0-999"),
                io.Float.Input("preserve_motion", default=0.60, min=0.0, max=1.0, step=0.05),
                io.Float.Input("preserve_motion_end", default=0.20, min=-1.0, max=1.0, step=0.05),
                io.Boolean.Input("cut_ref_images", default=False),
                io.Boolean.Input("cut_ref_video_vision", default=True),
            ],
            aliases=["ashmotv", "stylesuite", "h3 v2v", "h3 i2i", "restyle", "ref video cut"],
            category=CAT_OVR,
        )

    @classmethod
    def execute(cls, ref_video_end_percent, ref_video_fade, ref_video_blocks,
                preserve_motion, preserve_motion_end, cut_ref_images, cut_ref_video_vision=True, addons=None) -> io.NodeOutput:
        cfg = dict(
            ref_video_end_percent=ref_video_end_percent,
            ref_video_fade=ref_video_fade,
            ref_video_blocks=ref_video_blocks,
            preserve_motion=preserve_motion,
            preserve_motion_end=preserve_motion_end,
            cut_ref_images=cut_ref_images,
            cut_ref_video_vision=cut_ref_video_vision,
        )
        return io.NodeOutput(chain(addons, "V2V / I2I Restyle", cfg))


class AshMoTVH3SATargetMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SATargetMask", "Target Mask (VFX)",
            "Restrict Shared Attention, Output AdaIN, Colour Calibration, and <Video 1> release to a per-frame or "
            "single-frame mask (1 = apply style/reskin, 0 = skip style and keep conditioning on <Video 1>). Note: "
            "H3 still denoises the full frame; composite over the source video in post for pixel-identical background.",
            [
                io.Mask.Input("target_mask"),
                io.Boolean.Input("invert", default=False),
                io.Float.Input("feather", default=0.08, min=0.0, max=1.0, step=0.02),
                io.Float.Input("outside_scale", default=0.0, min=0.0, max=1.0, step=0.02),
                io.Boolean.Input("lock_bg", default=True),
            ],
            aliases=["ashmotv", "stylesuite", "h3 target mask", "vfx mask", "material replacement", "masked style"],
        )

    @classmethod
    def execute(cls, target_mask, invert, feather, outside_scale, lock_bg, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Target Mask (VFX)", {
            "target_mask_invert": invert,
            "target_mask_feather": feather,
            "target_mask_outside_scale": outside_scale,
            "target_mask_lock_bg": lock_bg,
        }, target_mask=target_mask))


class AshMoTVH3SAAnimatedRef(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAAnimatedRef", "Animated Reference",
            "Control how a multi-frame style clip (wire a video batch into Shared Attention's style_image) maps across "
            "target video frames for stop-motion texture shimmer, boiling ink, or animated lighting.",
            [
                io.Combo.Input("animated_ref_mode", options=list(hs.ANIMATED_REF_MODES), default="cycle"),
                io.Float.Input("animated_ref_speed", default=1.0, min=0.1, max=4.0, step=0.05),
                io.Int.Input("animated_ref_offset", default=0, min=0, max=512, step=1),
                io.Int.Input("max_ref_frames", default=16, min=2, max=64, step=1),
            ],
            aliases=["ashmotv", "stylesuite", "h3 animated ref", "video style reference", "stop motion", "boiling ink"],
        )

    @classmethod
    def execute(cls, animated_ref_mode, animated_ref_speed, animated_ref_offset, max_ref_frames,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Animated Reference", {
            "animated_ref_mode": animated_ref_mode,
            "animated_ref_speed": animated_ref_speed,
            "animated_ref_offset": animated_ref_offset,
            "max_ref_frames": max_ref_frames,
        }))


class AshMoTVH3SAAntiReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAAntiReference", "Anti-Reference",
            "Push the generation AWAY from an unwanted look (e.g. live-action photo, plastic CGI, or flat lighting). "
            "single_pass_fast runs inside Shared Attention with ~2% overhead; two_pass_cfg runs a full repulsive pass.",
            [
                io.Image.Input("anti_style_image"),
                io.Float.Input("anti_ref_strength", default=0.60, min=0.0, max=3.0, step=0.05),
                io.Combo.Input("anti_ref_mode", options=list(hs.ANTI_REF_MODES), default="single_pass_fast"),
                io.Float.Input("anti_ref_end_percent", default=0.70, min=0.0, max=1.0, step=0.05),
                io.Conditioning.Input("anti_style_prompt", optional=True),
            ],
            aliases=["ashmotv", "stylesuite", "h3 anti reference", "negative style", "repulsion"],
        )

    @classmethod
    def execute(cls, anti_style_image, anti_ref_strength, anti_ref_mode, anti_ref_end_percent,
                anti_style_prompt=None, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Anti-Reference", {
            "anti_ref_strength": anti_ref_strength,
            "anti_ref_mode": anti_ref_mode,
            "anti_ref_end_percent": anti_ref_end_percent,
        }, anti_style_image=anti_style_image, anti_style_prompt=anti_style_prompt))


class AshMoTVH3SAHeadProfile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAHeadProfile", "Head Profile",
            "Per-head routing from a Head Probe profile. Polarity 'style' keeps style heads and drops subject leak "
            "(default); polarity 'content' flips to subject/prop heads for zero-training Identity / Prop Lock.",
            [
                io.Combo.Input("polarity", options=list(hp.HEAD_POLARITIES), default=hp.HEAD_POLARITIES[0]),
                io.Combo.Input("head_profile", options=hp.list_profiles(), default="h3_probe_avg.json"),
                io.String.Input("head_profile_path", default="", optional=True, force_input=True),
                io.Combo.Input("head_pic_gate_mode", options=list(hp.HEAD_PIC_GATE_MODES), default="content_heads"),
                io.Float.Input("head_pic_keep_frac", default=0.60, min=0.05, max=1.0, step=0.05),
                io.Boolean.Input("head_pic_gate_text", default=True),
                io.Combo.Input("head_stream_mode", options=list(hp.HEAD_STREAM_MODES), default="off"),
                io.Float.Input("head_stream_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("head_stream_keep_frac", default=0.65, min=0.05, max=1.0, step=0.05),
                io.Boolean.Input("head_stream_preserve_share", default=False),
                io.Float.Input("head_stream_max_mult", default=1.5, min=1.0, max=3.0, step=0.05, advanced=True),
                io.Float.Input("head_max_share", default=0.45, min=0.0, max=1.0, step=0.01, advanced=True),
            ],
            aliases=["ashmotv", "stylesuite", "h3 head profile", "content heads", "identity lock", "style purity"],
        )

    @classmethod
    def execute(cls, polarity, head_profile, head_pic_gate_mode, head_pic_keep_frac, head_pic_gate_text,
                head_stream_mode, head_stream_strength, head_stream_keep_frac, head_stream_preserve_share,
                head_stream_max_mult, head_max_share, head_profile_path="", addons=None) -> io.NodeOutput:
        head = dict(
            polarity=polarity, profile=head_profile, path=head_profile_path or "",
            pic_mode=head_pic_gate_mode, pic_keep_frac=head_pic_keep_frac,
            stream_mode=head_stream_mode, stream_strength=head_stream_strength,
            stream_keep_frac=head_stream_keep_frac, preserve_share=head_stream_preserve_share,
            max_mult=head_stream_max_mult,
        )
        return io.NodeOutput(chain(addons, "Head Profile", {
            "head_pic_gate_text": head_pic_gate_text,
            "head_max_share": head_max_share,
        }, head=head))


class AshMoTVH3SAOutputAdaIN(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAOutputAdaIN", "Output AdaIN & Colour",
            "Match attention-output statistics to the style stream (output AdaIN) and/or latent colour statistics to "
            "the style image. Use `preserve_luma` (0.5-0.8) so dark prints don't crush faces or darken daylight.",
            [
                io.Float.Input("output_adain", default=0.30, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("output_adain_schedule", options=list(hs.OUTPUT_ADAIN_SCHEDULES), default="late"),
                io.Combo.Input("output_adain_scope", options=list(hs.OUTPUT_ADAIN_SCOPES), default="spatial_only"),
                io.String.Input("output_adain_blocks", default="40-49"),
                io.Combo.Input("output_adain_mode", options=list(hs.OUTPUT_ADAIN_MODES), default="full"),
                io.Float.Input("color_calibration", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("color_calibration_schedule", options=list(hs.OUTPUT_ADAIN_SCHEDULES), default="late"),
                io.Float.Input("preserve_luma", default=0.0, min=0.0, max=1.0, step=0.05),
            ],
            category=CAT_OVR,
        )

    @classmethod
    def execute(cls, output_adain, output_adain_schedule, output_adain_scope, output_adain_blocks, output_adain_mode,
                color_calibration, color_calibration_schedule, preserve_luma=0.0, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Output AdaIN & Colour", {
            "output_adain": output_adain, "output_adain_schedule": output_adain_schedule,
            "output_adain_scope": output_adain_scope, "output_adain_blocks": output_adain_blocks,
            "output_adain_mode": output_adain_mode, "color_calibration": color_calibration,
            "color_calibration_schedule": color_calibration_schedule, "preserve_luma": preserve_luma,
        }))


class AshMoTVH3SAExtraStyles(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAExtraStyles", "Extra Styles",
            "Blend up to two additional style images or clips into the stream (fixed share mode).",
            [
                io.Float.Input("style_weight_1", default=1.0, min=0.0, max=10.0, step=0.05),
                io.Image.Input("style_image_2", optional=True),
                io.Float.Input("style_weight_2", default=1.0, min=0.0, max=10.0, step=0.05),
                io.Image.Input("style_image_3", optional=True),
                io.Float.Input("style_weight_3", default=1.0, min=0.0, max=10.0, step=0.05),
            ],
            category=CAT_OVR,
        )

    @classmethod
    def execute(cls, style_weight_1, style_weight_2, style_weight_3, style_image_2=None, style_image_3=None,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Extra Styles", {"style_weight_1": style_weight_1},
                                   extra_styles=[(style_image_2, style_weight_2), (style_image_3, style_weight_3)]))


class AshMoTVH3SAAntiLeak(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAAntiLeak", "Anti-Leak",
            "Stream-side anti-leak controls: SuRe V-shuffle, reference attention temperature, and subject_mask "
            "(supports both hide_masked background masks and keep_masked_only RMBG/BiRefNet foreground masks).",
            [
                io.Float.Input("v_shuffle", default=0.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("v_shuffle_end", default=0.6, min=0.0, max=1.0, step=0.05),
                io.Float.Input("ref_temp_start", default=1.0, min=0.1, max=10.0, step=0.05),
                io.Float.Input("ref_temp_end", default=1.0, min=0.1, max=10.0, step=0.05),
                io.Mask.Input("subject_mask", optional=True),
                io.Combo.Input("mask_mode", options=["hide_masked", "keep_masked_only"], default="hide_masked"),
                io.Float.Input("subject_mask_bias", default=-10000.0, min=-10000.0, max=0.0, step=0.5, advanced=True),
            ],
            category=CAT_OVR,
        )

    @classmethod
    def execute(cls, v_shuffle, v_shuffle_end, ref_temp_start, ref_temp_end, mask_mode, subject_mask_bias,
                subject_mask=None, addons=None) -> io.NodeOutput:
        eff_mask = ad.normalize_style_mask(subject_mask, mask_mode) if subject_mask is not None else None
        return io.NodeOutput(chain(addons, "Anti-Leak", {
            "v_shuffle": v_shuffle, "v_shuffle_end": v_shuffle_end, "ref_temp_start": ref_temp_start,
            "ref_temp_end": ref_temp_end, "subject_mask_bias": subject_mask_bias,
        }, subject_mask=eff_mask))


class AshMoTVH3SASchedules(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SASchedules", "Schedules",
            "Per-step curves for reference share and time/NoPE key scales ('progress:value, ...').",
            [
                io.Float.Input("ref_share_curve", optional=True, force_input=True),
                io.String.Input("ref_share_points", default=""),
                io.String.Input("nope_scale_points", default=""),
                io.String.Input("time_scale_points", default=""),
            ],
            category=CAT_OVR,
        )

    @classmethod
    def execute(cls, ref_share_points, nope_scale_points, time_scale_points, ref_share_curve=None,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Schedules", {
            "ref_share_curve": ref_share_curve, "ref_share_points": ref_share_points,
            "nope_scale_points": nope_scale_points, "time_scale_points": time_scale_points,
        }))


# ---------------------------------------------------------------------------
# Experimental SA Add-ons (`AshMoTV-H3-StyleSuite/experimental`)
# ---------------------------------------------------------------------------

class AshMoTVH3SANVQG(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SANVQG", "NVQG (Experimental)",
            "StyleKeeper negative guidance: extra leak pass until nvqg_end_percent, then repels from it.",
            [
                io.Float.Input("nvqg", default=0.5, min=0.0, max=10.0, step=0.05),
                io.Combo.Input("nvqg_leak", options=list(hs.NVQG_LEAKS), default="freq_contrast"),
                io.Float.Input("nvqg_share", default=0.7, min=0.0, max=1.0, step=0.01),
                io.Float.Input("nvqg_end_percent", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Float.Input("nvqg_high_scale", default=1.2, min=-4.0, max=8.0, step=0.05),
                io.Float.Input("nvqg_nope_scale", default=1.5, min=-4.0, max=8.0, step=0.05),
            ],
            category=CAT_EXP,
        )

    @classmethod
    def execute(cls, nvqg, nvqg_leak, nvqg_share, nvqg_end_percent, nvqg_high_scale, nvqg_nope_scale,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "NVQG", {
            "nvqg": nvqg, "nvqg_leak": nvqg_leak, "nvqg_share": nvqg_share, "nvqg_end_percent": nvqg_end_percent,
            "nvqg_high_scale": nvqg_high_scale, "nvqg_nope_scale": nvqg_nope_scale,
        }))


class AshMoTVH3SAStyleComposer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAStyleComposer", "StyleComposer Texture (Experimental)",
            "StyleComposer texture route (arXiv 2608.05213): K-only AdaIN + capped joint-softmax share.",
            [
                io.Float.Input("key_adain", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("cap_early", default=0.25, min=0.0, max=1.0, step=0.01),
                io.Float.Input("cap_mid", default=0.50, min=0.0, max=1.0, step=0.01),
                io.Float.Input("cap_late", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("mid_from", default=0.43, min=0.0, max=1.0, step=0.01),
                io.Float.Input("late_from", default=0.71, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("share_source", options=["joint (paper)", "fixed, cut hot-spots"], default="joint (paper)"),
                io.Float.Input("hot_ratio", default=2.0, min=1.0, max=20.0, step=0.1),
                io.Float.Input("hot_floor", default=0.0, min=0.0, max=1.0, step=0.05),
            ],
            category=CAT_EXP,
        )

    @classmethod
    def execute(cls, key_adain, cap_early, cap_mid, cap_late, mid_from, late_from, share_source="joint (paper)",
                hot_ratio=2.0, hot_floor=0.0, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "StyleComposer Texture", {
            "composer": True, "composer_key_adain": key_adain, "composer_cap_early": cap_early,
            "composer_cap_mid": cap_mid, "composer_cap_late": cap_late, "composer_mid_at": mid_from,
            "composer_late_at": late_from,
            "composer_share": "fixed_hotspot" if share_source.startswith("fixed") else "joint",
            "composer_hot_ratio": hot_ratio, "composer_hot_floor": hot_floor,
        }))


class AshMoTVH3SARefInversion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SARefInversion", "Ref Inversion (Experimental)",
            "RF-invert the style image instead of adding plain Gaussian noise (needs ref_sigma_scale > 0).",
            [
                io.Combo.Input("ref_inversion", options=list(hs.INVERSION_MODES), default="fireflow"),
                io.Float.Input("inversion_gamma", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Int.Input("inversion_steps", default=0, min=0, max=100, step=1),
            ],
            category=CAT_EXP,
        )

    @classmethod
    def execute(cls, ref_inversion, inversion_gamma, inversion_steps, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Ref Inversion", {
            "ref_inversion": ref_inversion, "inversion_gamma": inversion_gamma, "inversion_steps": inversion_steps,
        }))


class AshMoTVH3SAPictureGate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAPictureGate", "Picture Token Gate (Experimental)",
            "Block-level gate hiding style <Picture> tokens outside listed blocks.",
            [
                io.String.Input("picture_token_blocks", default="0-999"),
                io.String.Input("picture_token_text_blocks", default="0-999"),
                io.Float.Input("picture_gate_end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("picture_gate_bias", default=-10000.0, min=-10000.0, max=0.0, step=0.5, advanced=True),
            ],
            category=CAT_EXP,
        )

    @classmethod
    def execute(cls, picture_token_blocks, picture_token_text_blocks, picture_gate_end_percent, picture_gate_bias,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Picture Token Gate", {
            "picture_token_blocks": picture_token_blocks, "picture_token_text_blocks": picture_token_text_blocks,
            "picture_gate_end_percent": picture_gate_end_percent, "picture_gate_bias": picture_gate_bias,
        }))


class AshMoTVH3SAVelocityGuidance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _addon_schema(
            "AshMoTVH3SAVelocityGuidance", "Velocity Guidance (Experimental)",
            "Score-orthogonal projection + 2D spatial FFT band-pass filtering on (styled - plain) velocity.",
            [
                io.Float.Input("ortho_strength", default=0.75, min=0.0, max=1.0, step=0.05),
                io.Combo.Input("ortho_mode", options=list(hs.ORTHO_MODES), default="anti_only"),
                io.Float.Input("ortho_end_percent", default=0.45, min=0.0, max=1.0, step=0.05),
                io.Float.Input("band_mid_start", default=0.20, min=0.0, max=1.0, step=0.05),
                io.Float.Input("band_low_gain", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("band_high_gain", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("band_end_percent", default=0.5, min=0.0, max=1.0, step=0.05),
                io.Float.Input("band_low_cut", default=0.08, min=0.02, max=0.5, step=0.01, advanced=True),
                io.Float.Input("band_high_cut", default=0.40, min=0.10, max=0.9, step=0.02, advanced=True),
                io.Boolean.Input("vel_guidance_strip_picture", default=True),
            ],
            category=CAT_EXP,
        )

    @classmethod
    def execute(cls, ortho_strength, ortho_mode, ortho_end_percent, band_mid_start, band_low_gain, band_high_gain,
                band_end_percent, band_low_cut, band_high_cut, vel_guidance_strip_picture, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Velocity Guidance", {
            "ortho_strength": ortho_strength, "ortho_mode": ortho_mode, "ortho_end_percent": ortho_end_percent,
            "band_mid_start": band_mid_start, "band_low_gain": band_low_gain, "band_high_gain": band_high_gain,
            "band_end_percent": band_end_percent, "band_low_cut": band_low_cut, "band_high_cut": band_high_cut,
            "vel_guidance_strip_picture": vel_guidance_strip_picture,
        }))


# ---------------------------------------------------------------------------
# Style Tokens (Simple & Advanced), ST Add-ons, Prompt Builder, Inspector
# ---------------------------------------------------------------------------

def run_style_tokens(clip, style_image, merge, placement, token_side, positive=None, probe_text=PROBE_TEXT,
                     style_start=0.0, scramble=0, drop_sink=True, debug=False, style_image_2=None,
                     style_image_3=None, addons=None):
    a = dict(addons.get("cfg", {})) if addons else {}
    obj = addons.get("obj", {}) if addons else {}
    svd_keep_rank, svd_tail_decay = int(a.get("svd_keep_rank", 0)), float(a.get("svd_tail_decay", 0.0))
    vision_mean_mix = float(a.get("vision_mean_mix", 0.0))
    drop_subject_text, drop_subject_strength = a.get("drop_subject_text", ""), float(a.get("drop_subject_strength", 1.0))
    style_delta_boost = float(a.get("style_delta_boost", 1.0))
    subject_mask, subject_mask_strength = obj.get("subject_mask"), float(a.get("subject_mask_strength", 1.0))

    if a.get("auto_token_side"):
        token_side = int(a["auto_token_side"])
    if a.get("auto_placement") in ("before prompt", "after prompt"):
        placement = a["auto_placement"]

    images = [st.fit_image(i, token_side) for i in (style_image, style_image_2, style_image_3) if i is not None]
    image = images[0]
    grid_hw = (image.shape[1] // st.CANVAS_MULTIPLE, image.shape[2] // st.CANVAS_MULTIPLE)
    prompt_images = [st.scramble_tiles(i, scramble) for i in images] if scramble > 0 else images

    auto_kind = a.get("auto_style_kind")
    effective_merge = a.get("auto_merge") or merge
    active_probe_text = a.get("auto_probe_text") or probe_text
    auto_report_lines = []

    if auto_kind == "vlm_caption":
        active_probe_text = a.get("auto_caption") or probe_text
        effective_merge = auto_st.resolve_merge_mode(effective_merge, a.get("auto_merge_mode", "keep node merge"))
        auto_report_lines = [
            f"auto caption (VLM [{a.get('auto_focus', 'art style & medium')}]): "
            f"merge_mode={a.get('auto_merge_mode', 'keep node merge')} -> {effective_merge}",
            f"  caption: {active_probe_text}",
        ]

    if auto_kind and effective_merge not in ("probe text", "image tokens + probe text", "pure text"):
        warn = (f"auto caption is NOT used: merge_mode 'keep node merge' with Style Tokens merge '{effective_merge}'. "
                "Set merge to 'probe text' or 'image tokens + probe text', or choose another merge_mode.")
        logging.warning(f"{st.LOG_PREFIX} {warn}")
        auto_report_lines.append(f"  WARNING: {warn}")

    if effective_merge == "pure text":
        text = active_probe_text
    else:
        text = active_probe_text if "probe text" in effective_merge else ""

    if effective_merge == "pure text":
        if not (text or "").strip():
            raise ValueError(f"{st.LOG_PREFIX} probe_text is empty")
        style_prompt = []
        for one in images:
            clean = clip.encode_from_tokens_scheduled(clip.tokenize("", images=[one]))
            clean_tags = st.flat_tags(clean[0][1].get("minimax_token_tags"), clean[0][0].shape[1])
            clean_cut = st.split_presentation(clean[0][0], clean_tags)
            if clean_cut == 0:
                raise ValueError(f"{st.LOG_PREFIX} the encoder returned no vision tokens; connect the MiniMax H3 text encoder")
            c_extra = {k: v for k, v in clean[0][1].items() if k != "minimax_token_tags"}
            style_prompt.append([clean[0][0][:, :clean_cut], dict(c_extra, minimax_token_tags=clean_tags[:clean_cut])])
        pure_cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        states, extra = pure_cond[0][0], pure_cond[0][1]
        tags = st.flat_tags(extra.get("minimax_token_tags"), states.shape[1])
        cut = 0
        picture, picture_tags = style_prompt[0][0], style_prompt[0][1]["minimax_token_tags"]
        style_extra = {k: v for k, v in extra.items() if k != "minimax_token_tags"}
        if debug:
            print(f"{st.LOG_PREFIX} pure text (Route A): {st.describe(states, tags)}", flush=True)
    else:
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text, images=prompt_images))
        states, extra = cond[0][0], cond[0][1]
        tags = st.flat_tags(extra.get("minimax_token_tags"), states.shape[1])
        cut = st.split_presentation(states, tags)
        if cut == 0:
            raise ValueError(f"{st.LOG_PREFIX} the encoder returned no vision tokens; connect the MiniMax H3 text encoder")
        picture, picture_tags = states[:, :cut], tags[:cut]
        style_extra = {k: v for k, v in extra.items() if k != "minimax_token_tags"}
        if scramble > 0 or len(images) > 1:
            style_prompt = []
            for one in images:
                clean = clip.encode_from_tokens_scheduled(clip.tokenize("", images=[one]))
                clean_tags = st.flat_tags(clean[0][1].get("minimax_token_tags"), clean[0][0].shape[1])
                clean_cut = st.split_presentation(clean[0][0], clean_tags)
                style_prompt.append([clean[0][0][:, :clean_cut], dict(style_extra, minimax_token_tags=clean_tags[:clean_cut])])
        else:
            style_prompt = [[picture, dict(style_extra, minimax_token_tags=picture_tags)]]
        if debug:
            print(f"{st.LOG_PREFIX} {len(images)} picture(s), first {image.shape[2]}x{image.shape[1]}: {st.describe(states, tags)}", flush=True)

        if abs(style_delta_boost - 1.0) > 1e-6 and text and states.shape[1] > cut:
            plain_states = st.encode_plain_text_cached(clip, text)
            states, d_stat = st.boost_style_delta(states, cut, plain_states, boost=style_delta_boost, preserve_norm=True,
                                                  return_stats=True)
            if debug and d_stat is not None:
                print(f"{st.LOG_PREFIX} style_delta_boost {style_delta_boost:g}x on {d_stat['aligned']}/{d_stat['total_text']} "
                      f"text tokens (delta/norm={d_stat['delta_ratio']*100:.1f}%, mean_cos={d_stat['mean_cos']:.3f})", flush=True)

    if positive is None or effective_merge == "none":
        out = positive if positive is not None else style_prompt
    elif effective_merge == "pure text":
        out = st.merge_conditioning(positive, states, tags, placement, drop_sink=drop_sink)
    elif effective_merge == "probe text":
        if states.shape[1] == cut:
            raise ValueError(f"{st.LOG_PREFIX} probe_text is empty")
        out = st.merge_conditioning(positive, states[:, cut:], tags[cut:], placement,
                                    drop_sink=drop_sink and placement == "before prompt")
    elif effective_merge == "image tokens + probe text":
        out = st.merge_conditioning(positive, states, tags, placement, drop_sink)
    else:
        out = st.merge_conditioning(positive, picture, picture_tags, placement, drop_sink)

    if style_prompt and out and out is not style_prompt and out is not positive:
        out_span = out[-1][1].get("h3_style_token_span")
        if out_span is not None:
            style_prompt[0][1]["h3_style_token_span"] = out_span
            style_prompt[0][1]["h3_style_cond_len"] = int(out[-1][0].shape[1])

    inspect_src = out if out else style_prompt
    inspect_span = inspect_src[-1][1].get("h3_style_token_span") if inspect_src else None
    before = (st.vision_tokens(inspect_src[-1][0], inspect_src[-1][1].get("minimax_token_tags"), span=inspect_span)
              if inspect_src else None)
    do_mask = subject_mask is not None and subject_mask_strength > 0.0
    do_svd = (svd_keep_rank > 0 and svd_tail_decay > 0.0) or vision_mean_mix > 0.0
    basis = (st.build_subject_basis(clip, drop_subject_text)
             if (drop_subject_text or "").strip() and drop_subject_strength > 0.0 else None)
    settings = {}
    if (do_mask or do_svd or basis is not None) and out is not style_prompt and out is not positive and out:
        purified = []
        stats = {}
        for c_tensor, c_extra in out:
            c_tags = c_extra.get("minimax_token_tags")
            c_span = c_extra.get("h3_style_token_span")
            t_out = c_tensor
            if c_span is not None:
                if do_mask:
                    t_out, stats["mask"] = st.mask_vision_tokens(t_out, c_tags, subject_mask, grid_hw,
                                                                 strength=subject_mask_strength, return_stats=True, span=c_span)
                if do_svd:
                    t_out, stats["svd"] = st.purify_vision_tokens(t_out, c_tags, keep_rank=svd_keep_rank,
                                                                  tail_decay=svd_tail_decay, mean_mix=vision_mean_mix,
                                                                  return_stats=True, span=c_span)
                if basis is not None:
                    t_out, stats["proj"] = st.project_out_subject(t_out, c_tags, basis, strength=drop_subject_strength,
                                                                  return_stats=True, span=c_span)
            purified.append([t_out, dict(c_extra)])
        out = purified
        if do_mask:
            settings.update(subject_mask="connected", subject_mask_strength=subject_mask_strength)
        if do_svd:
            settings.update(svd_keep_rank=svd_keep_rank, svd_tail_decay=svd_tail_decay, vision_mean_mix=vision_mean_mix)
        if basis is not None:
            settings.update(drop_subject_text=drop_subject_text, drop_subject_strength=drop_subject_strength)
        if debug:
            print(f"{st.LOG_PREFIX} subject removal stats: {stats}", flush=True)

    if style_start > 0.0 and positive is not None and out is not positive:
        out = st.stage(positive, out, style_start, node_helpers.conditioning_set_values)

    after = (st.vision_tokens(out[-1][0], out[-1][1].get("minimax_token_tags"),
                              span=out[-1][1].get("h3_style_token_span")) if out else None)
    if after is None or before is None or after.shape != before.shape:
        after = before
    if debug and out is not style_prompt and out:
        print(f"{st.LOG_PREFIX} positive ({effective_merge}, {placement}, from {style_start:g}): "
              f"{st.describe(out[-1][0], out[-1][1].get('minimax_token_tags'))}", flush=True)
    note = ("Inspecting the style_prompt (no positive connected)." if out is style_prompt else
            "Inspecting the picture tokens inside `positive`.")
    inspect = st.make_inspect(prompt_images[0], grid_hw, before, after, basis=basis, settings=settings, note=note,
                              extra_lines=auto_report_lines)
    inspect["words"] = drop_subject_text if basis is not None else ""
    return out, style_prompt, inspect


def _tokens_outputs():
    return [io.Conditioning.Output(display_name="positive"), io.Conditioning.Output(display_name="style_prompt"),
            ST_INSPECT.Output(display_name="inspect")]


class AshMoTVH3StyleTokensSimple(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3StyleTokensSimple",
            display_name="AshMoTV H3 Style Tokens (Simple)",
            description=("Encodes the style image through MiniMax H3's Qwen3-VL encoder, merges style conditioning "
                         "into positive, and emits style_prompt for Shared Attention. Add-ons: Auto Caption (VLM), "
                         "Subject Removal."),
            search_aliases=["ashmotv", "stylesuite", "h3 style tokens", "style conditioning"],
            category=CAT,
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("style_image"),
                io.Conditioning.Input("positive", optional=True),
                io.Combo.Input("merge", options=["image tokens", "probe text", "image tokens + probe text", "none"],
                               default="image tokens"),
                io.Combo.Input("placement", options=["before prompt", "after prompt"], default="before prompt"),
                io.Int.Input("token_side", default=448, min=64, max=2048, step=32),
                io.Float.Input("style_start", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
                addons_input(ST_ADDONS_IN),
            ],
            outputs=_tokens_outputs(),
        )

    @classmethod
    def execute(cls, clip, style_image, merge, placement, token_side, style_start=0.0, positive=None,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(*run_style_tokens(clip, style_image, merge, placement, token_side, positive=positive,
                                               style_start=style_start, addons=addons))


class AshMoTVH3StyleTokensAdvanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3StyleTokensAdvanced",
            display_name="AshMoTV H3 Style Tokens (Advanced)",
            description=("Full Style Tokens controls: manual probe_text (automatically overridden when Auto Caption "
                         "(VLM) is connected), step staging, extra style images, and tile scramble."),
            search_aliases=["ashmotv", "stylesuite", "h3 style tokens advanced", "style conditioning"],
            category=CAT,
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("style_image"),
                io.Conditioning.Input("positive", optional=True),
                io.Combo.Input("merge", options=["image tokens", "probe text", "image tokens + probe text", "none"],
                               default="image tokens"),
                io.Combo.Input("placement", options=["before prompt", "after prompt"], default="before prompt"),
                io.Int.Input("token_side", default=448, min=64, max=2048, step=32),
                io.String.Input("probe_text", multiline=True, default=PROBE_TEXT),
                io.Float.Input("style_start", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Int.Input("scramble", default=0, min=0, max=512, step=32, advanced=True),
                io.Boolean.Input("drop_sink", default=True, advanced=True),
                io.Image.Input("style_image_2", optional=True),
                io.Image.Input("style_image_3", optional=True),
                io.Boolean.Input("debug", default=False),
                addons_input(ST_ADDONS_IN),
            ],
            outputs=_tokens_outputs(),
        )

    @classmethod
    def execute(cls, clip, style_image, merge, placement, token_side, probe_text, style_start, scramble,
                drop_sink, debug, positive=None, style_image_2=None, style_image_3=None,
                addons=None) -> io.NodeOutput:
        return io.NodeOutput(*run_style_tokens(
            clip, style_image, merge, placement, token_side, positive=positive, probe_text=probe_text,
            style_start=style_start, scramble=scramble, drop_sink=drop_sink, debug=debug,
            style_image_2=style_image_2, style_image_3=style_image_3, addons=addons))


class AshMoTVH3STAutoCaptionVLM(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3STAutoCaptionVLM",
            display_name="AshMoTV H3 ST Add-on: Auto Caption (VLM)",
            description=("Generates a clean style/material/craft description using a native ComfyUI VLM CLIP "
                         "(e.g. Qwen3-VL-4B via CLIPLoader type='krea2'), supports caption_focus presets (including "
                         "character design language & animation physics), tiles multi-frame clips into a 2x2 sheet, "
                         "and unloads VRAM right after captioning."),
            search_aliases=["ashmotv", "stylesuite", "h3 auto caption", "vlm caption", "krea2", "qwen3-vl"],
            category=CAT_ADD,
            inputs=[
                io.Clip.Input("vlm_clip"),
                io.Image.Input("style_image"),
                io.Combo.Input("caption_focus", options=list(auto_st.CAPTION_FOCUS_MODES),
                               default=auto_st.CAPTION_FOCUS_MODES[0]),
                io.Combo.Input("merge_mode", options=list(auto_st.MERGE_MODES), default=auto_st.MERGE_MODES[0]),
                io.Mask.Input("subject_mask", optional=True),
                io.Boolean.Input("apply_mask", default=False),
                io.Combo.Input("mask_mode", options=["hide_masked", "keep_masked_only"], default="hide_masked", advanced=True),
                io.Boolean.Input("multi_frame", default=True),
                io.String.Input("instruction", multiline=True, default=auto_st.DEFAULT_VLM_INSTRUCTION),
                io.Int.Input("max_side", default=512, min=128, max=1024, step=32),
                io.Int.Input("max_length", default=160, min=32, max=512, step=8),
                io.Boolean.Input("do_sample", default=False, advanced=True),
                io.Float.Input("repetition_penalty", default=1.1, min=1.0, max=2.0, step=0.05, advanced=True),
                io.Boolean.Input("thinking", default=False, advanced=True),
                io.Boolean.Input("unload_after", default=True),
                addons_input(ST_ADDONS_IN),
            ],
            outputs=[ST_ADDONS.Output(display_name="addons"), io.String.Output(display_name="caption")],
        )

    @classmethod
    def execute(cls, vlm_clip, style_image, caption_focus, merge_mode, apply_mask, multi_frame, instruction,
                max_side, max_length, do_sample, repetition_penalty, thinking, unload_after,
                mask_mode="hide_masked", subject_mask=None, addons=None) -> io.NodeOutput:
        eff_mask = ad.normalize_style_mask(subject_mask, mask_mode) if subject_mask is not None else None
        caption, _ = auto_st.run_vlm_caption(
            vlm_clip, style_image, caption_focus=caption_focus, instruction=instruction,
            max_side=max_side, max_length=max_length, do_sample=do_sample,
            repetition_penalty=repetition_penalty, thinking=thinking,
            subject_mask=eff_mask, apply_mask=apply_mask, unload_after=unload_after,
            multi_frame=multi_frame,
        )
        out_addons = chain(addons, "Auto Caption (VLM)", {
            "auto_style_kind": "vlm_caption",
            "auto_caption": caption,
            "auto_merge_mode": merge_mode,
            "auto_focus": caption_focus,
        })
        return io.NodeOutput(out_addons, caption)


class AshMoTVH3STSubjectRemoval(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3STSubjectRemoval",
            display_name="AshMoTV H3 ST Add-on: Subject Removal",
            description=("Edit the style picture tokens in `positive`: SVD tail decay, mean mix, contrastive subject "
                         "word projection, and spatial subject_mask. Visualize with AshMoTV H3 Style Tokens Inspector."),
            search_aliases=["ashmotv", "stylesuite", "h3 subject removal", "drop subject", "svd"],
            category=CAT_OVR,
            inputs=[
                io.Int.Input("svd_keep_rank", default=0, min=0, max=256, step=1),
                io.Float.Input("svd_tail_decay", default=0.0, min=0.0, max=5.0, step=0.05),
                io.Float.Input("vision_mean_mix", default=0.0, min=0.0, max=1.0, step=0.02),
                io.String.Input("drop_subject_text", default=""),
                io.Float.Input("drop_subject_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Mask.Input("subject_mask", optional=True),
                io.Float.Input("subject_mask_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                addons_input(ST_ADDONS_IN),
            ],
            outputs=[ST_ADDONS.Output(display_name="addons")],
        )

    @classmethod
    def execute(cls, svd_keep_rank, svd_tail_decay, vision_mean_mix, drop_subject_text, drop_subject_strength,
                subject_mask_strength, subject_mask=None, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Subject Removal", {
            "svd_keep_rank": svd_keep_rank, "svd_tail_decay": svd_tail_decay, "vision_mean_mix": vision_mean_mix,
            "drop_subject_text": drop_subject_text, "drop_subject_strength": drop_subject_strength,
            "subject_mask_strength": subject_mask_strength,
        }, subject_mask=subject_mask))


class AshMoTVH3STStyleDeltaBoost(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3STStyleDeltaBoost",
            display_name="AshMoTV H3 ST Add-on: Style Delta Boost (Experimental)",
            description="Contrastive amplification of what the picture changes in probe text tokens.",
            search_aliases=["ashmotv", "stylesuite", "h3 style delta boost"],
            category=CAT_EXP,
            inputs=[io.Float.Input("style_delta_boost", default=2.5, min=0.0, max=8.0, step=0.1),
                    addons_input(ST_ADDONS_IN)],
            outputs=[ST_ADDONS.Output(display_name="addons")],
        )

    @classmethod
    def execute(cls, style_delta_boost, addons=None) -> io.NodeOutput:
        return io.NodeOutput(chain(addons, "Style Delta Boost", {"style_delta_boost": style_delta_boost}))


class AshMoTVH3PromptBuilder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3PromptBuilder",
            display_name="AshMoTV H3 Prompt Builder",
            description=("Formats a clean MiniMax H3 main prompt for V2V Full Restyle, VFX Material Reskin, Relight, "
                         "Stop-Motion Craft, T2V, H3-Image T2I/I2I, or Content-Head Identity Lock."),
            search_aliases=["ashmotv", "stylesuite", "h3 prompt builder", "prompt template", "v2v prompt"],
            category=CAT,
            inputs=[
                io.Combo.Input("mode", options=list(pr.PROMPT_MODES), default=pr.PROMPT_MODES[0]),
                io.String.Input("scene_or_subject", multiline=True, default=""),
                io.String.Input("extra_instructions", multiline=True, default=""),
                io.String.Input("style_caption", default="", optional=True, force_input=True),
                io.Boolean.Input("enforce_no_photo", default=True),
            ],
            outputs=[io.String.Output(display_name="prompt")],
        )

    @classmethod
    def execute(cls, mode, scene_or_subject, extra_instructions, enforce_no_photo,
                style_caption="") -> io.NodeOutput:
        out = pr.build_h3_prompt(
            mode=mode,
            scene_or_subject=scene_or_subject,
            extra_instructions=extra_instructions,
            style_caption=style_caption or "",
            enforce_no_photo=enforce_no_photo,
        )
        return io.NodeOutput(out)


class AshMoTVH3StyleTokensInspector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3StyleTokensInspector",
            display_name="AshMoTV H3 Style Tokens Inspector",
            description=("Shows, on the style image's patch grid: where picture tokens match subject words, "
                         "how much each patch changed under Subject Removal, and per-token norms."),
            search_aliases=["ashmotv", "stylesuite", "h3 inspector", "style tokens inspector", "token heatmap"],
            category=CAT,
            inputs=[
                ST_INSPECT_IN.Input("inspect"),
                io.String.Input("subject_words", default=""),
                io.Clip.Input("clip", optional=True),
            ],
            outputs=[io.Image.Output(display_name="panel"), io.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, inspect, subject_words="", clip=None) -> io.NodeOutput:
        basis, words = inspect.get("basis"), inspect.get("words", "")
        if (subject_words or "").strip():
            if clip is None:
                logging.warning(f"{st.LOG_PREFIX} inspector: subject_words needs the clip input; using drop_subject_text")
            else:
                basis, words = st.build_subject_basis(clip, subject_words), subject_words
        panel, report = st.render_inspect(inspect, basis=basis, words=words)
        print(report, flush=True)
        return io.NodeOutput(panel, report)


# ---------------------------------------------------------------------------
# Tools (`AshMoTV-H3-StyleSuite/tools`)
# ---------------------------------------------------------------------------

def _parse_sigma_list(text):
    parts = [p.strip() for p in (text or "").replace(";", ",").split(",") if p.strip()]
    return tuple(float(p) for p in parts) if parts else (0.001, 0.75)


class AshMoTVH3HeadProbe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3HeadProbe",
            display_name="AshMoTV H3 Head Probe",
            description=("Measures which heads track style vs subject over a factorial <style>/<subject>.png grid. "
                         "Supports both MiniMax H3 Video and H3 Image. Saves a profile in profiles/ for Head Profile."),
            search_aliases=["ashmotv", "stylesuite", "h3 head probe", "style purity"],
            category=CAT_TOOLS,
            inputs=[
                io.Model.Input("model"), io.Vae.Input("vae"), io.Clip.Input("clip"),
                io.String.Input("dataset_dir", default=""),
                io.String.Input("profile_name", default="h3_probe_custom"),
                io.Int.Input("probe_side", default=512, min=128, max=1024, step=32),
                io.Combo.Input("probe_fit", options=["crop", "keep aspect"], default="crop"),
                io.Int.Input("token_side", default=448, min=64, max=1024, step=32),
                io.String.Input("stream_sigmas", default="0.001, 0.75"),
                io.Float.Input("pic_sigma", default=0.85, min=0.05, max=0.99, step=0.05),
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1),
            ],
            outputs=[io.String.Output(display_name="profile_path"), io.Image.Output(display_name="heatmap"),
                     io.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, model, vae, clip, dataset_dir, profile_name, probe_side, probe_fit, token_side, stream_sigmas,
                pic_sigma, seed) -> io.NodeOutput:
        h3_cls = getattr(comfy.model_base, "MiniMaxH3", None)
        h3_img_cls = getattr(comfy.model_base, "MiniMaxH3Image", None)
        valid_types = tuple(c for c in (h3_cls, h3_img_cls) if c is not None)
        if valid_types and not isinstance(model.model, valid_types):
            raise ValueError(f"{hp.LOG_PREFIX} expects a MiniMax H3 video or image model")
        path, heatmap, report = hs.run_h3_head_probe(
            model, vae, clip, dataset_dir, profile_name=profile_name, probe_side=probe_side, probe_fit=probe_fit,
            token_side=token_side, stream_sigmas=_parse_sigma_list(stream_sigmas), pic_sigma=pic_sigma, seed=seed)
        return io.NodeOutput(path, heatmap, report)


class AshMoTVH3StyleSwatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3StyleSwatch",
            display_name="AshMoTV H3 Style Swatch",
            description="Seamless Efros-Freeman texture quilt of the style image, optionally avoiding a subject mask.",
            search_aliases=["ashmotv", "stylesuite", "h3 swatch", "texture quilt"],
            category=CAT_TOOLS,
            inputs=[
                io.Image.Input("style_image"),
                io.Mask.Input("subject_mask", optional=True),
                io.Int.Input("patch_size", default=128, min=32, max=512, step=16),
                io.Float.Input("overlap_ratio", default=0.25, min=0.10, max=0.45, step=0.05),
                io.Int.Input("out_width", default=0, min=0, max=4096, step=32),
                io.Int.Input("out_height", default=0, min=0, max=4096, step=32),
                io.Float.Input("randomness", default=0.25, min=0.0, max=2.0, step=0.05),
                io.Boolean.Input("allow_flip", default=True),
                io.Boolean.Input("avoid_reassembly", default=True),
                io.Int.Input("feather", default=3, min=0, max=16, step=1),
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1),
            ],
            outputs=[io.Image.Output(display_name="swatch")],
        )

    @classmethod
    def execute(cls, style_image, patch_size, overlap_ratio, out_width, out_height, randomness, allow_flip,
                avoid_reassembly, feather, seed, subject_mask=None) -> io.NodeOutput:
        return io.NodeOutput(sw.build_seamless_swatch(
            style_image, subject_mask=subject_mask, patch_size=patch_size, overlap_ratio=overlap_ratio,
            out_width=out_width, out_height=out_height, randomness=randomness, allow_flip=allow_flip,
            avoid_reassembly=avoid_reassembly, feather=feather, seed=seed))


class AshMoTVH3FrameHold(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AshMoTVH3FrameHold",
            display_name="AshMoTV H3 Frame Hold (Animate on 2s/3s)",
            description=("Steps a smooth source video into stop-motion / hand-drawn cadence (animate on 2s or 3s) "
                         "while keeping the exact frame count and audio sync before MiniMaxH3ReferenceToVideo."),
            search_aliases=["ashmotv", "stylesuite", "h3 frame hold", "animate on 2s", "stop motion cadence"],
            category=CAT_TOOLS,
            inputs=[
                io.Image.Input("images"),
                io.Int.Input("hold_every", default=2, min=1, max=12, step=1),
                io.Int.Input("start_offset", default=0, min=0, max=11, step=1),
            ],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, hold_every=2, start_offset=0) -> io.NodeOutput:
        n = int(images.shape[0])
        step = max(1, int(hold_every))
        if n <= 1 or step <= 1:
            return io.NodeOutput(images)
        off = int(start_offset) % step
        idx = []
        for i in range(n):
            k = ((i - off) // step) * step + off
            idx.append(min(max(k, 0), n - 1))
        out = images[torch.tensor(idx, dtype=torch.long, device=images.device)]
        return io.NodeOutput(out)


NODES = [
    # Core
    AshMoTVH3AutoStyleDirector,
    AshMoTVH3SharedAttentionSimple, AshMoTVH3SharedAttentionAdvanced,
    AshMoTVH3StyleTokensSimple, AshMoTVH3StyleTokensAdvanced,
    AshMoTVH3PromptBuilder, AshMoTVH3StyleTokensInspector,
    # Main SA Add-ons
    AshMoTVH3SAStyleIDPlusPlus, AshMoTVH3SAV2VRestyle, AshMoTVH3SATargetMask, AshMoTVH3SAAnimatedRef,
    AshMoTVH3SAAntiReference, AshMoTVH3SAHeadProfile, AshMoTVH3SAOutputAdaIN, AshMoTVH3SAExtraStyles,
    AshMoTVH3SAAntiLeak, AshMoTVH3SASchedules,
    # Main ST Add-ons
    AshMoTVH3STAutoCaptionVLM, AshMoTVH3STSubjectRemoval,
    # Tools
    AshMoTVH3HeadProbe, AshMoTVH3StyleSwatch, AshMoTVH3FrameHold,
    # Experimental
    AshMoTVH3SANVQG, AshMoTVH3SAStyleComposer, AshMoTVH3SARefInversion, AshMoTVH3SAPictureGate,
    AshMoTVH3SAVelocityGuidance, AshMoTVH3STStyleDeltaBoost,
]


def _with_tooltips(node):
    """Wrap a node's define_schema so every input/output gets its plain-language tooltip (h3_tooltips.py)."""
    original = node.define_schema.__func__

    def define_schema(cls):
        return tt.apply_tips(original(cls))

    node.define_schema = classmethod(define_schema)
    return node


for _node in NODES:
    _with_tooltips(_node)


# ---------------------------------------------------------------------------
# Backward-Compatibility Legacy Aliases (hidden/deprecated V026 node IDs)
# ---------------------------------------------------------------------------

_SCHEMA_SUPPORTS_DEPRECATED = "is_deprecated" in inspect.signature(io.Schema).parameters
_LEGACY_OUTPUT_TYPES = {
    SA_ADDONS_TYPE: SA_ADDONS_LEGACY,
    ST_ADDONS_TYPE: ST_ADDONS_LEGACY,
    ST_INSPECT_TYPE: ST_INSPECT_LEGACY,
}

LEGACY_NODE_SPECS = [
    (AshMoTVH3AutoStyleDirector, "H3AutoStyleDirectorV026", "H3 Auto Style Director v0.26"),
    (AshMoTVH3SharedAttentionSimple, "H3SharedAttentionSimpleV026", "H3 Shared Attention (Simple) v0.26"),
    (AshMoTVH3SharedAttentionAdvanced, "H3SharedAttentionAdvancedV026", "H3 Shared Attention (Advanced) v0.26"),
    (AshMoTVH3StyleTokensSimple, "H3StyleTokensSimpleV026", "H3 Style Tokens (Simple) v0.26"),
    (AshMoTVH3StyleTokensAdvanced, "H3StyleTokensAdvancedV026", "H3 Style Tokens (Advanced) v0.26"),
    (AshMoTVH3PromptBuilder, "H3PromptBuilderV026", "H3 Prompt Builder v0.26"),
    (AshMoTVH3StyleTokensInspector, "H3StyleTokensInspectorV026", "H3 Style Tokens Inspector v0.26"),
    (AshMoTVH3SAStyleIDPlusPlus, "H3SAStyleIDPlusPlusV026", "H3 SA Add-on: StyleID++ (PDR + ACR) v0.26"),
    (AshMoTVH3SAV2VRestyle, "H3SAV2VRestyleV026", "H3 SA Add-on: V2V / I2I Restyle v0.26"),
    (AshMoTVH3SATargetMask, "H3SATargetMaskV026", "H3 SA Add-on: Target Mask (VFX) v0.26"),
    (AshMoTVH3SAAnimatedRef, "H3SAAnimatedRefV026", "H3 SA Add-on: Animated Reference v0.26"),
    (AshMoTVH3SAAntiReference, "H3SAAntiReferenceV026", "H3 SA Add-on: Anti-Reference v0.26"),
    (AshMoTVH3SAHeadProfile, "H3SAHeadProfileV026", "H3 SA Add-on: Head Profile v0.26"),
    (AshMoTVH3SAOutputAdaIN, "H3SAOutputAdaINV026", "H3 SA Add-on: Output AdaIN & Colour v0.26"),
    (AshMoTVH3SAExtraStyles, "H3SAExtraStylesV026", "H3 SA Add-on: Extra Styles v0.26"),
    (AshMoTVH3SAAntiLeak, "H3SAAntiLeakV026", "H3 SA Add-on: Anti-Leak v0.26"),
    (AshMoTVH3SASchedules, "H3SASchedulesV026", "H3 SA Add-on: Schedules v0.26"),
    (AshMoTVH3STAutoCaptionVLM, "H3STAutoCaptionVLMV026", "H3 ST Add-on: Auto Caption (VLM) v0.26"),
    (AshMoTVH3STSubjectRemoval, "H3STSubjectRemovalV026", "H3 ST Add-on: Subject Removal v0.26"),
    (AshMoTVH3HeadProbe, "H3HeadProbeV026", "H3 Head Probe v0.26"),
    (AshMoTVH3StyleSwatch, "H3StyleSwatchV026", "H3 Style Swatch v0.26"),
    (AshMoTVH3FrameHold, "H3FrameHoldV026", "H3 Frame Hold (Animate on 2s/3s) v0.26"),
    (AshMoTVH3SANVQG, "H3SANVQGV026", "H3 SA Add-on: NVQG (Experimental) v0.26"),
    (AshMoTVH3SAStyleComposer, "H3SAStyleComposerV026", "H3 SA Add-on: StyleComposer Texture (Experimental) v0.26"),
    (AshMoTVH3SARefInversion, "H3SARefInversionV026", "H3 SA Add-on: Ref Inversion (Experimental) v0.26"),
    (AshMoTVH3SAPictureGate, "H3SAPictureGateV026", "H3 SA Add-on: Picture Token Gate (Experimental) v0.26"),
    (AshMoTVH3SAVelocityGuidance, "H3SAVelocityGuidanceV026", "H3 SA Add-on: Velocity Guidance (Experimental) v0.26"),
    (AshMoTVH3STStyleDeltaBoost, "H3STStyleDeltaBoostV026", "H3 ST Add-on: Style Delta Boost (Experimental) v0.26"),
]


def _make_legacy_alias(primary_cls, legacy_id, legacy_display_name):
    """Create a hidden/deprecated compatibility node preserving the legacy V026 ID and slot types."""
    @classmethod
    def define_schema(cls):
        base = primary_cls.define_schema()
        legacy_outputs = []
        for out in base.outputs or []:
            legacy_type = _LEGACY_OUTPUT_TYPES.get(out.io_type)
            if legacy_type is not None:
                legacy_outputs.append(legacy_type.Output(
                    id=out.id,
                    display_name=out.display_name,
                    tooltip=out.tooltip,
                    is_output_list=getattr(out, "is_output_list", False),
                ))
            else:
                legacy_outputs.append(out)
        kw = dict(
            node_id=legacy_id,
            display_name=legacy_display_name,
            description=f"Legacy compatibility alias for {base.display_name}. Use {base.display_name} for new workflows.",
            search_aliases=[],
            category="",
            inputs=list(base.inputs or []),
            outputs=legacy_outputs,
        )
        if _SCHEMA_SUPPORTS_DEPRECATED:
            kw["is_deprecated"] = True
        return io.Schema(**kw)

    return type(
        legacy_id,
        (io.ComfyNode,),
        {
            "__module__": primary_cls.__module__,
            "define_schema": define_schema,
            "execute": primary_cls.__dict__["execute"],
        },
    )


LEGACY_NODES = []
for _primary_cls, _legacy_id, _legacy_name in LEGACY_NODE_SPECS:
    _legacy_cls = _make_legacy_alias(_primary_cls, _legacy_id, _legacy_name)
    LEGACY_NODES.append(_legacy_cls)
    globals()[_legacy_id] = _legacy_cls

ALL_NODES = NODES + LEGACY_NODES


class AshMoTVH3StyleSuiteExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return ALL_NODES


async def comfy_entrypoint() -> AshMoTVH3StyleSuiteExtension:
    return AshMoTVH3StyleSuiteExtension()
