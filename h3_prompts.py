"""Unified prompt templates for MiniMax H3 pipelines (AshMoTV-H3_StyleSuite).

Removes the guesswork of how to phrase prompts across T2V, V2V Full Restyle, V2V VFX Material Reskin,
V2V Relighting, Stop-Motion/Animation Style, H3-Image T2I/I2I, and Content-Head Identity Lock.
"""

from __future__ import annotations

LOG_PREFIX = "[AshMoTV-H3_StyleSuite | Prompt Builder]"

PROMPT_MODES = (
    "V2V Full Restyle",
    "V2V VFX Material Reskin",
    "V2V Relight & Colour Grade",
    "V2V Stop-Motion / Animation Craft",
    "T2V Stylized Scene",
    "H3-Image T2I Style",
    "H3-Image I2I Restyle",
    "Identity / Prop Lock (Content Heads)",
)

_T2V_PREFIX = "integrated_multimodal_description:"


def build_h3_prompt(
    mode="V2V Full Restyle",
    scene_or_subject="",
    extra_instructions="",
    style_caption="",
    enforce_no_photo=True,
):
    """Assemble a clean, task-appropriate MiniMax H3 main prompt string."""
    subj = (scene_or_subject or "").strip()
    extra = (extra_instructions or "").strip()
    cap = (style_caption or "").strip()

    no_photo = (
        " Do not keep photographic skin, realistic live-action textures, or original camera lighting."
        if enforce_no_photo else ""
    )

    if mode == "V2V Full Restyle":
        if subj:
            base = (
                f"Follow <Video 1>'s exact motion, timing, camera movement, and composition, "
                f"completely re-rendering {subj} and the entire scene in the target artistic medium and material."
                f"{no_photo}"
            )
        else:
            base = (
                "Follow <Video 1>'s exact motion, timing, camera movement, and composition, "
                "completely re-rendering the entire scene in the target artistic medium and material."
                f"{no_photo}"
            )
    elif mode == "V2V VFX Material Reskin":
        target = subj or "the masked object"
        base = (
            f"Follow <Video 1>'s exact motion, camera movement, timing, lighting, and background, "
            f"transforming ONLY {target} into the target physical surface material while keeping all "
            f"unmasked people, faces, clothing, props, and scenery identical to <Video 1>."
        )
    elif mode == "V2V Relight & Colour Grade":
        focus = f" on {subj}" if subj else ""
        base = (
            f"Follow <Video 1>'s exact motion, people, objects, textures, and composition, "
            f"changing ONLY the lighting direction, exposure contrast, atmospheric mood, and cinematic "
            f"colour grade{focus} to match the target look while preserving all original subjects and details."
        )
    elif mode == "V2V Stop-Motion / Animation Craft":
        what = f"re-animating {subj} and the entire scene" if subj else "re-animating the entire scene"
        base = (
            f"Follow <Video 1>'s exact motion path, timing, and composition, {what} in the target "
            f"handcrafted animation style, tactile physical materials, and stylized motion cadence."
            f"{no_photo}"
        )
    elif mode == "T2V Stylized Scene":
        body = subj or "A cinematic medium tracking shot moving smoothly through a vivid scene."
        if not body.lower().startswith(_T2V_PREFIX):
            body = f"{_T2V_PREFIX} {body}"
        if enforce_no_photo:
            body = body.rstrip(".") + ". Rendered completely in the target artistic medium, not a live-action photograph."
        base = body
    elif mode == "H3-Image T2I Style":
        body = subj or "A striking editorial composition with clear focal depth."
        if enforce_no_photo:
            body = body.rstrip(".") + ". Rendered completely in the target artistic medium and texture, not a photograph."
        base = body
    elif mode == "H3-Image I2I Restyle":
        what = f"{subj} and the entire image" if subj else "the entire image"
        base = (
            f"Keep <Picture 1>'s exact composition, pose, subjects, and spatial layout, "
            f"completely re-rendering {what} in the target artistic medium and material.{no_photo}"
        )
    elif mode == "Identity / Prop Lock (Content Heads)":
        body = subj or "A cinematic medium shot of the featured subject in a new environment with natural dramatic lighting."
        if not body.lower().startswith(_T2V_PREFIX):
            body = f"{_T2V_PREFIX} {body}"
        base = (
            body.rstrip(".")
            + ". Preserve the reference subject's exact identity, form, and defining details while adapting "
              "lighting, atmosphere, and rendering naturally to the new scene."
        )
    else:
        raise ValueError(f"{LOG_PREFIX} unknown prompt mode {mode!r}")

    parts = [base.strip()]
    if cap:
        parts.append(cap)
    if extra:
        parts.append(extra)
    return " ".join(p for p in parts if p)
