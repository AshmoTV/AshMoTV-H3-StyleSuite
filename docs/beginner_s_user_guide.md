# AshMoTV-H3-StyleSuite — Beginner's User Guide

Welcome to **AshMoTV-H3-StyleSuite** for **MiniMax H3 Video** and **MiniMax H3 Image**. This pack lets you transfer any art style, physical craft (like wool felt, clay, embroidery, or woodcut), lighting mood, or surface material onto videos and images **without training a LoRA**.

---

## 1. Installation & Requirements

1. **ComfyUI Version:** ComfyUI `v0.38.0+` for MiniMax H3 Video, or `v0.45.0+` for MiniMax H3 Image.
2. **Install the Pack:** Clone or copy this folder into:
   ```text
   ComfyUI/custom_nodes/AshMoTV-H3-StyleSuite/
   ```
3. **Restart ComfyUI.** All nodes appear under the **`AshMoTV-H3-StyleSuite`** menu. Existing workflows from earlier versions continue to load and execute automatically via built-in legacy compatibility nodes.
4. **Recommended Models:**
   * **H3 Video:** `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `minimax_h3_video_vae_int8_convrot.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`, and `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (`CLIPLoader`, type `minimax`).
   * **H3 Image:** `minimax_h3_image_pruned_int8_convrot.safetensors`, `minimax_h3_image_vae_fp16.safetensors`, and the same H3 CLIP.
   * **Optional Auto-Captioner (Highly Recommended):** `qwen3vl_4b_bf16.safetensors` loaded via ComfyUI's built-in `CLIPLoader` with `type = krea2`. It runs for a few seconds to read your style image and automatically unloads itself from VRAM before sampling starts.

---

## 2. The Fastest Way to Start (Drag & Drop Workflows)

Open the `workflows/` folder inside the node pack and drag any `.json` file directly onto your ComfyUI canvas:

* **Start here for Video-to-Video (V2V):** `00_auto_style_director_v2v.json`
* **Start here for Text-to-Video (T2V):** `00b_auto_style_director_t2v.json`
* **Start here for H3-Image Text-to-Image (T2I):** `07_h3_image_t2i_style.json`
* **Start here for H3-Image Image-to-Image (I2I):** `08_h3_image_i2i_restyle.json`

All 11 bundled templates are pre-configured with **`ModelAttentionBackend`** (`attention = comfy kitchen attention`) for fast generation.

---

## 3. How the Pack Works (In 30 Seconds)

Style enters MiniMax H3 through **two cooperating channels**:

1. **`AshMoTV H3 Style Tokens` (The "Concept" Channel):** Feeds a smart description and/or visual summary of your style image into your `positive` prompt conditioning.
2. **`AshMoTV H3 Shared Attention` (The "Texture & Brushwork" Channel):** Runs your style image alongside the video/image inside the model's attention layers so actual brushstrokes, weave, lighting, and grain transfer directly.

You don't have to juggle 40 sliders to coordinate these two channels—**`AshMoTV H3 Auto Style Director`** connects to both and configures them automatically.

---

## 4. Your First Render Using `AshMoTV H3 Auto Style Director`

In `00_auto_style_director_v2v.json` or `00b_auto_style_director_t2v.json`, you only need to touch **3 main controls**:

1. **`task`:** Pick what you are doing (`V2V Full Restyle`, `T2V Stylized Scene`, `V2V VFX Masked Reskin`, `V2V Relight & Colour Grade`, `V2V Stop-Motion / Animation Craft`, `H3-Image T2I Style`, or `H3-Image I2I Restyle`).
2. **`style_strength` (default `0.65`):**
   * Lower (`0.35–0.50`) for a subtle painterly touch.
   * Higher (`0.75–0.90`) for heavy material transformation (like clay, felt, or woodcut).
3. **`source_lock` (default `0.60`, for V2V / I2I):**
   * Higher (`0.75–0.90`) to lock tightly to the original video's movement and silhouettes.
   * Lower (`0.30–0.45`) to let the model re-draw shapes more freely in the new art style.

**Two helpful extras on Auto Style Director:**
* **`style_type`:** Leave on `auto (VLM)` so Qwen3-VL-4B automatically recognizes whether your style is `linework`, `2d_art`, `3d_craft`, or `photo_grade`. If you ever want to force a specific look, just pick it manually from the dropdown.
* **Overriding a slider:** If you ever want to tweak `start_percent`, `end_percent`, `ref_share`, `ref_sigma_scale`, or `blocks` directly on `AshMoTV H3 Shared Attention`, just change the slider—your manual edit automatically takes precedence over Auto Style Director.

---

## 5. Golden Rules for Great Results

### For MiniMax H3 Video (T2V & V2V)
* **Sampler:** `res_multistep` + `simple` scheduler, **20 steps**, `denoise = 1.0`.
* **Frame Lengths:** H3 Video works best at `17k + 5` frames (**22, 39, 56, 73, 90**). `AshMoTV H3 Auto Style Director` snaps your source video length to this automatically.
* **V2V vs. T2V Style Tokens:**
  * For **V2V**, use `merge = probe text` and `placement = after prompt` (so `<Video 1>` stays first and doesn't fight the style image).
  * For **T2V**, use `merge = image tokens + probe text` and `placement = before prompt`, paired with **`AshMoTV H3 SA Add-on: Head Profile`** (`polarity = style`) to stop the style image's characters/background from leaking into your scene.

### For MiniMax H3 Image (T2I & I2I)
* **Sampler (Critical):** Always use **`euler`** + **`simple`** scheduler, **6 steps**. Do *not* use `lcm` or `beta`—H3-Image is distilled onto a fixed 6-step `simple` schedule, and off-grid samplers cause grain and double edges.
* **Clean Final Steps (Critical):** Keep **`end_percent = 0.65`** on `AshMoTV H3 Shared Attention` (pre-set in workflows `07` and `08` and Auto Style Director). This turns Shared Attention off for Steps 5–6 so H3-Image's 2D ViT VAE decodes cleanly without any `16×16` grid noise.
* **Stop Subject Cloning:** Always keep **`AshMoTV H3 SA Add-on: Head Profile`** (`h3_probe_avg.json`, `polarity = style`) connected on H3-Image T2I so the style image's character doesn't overwrite your prompt.

---

## 6. Quick Troubleshooting Cheat Sheet

| What you see | Quick fix |
|---|---|
| **Style image's character or background leaks into your scene** | Connect **`Head Profile`** (`polarity = style`, `content_heads`, `0.60`), or raise `start_percent` to `0.15–0.20` on `AshMoTV H3 Shared Attention`. |
| **Output still looks too photorealistic in V2V** | Lower `source_lock` on Auto Director (or lower `ref_video_end_percent` to `0.30–0.35` on `V2V / I2I Restyle` and make sure `cut_ref_video_vision = True`). |
| **Fine `16×16` grid/noise pattern on H3-Image** | Verify `sampler = euler`, `scheduler = simple`, `steps = 6`, and **`end_percent = 0.65`** on `AshMoTV H3 Shared Attention`. |
| **Dark style image makes faces/daylight too dark** | Set `preserve_luma = 0.50–0.70` on `Output AdaIN & Colour`. |
| **Want cartoon proportions, not just painted realistic shapes** | Switch `caption_focus` on `Auto Caption (VLM)` to **`style + character design language`** and mention stylized proportions in your prompt. |
