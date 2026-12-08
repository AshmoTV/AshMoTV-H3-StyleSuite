# AshMoTV-H3-StyleSuite — Complete Node & Parameter Appendix

This appendix lists all **28 nodes** in **AshMoTV-H3-StyleSuite**, ordered from the **most important everyday nodes** down to **advanced overrides, tools, and experimental nodes**. Every dial is explained in plain, simple language with practical examples.

> **Backward Compatibility Note:** Legacy `V026` node IDs remain registered as hidden compatibility aliases so older workflows continue to load and run cleanly without missing-node errors.

---

## Part 1: Core Nodes (`AshMoTV-H3-StyleSuite`)

### 1. `AshMoTV H3 Auto Style Director`
**What it does:** Your all-in-one "smart assistant." Instead of setting 30–40 dials manually, you give it your style image (and optional source video) and it automatically picks the best settings for `AshMoTV H3 Shared Attention`, `AshMoTV H3 Style Tokens`, prompt wording, and output dimensions.

* **`style_image`:** The picture (or short video clip) whose look you want to copy.
* **`task`:** What you are making (e.g., `V2V Full Restyle`, `T2V Stylized Scene`, `V2V VFX Masked Reskin`, `H3-Image T2I Style`).
* **`style_strength` (`0.0–1.0`, default `0.65`):** Master intensity dial. `0.35` = light touch; `0.65` = balanced; `0.90` = heavy transformation.
* **`source_lock` (`0.0–1.0`, default `0.60`):** For V2V/I2I only. `0.85` = hug the original video's movement and shapes tightly; `0.35` = let the new style reshape things freely.
* **`attention_mode`:** `auto (best per style)` picks StyleID++ PDR for crisp linework/3D craft and Untwisting RoPE for soft paintings/relighting. You can also force `pdr (StyleID++)` or `untwisting_rope`.
* **`source_video` (optional):** Your input video (V2V) or photo (I2I). Used to auto-match aspect ratio, frame count, and motion speed.
* **`scene_or_subject`:** Short description of what's in your scene (e.g., *"the dancer in the street"* or *"an arabian horse portrait"*).
* **`vlm_clip` (optional):** Connect Qwen3-VL-4B (`CLIPLoader`, type `krea2`) so Auto Director can visually identify any art medium zero-shot and write a clean style caption.
* **`target_mask` (optional):** A video/image mask if you only want to restyle one object (like a jacket).
* **`style_mask` (optional):** A mask on your style image (e.g., from RMBG/BiRefNet) to hide a messy background behind a figurine.
* **`max_side` (Advanced, default `832`):** Caps output video/image resolution (multiples of 32).
* **`style_mask_mode` (Advanced):** `keep_masked_only` = standard foreground mask (white = keep figurine, black = hide background); `hide_masked` = white hides the area.
* **`auto_prep_style` (Advanced, default `True`):** Automatically resizes oversized 4K style images down to `<= 768px` so textures stay at the right scale, and zoom-crops tiny dense typography when needed.
* **`auto_bg_mask` (Advanced, default `True`):** Automatically masks out blurry bokeh backgrounds behind 3D craft figurines if you didn't supply a manual `style_mask`.
* **`style_type` (default `auto (VLM)`):** Permanent escape hatch. Leave on `auto (VLM)` 95% of the time, or manually force `linework`, `2d_art`, `3d_craft`, or `photo_grade`.
* **Outputs:** `sa_addons` (wire to Shared Attention), `st_addons` (wire to Style Tokens), `style_image` (prepped image), `prompt`, `width`, `height`, `length`, and `plan_report` (wire to `PreviewAny` to read what it chose).

---

### 2. `AshMoTV H3 Shared Attention (Simple)`
**What it does:** The main engine that transfers brushwork, texture, lighting, and material from your `style_image` into the MiniMax H3 model during generation.

* **`model` / `vae` / `style_image`:** Your H3 model, matching VAE, and style reference.
* **`style_prompt` (optional):** Connect `style_prompt` from `AshMoTV H3 Style Tokens` so the style stream understands its own image cleanly.
* **`width` / `height` / `fit`:** Resize the style image before encoding (`0` = keep original size; `keep aspect` preserves proportions).
* **`ref_share_start` / `ref_share_end` (default `0.20` -> `0.25`):** How strongly the output borrows from the style image from start to finish. Think of it like paint opacity: `0.15` is a light wash, `0.30` is thick paint, `0.60+` turns the whole scene into flat texture.
* **`high_scale_start` / `high_scale_end` (default `0.0` -> `0.1`):** Controls *exact position matching*. Keep near `0.0` so the model does NOT copy the pose or layout of the style image. Only raise toward `0.8–1.0` for Identity Lock.
* **`low_scale_start` / `low_scale_end` (default `1.4` -> `1.6`):** Controls *broad texture and brushwork*. Higher values pull bolder strokes and richer palette without copying layout. Too high (`2.0+`) can cause grain.
* **`ref_sigma_scale` (default `0.75`):** How much noise is added to the style image (`0.0` = crystal clear, `1.0` = same noise as the video). Around `0.65–0.75` makes the model read the style as *texture* instead of copying solid objects; lower (`0.25–0.35`) is sharper for ink/linework.
* **`blocks` (default `"0-999"`):** Which layers of the model receive style (`0-999` = all 50 layers; `"10-49"` = skip early layout layers).
* **`start_percent` (default `0.05`):** When Shared Attention turns ON (`0.0` = very first step, `0.20` = after 20% of steps). Raising this lets the prompt lock in composition before style kicks in.
* **`end_percent` (Advanced, default `1.0`):** When Shared Attention turns OFF. Keep `1.0` for video; set **`0.65` for 6-step H3-Image** so the last 2 steps polish cleanly without `16×16` grid noise.
* **`addons`:** Plug add-ons (or `Auto Style Director`'s `sa_addons`) here.

---

### 3. `AshMoTV H3 Style Tokens (Simple)`
**What it does:** Reads your `style_image` with H3's vision-language encoder and injects the *concept* of the style into your `positive` prompt.

* **`clip` / `style_image` / `positive`:** H3's Qwen3-VL-32B CLIP, your style image, and your main prompt conditioning.
* **`merge`:** How style is added to `positive`:
  * `image tokens`: Adds the visual picture tokens (richest look, best with `Head Profile`).
  * `probe text`: Adds text tokens that "looked at" the style image without adding picture tokens (best for V2V/I2I so `<Video 1>` isn't crowded).
  * `image tokens + probe text`: Both together (strongest for T2V/T2I).
  * `none`: Leaves `positive` untouched and only outputs `style_prompt`.
* **`placement`:** `before prompt` (best for T2V/T2I) or `after prompt` (best for V2V/I2I so your source video stays first).
* **`token_side` (default `448`):** Resolution sent to the vision encoder (`448` is the sweet spot; `512–544` for tiny ink/typography).
* **`style_start` (Advanced, default `0.0`):** Delays Style Tokens in `positive` until this point in sampling. Raise this alongside `Shared Attention`'s `start_percent` if you want early steps 100% unstyled.
* **`addons`:** Plug `Auto Caption (VLM)`, `Subject Removal`, or `Auto Style Director`'s `st_addons` here.
* **Outputs:** `positive` (wire to Guider), `style_prompt` (wire to Shared Attention), `inspect` (wire to Inspector).

---

### 4. `AshMoTV H3 Prompt Builder`
**What it does:** Writes a properly formatted MiniMax H3 prompt so you don't have to remember `<Video 1>` / `<Picture 1>` phrasing.

* **`mode`:** Choose your workflow (`V2V Full Restyle`, `T2V Stylized Scene`, `V2V VFX Material Reskin`, `H3-Image T2I Style`, etc.).
* **`scene_or_subject`:** What you want to see or change (e.g., *"the jacket"* or *"a horse in a misty forest"*).
* **`extra_instructions`:** Optional camera angle, mood, or lighting notes.
* **`style_caption` (optional):** Wire `Auto Caption (VLM)`'s `caption` here if you want the style text echoed in the main prompt too.
* **`enforce_no_photo` (default `True`):** Adds anti-photoreal wording so H3 commits fully to the stylized art medium.

---

### 5. `AshMoTV H3 Shared Attention (Advanced)`
**What it does:** Same engine as Simple, plus extra low-level controls for power users.

* **Additional dials beyond Simple:**
  * **`share_mode`:** `fixed` (recommended, predictable blend) vs. `bias` (lets the model decide how much to look at the style, nudged by `ref_bias`).
  * **`ref_bias`:** Only used in `bias` mode; positive = stronger style, negative = weaker.
  * **`guidance` (default `1.0`):** Above `1.0` runs an extra unstyled pass and pushes away from it (2× slower, stronger style).
  * **`beta` (default `2.5`):** Controls how steeply the curve transitions from `high_scale` to `low_scale`.
  * **`time_scale` / `nope_scale` / `time_mode` (Advanced):** Fine-tuning for temporal matching (`every_frame` vs. `first_frame`) and position-free global style strength (`nope_scale`).
  * **`ref_seed` (Advanced):** Seed for style noise and shuffling.
  * **`apply_to` (Advanced):** `cond_and_uncond` (recommended) or `cond_only`.
  * **`debug`:** Prints per-block style attention percentages to the ComfyUI console.

---

### 6. `AshMoTV H3 Style Tokens (Advanced)`
**What it does:** Same as Simple, plus manual `probe_text` editing, multi-style images, and tile scrambling.

* **Additional dials beyond Simple:**
  * **`probe_text`:** The text sentence encoded alongside the style image (automatically overridden if `Auto Caption (VLM)` is connected).
  * **`scramble` (Advanced, default `0`):** Shuffles square tiles of the style image before encoding to break up recognizable subjects (prefer `AshMoTV H3 Style Swatch` for cleaner seams).
  * **`drop_sink` (Advanced, default `True`):** Removes a redundant separator token when joining prompts.
  * **`style_image_2` / `style_image_3`:** Blend up to 3 style images together.
  * **`debug`:** Prints token counts and diagnostics to the console.

---

### 7. `AshMoTV H3 Style Tokens Inspector`
**What it does:** A diagnostic viewer that shows you a heatmap of your style image's patches—highlighting where subject words (like `"face"` or `"dress"`) live and how much `Subject Removal` changed them.

* **`inspect`:** Wire from `AshMoTV H3 Style Tokens`.
* **`subject_words` / `clip`:** Optional words to highlight on the heatmap (e.g., `"woman, dress"`).
* **Outputs:** `panel` (preview image) and `report` (text summary).

---

## Part 2: Main Add-ons (`AshMoTV-H3-StyleSuite/add-ons`)

### 8. `AshMoTV H3 ST Add-on: Auto Caption (VLM)`
**What it does:** Uses a small vision model (Qwen3-VL-4B, `type = krea2`) to look at your style image and write a clean, subject-free style description, then immediately unloads itself from VRAM.

* **`vlm_clip` / `style_image`:** Your 4B VLM and style image (or video batch).
* **`caption_focus`:** Tells the VLM *what* to describe:
  * `art style & medium`: Pure brushwork, material, palette, lighting (ignores people/objects).
  * `style + character design language`: Also captures stylized body/face proportions (great for cartoons and infographics).
  * `surface material only`: Pure material/shader finish (for VFX reskins like gold armor).
  * `lighting & colour grade`: Pure cinematography and color mood.
  * `animation & craft physics`: Stop-motion cadence, cut-paper, claymation feel.
  * `custom`: Uses your own text in `instruction`.
* **`merge_mode`:** Overrides `Style Tokens`' merge mode (`auto (image + probe)` for T2V/T2I, `probe text` for V2V, `pure text` for zero image bleed, or `keep node merge`).
* **`subject_mask` / `apply_mask` / `mask_mode`:** Optionally hides a subject or cluttered background before the VLM reads the image.
* **`multi_frame` (default `True`):** Tiles up to 4 frames of a video style clip into a 2×2 sheet so the VLM sees motion/craft cues.
* **`max_side` / `max_length` / `do_sample` / `repetition_penalty` / `thinking` / `unload_after`:** Keep `do_sample = False`, `thinking = False`, `max_length = 160`, and `unload_after = True`.

---

### 9. `AshMoTV H3 SA Add-on: StyleID++ (PDR + ACR)`
**What it does:** Upgrades Shared Attention with two modern style-transfer techniques: **PDR** (removes position coordinates during style matching so top/bottom layout never leaks) and **ACR** (keeps brushstrokes coherent across neighboring regions).

* **`pdr_no_rope` (default `True`):** Turns on Position-Decoupled Retrieval (zero speed cost, great for crisp linework and 3D craft).
* **`acr_enabled` (default `True`):** Turns on Affinity-Coherent Refinement for cleaner, less blotchy strokes (turn OFF on `3d_craft` or sparse black/white canvases).
* **`acr_kappa_q` / `acr_kappa_s` (defaults `16` / `32`):** How many content neighbors and top style matches each patch considers (raise to `48 / 64` for high-res H3-Image).
* **`acr_lambda_self` / `acr_lambda_aff` (defaults `0.20` / `0.20`):** Balance between each patch's own best style match (`self`) and what its neighbors picked (`aff`).
* **`acr_blocks` (default `"18-45"`):** Layers where ACR runs.
* **`acr_end_percent` (default `1.0`):** When ACR stops.
* **`acr_temporal_neighbors` (default `True`):** Shares style matches across adjacent video frames to reduce flicker.
* **`acr_head_chunk` (Advanced, default `8`):** Keeps VRAM usage tiny on 12 GB GPUs.

---

### 10. `AshMoTV H3 SA Add-on: Head Profile`
**What it does:** Routes style through only the specific attention heads that specialize in style (or flips it to lock a character/prop's identity).

* **`polarity`:**
  * `style (keep style, drop subject)`: Default for style transfer—stops characters and backgrounds from leaking out of your style image.
  * `content (lock subject/prop, drop style)`: Flips the switch to lock a character or prop's identity into a brand new scene/lighting.
* **`head_profile` / `head_profile_path`:** Selects the calibration file (`h3_probe_avg.json` is bundled and works on both H3-Video and H3-Image).
* **`head_pic_gate_mode` / `head_pic_keep_frac` (default `content_heads` / `0.60`):** Keeps the top 60% of style heads open to `<Picture 1>` and blocks the other 40% (subject-leaking heads).
* **`head_pic_gate_text` (default `True`):** Applies the same head filter when prompt text reads `<Picture 1>`.
* **`head_stream_mode` / `strength` / `keep_frac` / `preserve_share` / `max_mult` / `head_max_share`:** Optional per-head weighting on the Shared Attention stream itself (leave `off` for normal style transfer; set `hard_top_k` with `0.45` for Content-Head Identity Lock).

---

### 11. `AshMoTV H3 SA Add-on: Target Mask (VFX)`
**What it does:** Restricts style/material transfer to a masked region of your video (e.g., turning only a jacket into hammered gold while keeping the rest of the scene conditioned on `<Video 1>`).

* **`target_mask`:** White (`1.0`) = apply style here; Black (`0.0`) = leave unstyled.
* **`invert`:** Flips white and black.
* **`feather` (default `0.08`):** Softens the mask edge so the material blends naturally.
* **`outside_scale` (default `0.0`):** Optional tiny amount of style outside the mask (e.g., `0.10` for subtle color bounce).
* **`lock_bg` (default `True`):** When releasing `<Video 1>` in V2V, releases it *only* inside the mask so the background stays locked to the source video. *(Tip: composite over your original footage in post for pixel-identical background.)*

---

### 12. `AshMoTV H3 SA Add-on: Animated Reference`
**What it does:** Lets you feed a **video clip** into `style_image` so moving textures (boiling hand-drawn ink, stop-motion paper grain, flickering neon) transfer frame-by-frame.

* **`animated_ref_mode`:** `cycle` (loop), `pingpong` (forward then backward), `stretch` (match clip length to output), or `jitter` (random stop-motion pick without repeats).
* **`animated_ref_speed` (default `1.0`):** Playback speed through the style clip (`0.5` = half speed, `2.0` = double speed).
* **`animated_ref_offset` (default `0`):** Which frame of the style clip to start on.
* **`max_ref_frames` (default `16`):** Caps how many style frames are encoded to keep VRAM safe.

---

### 13. `AshMoTV H3 SA Add-on: Anti-Reference`
**What it does:** Pushes the render *away* from an unwanted look (for example, feed a live-action photo frame as `anti_style_image` to push photorealism out of a stylized render).

* **`anti_style_image`:** The look you want to avoid.
* **`anti_ref_strength` (default `0.60`):** How hard to repel it (`0.4–0.8` is a good range).
* **`anti_ref_mode`:** `single_pass_fast` (~2% extra time, works in `fixed` mode) or `two_pass_cfg` (full negative pass, slower).
* **`anti_ref_end_percent` (default `0.70`):** Stops repelling after 70% of steps so final details stay clean.
* **`anti_style_prompt` (optional):** Optional conditioning for the anti-reference.

---

## Part 3: Advanced Overrides (`AshMoTV-H3-StyleSuite/advanced-overrides`)

### 14. `AshMoTV H3 SA Add-on: V2V / I2I Restyle`
**What it does:** Controls how long H3 holds onto your source `<Video 1>` or `<Picture 1>` before letting the new art style take over completely.

* **`ref_video_end_percent` (default `0.40`):** When H3 stops looking at the source video/image (`1.0` = never stop; `0.30–0.40` = lock motion/layout early, then repaint freely).
* **`ref_video_fade` (default `0.10`):** Smoothly fades out the source reference over this span before cutting it off.
* **`ref_video_blocks` (default `"0-999"`):** Which layers release the source (`"20-49"` keeps early structure locked for relighting).
* **`preserve_motion` / `preserve_motion_end` (default `0.60` -> `0.20`):** Protects frame-to-frame motion from getting stiffened by the style image (`0.0` for still images).
* **`cut_ref_images`:** Turn `True` for H3-Image I2I restyling; leave `False` for V2V.
* **`cut_ref_video_vision` (default `True`):** Also cuts `<Video 1>`'s vision tokens at `ref_video_end_percent` (essential for turning photoreal people into 2D/craft; set `False` for relighting).

---

### 15. `AshMoTV H3 SA Add-on: Output AdaIN & Colour`
**What it does:** Matches the overall contrast, ink/paint density (`output_adain`), and color palette (`color_calibration`) to your style image.

* **`output_adain` (default `0.30`):** Matches feature contrast/density (`0.20–0.35` is ideal).
* **`output_adain_schedule`:** `late` (best for video), `triangle` (best for 6-step H3-Image), or `constant`.
* **`output_adain_scope`:** `spatial_only` (preserves video motion), `whole_clip` (best for still images), or `per_frame`.
* **`output_adain_blocks` (default `"40-49"`):** Late texture/color layers where AdaIN runs.
* **`output_adain_mode`:** `full` (color + contrast), `mean_only` (palette shift without contrast boost), or `gated` (strongest style channels only).
* **`color_calibration` / `color_calibration_schedule`:** Direct latent color matching (`0.15–0.30`; use `triangle` on H3-Image, `late` on video).
* **`preserve_luma` (default `0.0`):** Set to `0.50–0.70` so dark or moody style references don't crush faces black or darken daylight scenes.

---

### 16. `AshMoTV H3 SA Add-on: Anti-Leak`
**What it does:** Extra stream-level tools to stop objects or backgrounds from copying over from your style image.

* **`v_shuffle` / `v_shuffle_end` (default `0.0` / `0.6`):** Randomly shuffles style texture patches (`0.30–0.35` is great for felt/clay/embroidery so fabric texture transfers without copying shapes).
* **`ref_temp_start` / `ref_temp_end` (default `1.0` / `1.0`):** Above `1.0` (e.g., `1.25 -> 1.05`) softens sharp hot-spots so the model blends broader texture.
* **`subject_mask` / `mask_mode` / `subject_mask_bias`:** Ignores masked regions of your style image (`keep_masked_only` for RMBG/BiRefNet foreground masks; `hide_masked` to hide white regions).

---

### 17. `AshMoTV H3 ST Add-on: Subject Removal`
**What it does:** Cleans unwanted subject identity directly out of the `<Picture 1>` tokens inside `positive`.

* **`svd_keep_rank` / `svd_tail_decay`:** Keeps the main global style directions and fades out fine subject details (`0` = off).
* **`vision_mean_mix`:** Blends every patch toward the image average (`0.2–0.4` blurs out recognizable objects while keeping palette/texture).
* **`drop_subject_text` / `drop_subject_strength`:** Type words to erase from the style tokens (e.g., `"woman, face, hat"`).
* **`subject_mask` / `subject_mask_strength`:** Replaces masked subject patches with the average of the unmasked style area.

---

### 18. `AshMoTV H3 SA Add-on: Extra Styles`
**What it does:** Blends up to 3 style images together in `fixed` share mode.

* **`style_weight_1` / `style_image_2` / `style_weight_2` / `style_image_3` / `style_weight_3`:** Relative weights for each style reference (e.g., `1.0` watercolor + `0.5` gold leaf).

---

### 19. `AshMoTV H3 SA Add-on: Schedules`
**What it does:** Lets you draw custom step-by-step curves for style strength (`ref_share_points`, e.g. `"0:0.15, 0.5:0.30, 1:0.20"`), `ref_share_curve` (float list from KJNodes Spline Editor), `nope_scale_points`, or `time_scale_points`.

---

## Part 4: Tools (`AshMoTV-H3-StyleSuite/tools`)

### 20. `AshMoTV H3 Frame Hold (Animate on 2s/3s)`
**What it does:** Steps a smooth 24 fps source video into classic animation/stop-motion cadence (`hold_every = 2` for 12 fps feel, `3` for 8 fps feel) while keeping the exact frame count so audio stays 100% in sync.

* **`images` / `hold_every` (default `2`) / `start_offset` (default `0`).**

---

### 21. `AshMoTV H3 Style Swatch`
**What it does:** Turns a style image into a seamless quilted texture swatch (avoiding any masked subject) so you can transfer pure material with zero subject shapes.

* **`style_image` / `subject_mask` (optional):** Source image and optional area to avoid.
* **`patch_size` (default `128`) / `overlap_ratio` (default `0.25`) / `feather` (default `3`):** Tile size and seam blending.
* **`out_width` / `out_height` (`0` = match input) / `randomness` / `allow_flip` / `avoid_reassembly` / `seed`:** Controls variety and prevents adjacent patches from re-stitching the original subject.

---

### 22. `AshMoTV H3 Head Probe`
**What it does:** Offline calibration tool that measures which attention heads carry style vs. subject on a folder of `<style>/<subject>.png` images (supports both H3-Video and H3-Image) and saves a `.json` profile into `profiles/` for `Head Profile`.

* **`model` / `vae` / `clip` / `dataset_dir` / `profile_name` / `probe_side` / `probe_fit` / `token_side` / `stream_sigmas` / `pic_sigma` / `seed`.**

---

## Part 5: Experimental (`AshMoTV-H3-StyleSuite/experimental`)

*(Most users never need these—they are research/diagnostic add-ons for specialized edge cases.)*

### 23. `AshMoTV H3 SA Add-on: NVQG (Experimental)`
Runs an extra "intentional leak" pass until `nvqg_end_percent` and pushes away from it to cancel stubborn subject leakage (`nvqg` strength, `nvqg_leak` mode, `nvqg_share`, `nvqg_high_scale`, `nvqg_nope_scale`). Adds 1 extra pass per active step.

### 24. `AshMoTV H3 SA Add-on: StyleComposer Texture (Experimental)`
Alternative texture-transfer route using Key-only AdaIN (`key_adain`) and capped joint attention (`cap_early / mid / late`, `mid_from`, `late_from`, `share_source`, `hot_ratio`, `hot_floor`).

### 25. `AshMoTV H3 SA Add-on: Ref Inversion (Experimental)`
Inverts the style image along the model's flow trajectory (`fireflow`, `euler`, `rf_gamma`, etc.) instead of adding plain Gaussian noise (`inversion_gamma`, `inversion_steps`). Slower on first step; only use with `ref_sigma_scale > 0`.

### 26. `AshMoTV H3 SA Add-on: Picture Token Gate (Experimental)`
Coarse block-level switch that hides `<Picture 1>` tokens outside `picture_token_blocks` / `picture_token_text_blocks` until `picture_gate_end_percent` (`picture_gate_bias`). Superseded for most use cases by per-head `Head Profile`.

### 27. `AshMoTV H3 SA Add-on: Velocity Guidance (Experimental)`
Runs an extra unstyled pass and filters the difference using orthogonal projection (`ortho_strength`, `ortho_mode`, `ortho_end_percent`) and 2D frequency bands (`band_mid_start`, `band_low_gain`, `band_high_gain`, `band_end_percent`, `band_low_cut`, `band_high_cut`, `vel_guidance_strip_picture`) to protect layout.

### 28. `AshMoTV H3 ST Add-on: Style Delta Boost (Experimental)`
Amplifies the difference between `probe_text` encoded with the style image vs. without it (`style_delta_boost`, default `2.5`).
