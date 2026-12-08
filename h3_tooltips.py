"""Plain-language tooltips for every AshMoTV-H3-StyleSuite input and output.

TIPS is keyed by input name. "NodeId:name" overrides it for one node. apply_tips() fills them into a schema.
"""

TIPS = {
    # --- shared inputs -------------------------------------------------------------------------------
    "addons": "Optional. Plug add-on nodes in here to switch on extra features. Add-ons can be chained one after another.",
    "model": "The MiniMax H3 video or image model to patch.",
    "vae": "The MiniMax H3 video or image VAE (match the model). Used to turn the style image or clip into latents.",
    "clip": "The MiniMax H3 text encoder (Qwen3-VL-32B, which also reads pictures).",
    "style_image": "The style image whose look, material, or craft you want to transfer. Multi-frame batches use frame 0 unless the Animated Reference add-on is connected.",
    "style_prompt": "Connect the style_prompt output of a Style Tokens node. Lets the style stream read its own picture "
                    "tokens for a cleaner style. Optional.",
    "width": "Width the style image is resized to before the model reads it. Leave width and height at 0 to use the "
             "image's own size, or match your video size.",
    "height": "Height the style image is resized to. Leave width and height at 0 to use the image's own size.",
    "fit": "How the style image is fitted to width x height. crop: fill and cut off edges. stretch: squash to fit. "
           "keep aspect: keep aspect ratio and match overall pixel area.",
    "debug": "Print extra diagnostic information to the console while running (reference attention share per block, etc.).",

    # --- Auto Style Director (3-Control Planner) ---------------------------------------------------
    "task": "Pick your workflow goal (V2V Full Restyle, T2V, VFX Masked Reskin, Relight, Stop-Motion, or H3-Image). "
            "Automatically sets prompt phrasing, Style Tokens routing, and source-cut behavior.",
    "style_strength": "Master style dial (0 = subtle hint, 0.65 = balanced default, 1.0 = heavy transfer). "
                      "Coordinates ref_share, Output AdaIN, and Colour Calibration automatically.",
    "source_lock": "Master source-fidelity dial for V2V / I2I (0 = free re-imagination, 0.60 = balanced default, "
                   "1.0 = tight silhouette & motion lock). Coordinates ref_video_end_percent, structural block lock, "
                   "preserve_motion, and start_percent automatically.",
    "style_type": "Visual regime selector. auto (VLM): lets the connected VLM (Qwen3-VL-4B) classify any medium "
                  "zero-shot (falls back cleanly to 2d_art if no VLM is wired). Pick linework (ink, woodcut, sketch, "
                  "pixel art), 2d_art (paint, vector, comic), 3d_craft (embroidery, felt, crochet, clay, wood, ceramic, "
                  "sculpts), or photo_grade (cinematic lighting/colour grade) manually anytime as an override.",
    "attention_mode": "Select the cross-image attention engine. auto (best per style): uses StyleID++ PDR on crisp "
                      "linework, typography, vectors, and craft photos, and faster Untwisting RoPE on painterly washes "
                      "and relighting. pdr (StyleID++): always uses PDR. untwisting_rope: always uses Untwisting RoPE "
                      "with archetype-tuned RoPE bands and reference noise.",
    "source_video": "Optional source video (V2V) or source photo (H3-Image I2I). Analyzed automatically for aspect ratio, "
                    "H3 frame length, motion speed, green-screen/flat background, and dark silhouettes.",
    "style_mask": "Optional mask for style_image (e.g. from RMBG/BiRefNet). Controlled by style_mask_mode "
                  "(default keeps only the masked figurine and hides cluttered backgrounds).",
    "style_mask_mode": "keep_masked_only: standard RMBG/BiRefNet mask (1 = keep figurine, 0 = hide background). "
                       "hide_masked: inverted mask (1 = hide region, 0 = keep).",
    "mask_mode": "hide_masked: 1.0 hides the masked region (legacy default). "
                 "keep_masked_only: 1.0 keeps only the masked figurine and hides the background (direct RMBG/BiRefNet wire).",
    "auto_prep_style": "Unconditionally Lanczos-caps oversized style images (>768px) to match H3's 8x VAE texture scale, "
                       "and zoom-crops tiny dense typography/linework when flagged.",
    "auto_bg_mask": "Automatically generates a background-exclusion mask when a 3D craft figurine sits on a cluttered "
                    "bokeh/table background (ignored if style_mask is wired manually).",

    # --- Shared Attention core ---------------------------------------------------------------------
    "ref_share_start": "How strongly the video copies the style stream at the start of sampling. 0 = off, 1 = only style. "
                       "0.20 is the r157 baseline. Too high turns the video into flat texture.",
    "ref_share_end": "How strongly the video copies the style stream at the end of sampling. Moves smoothly from start to "
                     "end. 0.25 is the r157 baseline.",
    "high_scale_start": "Fine-position RoPE band of the style keys at the start. 0 = layout ignored (prevents copying "
                        "characters/poses). Raise toward 1.0 only when using Content-Head Identity Lock.",
    "high_scale_end": "Fine-position RoPE band at the end of sampling. A small value (0.1) helps crisp fine detail.",
    "low_scale_start": "Coarse RoPE band (broad texture, brushwork, paper grain, lighting) at the start. 1.4 baseline.",
    "low_scale_end": "Coarse RoPE band at the end of sampling. 1.6 baseline.",
    "ref_sigma_scale": "Noise level on the style stream relative to the video (0 = clean, 1 = same noise). 0.75 lets "
                       "details read as texture rather than solid copied objects.",
    "start_percent": "When the Shared Attention style stream begins (0 = first step, 1 = last). Editing this slider away "
                     "from 0.05 overrides Auto Style Director. Note: Style Tokens in `positive` use `style_start` separately.",
    "end_percent": "When the style stream stops applying. 1.0 = active until the final step (video default). "
                   "For 6-step MiniMax-H3-Image, set 0.65 so steps 5-6 run natively without 16x16 ViT VAE grid noise.",
    "share_mode": "fixed: blend by ref_share (recommended; required by Head Profile, Extra Styles, and fast Anti-Ref). "
                  "bias: one joint softmax nudged by ref_bias.",
    "ref_bias": "Only for bias mode and StyleComposer. Raises (positive) or lowers (negative) how much the video attends "
                "to the style keys. Ignored in plain fixed mode.",
    "guidance": "Above 1.0 runs a second pass without the style stream and pushes away from it (2x render time). 1.0 = off.",
    "beta": "Shape of the ramp from fine-position (high_scale) to coarse texture (low_scale). 2.5 baseline.",
    "time_scale": "Temporal RoPE key scale on the style stream. 1.0 = normal.",
    "nope_scale": "Position-free (NoPE) key scale on the style stream. Higher gives stronger global look without spatial lock.",
    "time_mode": "every_frame: every video frame reads the style equally. first_frame: anchors style to frame 0 only.",
    "ref_seed": "Random seed for style noise, V-shuffle, and animated-reference jitter.",
    "blocks": "Which DiT blocks read the style stream, e.g. '0-999' (all 50 blocks) or '15-49'.",
    "apply_to": "cond_and_uncond: apply style on both positive and negative passes (recommended). cond_only: positive only.",

    # --- StyleID++ (PDR + ACR) add-on --------------------------------------------------------------
    "pdr_no_rope": "Position-Decoupled Retrieval (StyleID++): computes cross-image content-query to style-key matching "
                   "using pre-RoPE normalized Q/K while keeping full native RoPE on within-video attention. Eliminates "
                   "top/bottom & left/right coordinate leakage at zero speed cost and keeps all 128 head dims active for fine ink (fixed mode).",
    "acr_enabled": "Affinity-Coherent Refinement (StyleID++): uses each frame's native content self-attention graph to "
                   "coordinate style-key retrieval across structurally related tokens, preventing blotchy patches and broken strokes.",
    "acr_kappa_q": "Number of strongest content self-attention neighbors (N_i) whose dominant style peak is shared with query i. "
                   "16-32 works well for H3's ~400-800 spatial tokens/frame (raise toward 64-128 for high-res H3-Image).",
    "acr_kappa_s": "Number of query i's own top-scoring style candidates (T_i) retained in the sparse ACR softmax (32 default).",
    "acr_lambda_self": "Dimensionless logit bonus (in units of row logit std) on query i's own top style keys T_i. "
                       "Preserves confident local matches (paper FLUX default: 0.20).",
    "acr_lambda_aff": "Dimensionless logit bonus (in units of row logit std) on style keys proposed by content neighbors. "
                      "Encourages coherent brushstrokes across related surfaces (paper FLUX default: 0.20).",
    "acr_blocks": "DiT blocks running ACR (e.g. '18-45' for mid-late form & texture blocks). Restricting blocks keeps runtime fast.",
    "acr_end_percent": "Stop ACR after this fraction of denoising steps (1.0 = active through final step).",
    "acr_temporal_neighbors": "Video extension of ACR: also adds the dominant style peak of the same spatial position in "
                              "adjacent frames (t-1, t+1) to the affinity support when they share the same reference frame.",
    "acr_head_chunk": "Heads processed per ACR chunk (8 = ~4-16 MB peak scratch VRAM on 56-head H3; raise on 24GB+ GPUs if desired).",

    # --- V2V / I2I Restyle add-on ------------------------------------------------------------------
    "preserve_motion": "Keeps source video motion while blending style. 0 = plain blend; 1 = style acts only on the "
                       "time-averaged static base while keeping every frame-to-frame change at 100%.",
    "preserve_motion_end": "Optional end value for preserve_motion. -1 = stay constant; 0..1 = ramp smoothly across steps "
                           "(e.g. 0.6 -> 0.2 locks motion early and lets late steps paint cleanly).",
    "ref_video_end_percent": "When the generated video/image stops looking at the source <Video 1> / <Picture 1>. "
                             "1.0 = never cut (keeps photo look). 0.35-0.45 locks layout & motion early, then frees "
                             "H3 to render 100% in the target art medium.",
    "ref_video_fade": "Width of the smooth fade-out before ref_video_end_percent (e.g. 0.10). 0 = hard cut.",
    "ref_video_blocks": "Which blocks release the source reference after ref_video_end_percent. '0-999' = all blocks.",
    "cut_ref_video_vision": "Also cut <Video 1> / <Picture 1> Qwen3-VL vision tokens in positive at ref_video_end_percent (while keeping style picture tokens untouched). Critical for turning photoreal people & foreground objects into 2D/craft styles.",
    "cut_ref_images": "Also cut single-frame <Picture 1> source references (enabled automatically on H3-Image I2I). "
                      "Leave off for V2V when you want an extra character ref_image kept intact.",

    # --- Target Mask (VFX) add-on ------------------------------------------------------------------
    "target_mask": "Single-frame or per-frame video mask (1.0 = apply style/material here, 0.0 = skip style and keep conditioned on <Video 1>). "
                   "Maps onto H3's packed (T, H, W) tokens. Note: H3 still redraws the whole frame; composite in post for pixel-exact footage.",
    "invert": "Flip the target mask (apply style outside the mask instead of inside).",
    "feather": "Soft edge feathering in token space (0 = crisp mask edge, 0.05-0.15 = gentle blend).",
    "outside_scale": "Residual style weight outside the mask (0.0 = zero style applied outside mask, 0.1 = subtle bounce).",
    "lock_bg": "When ref_video_end_percent < 1.0, cut <Video 1> ONLY inside the mask so unmasked regions keep attending "
               "to <Video 1> through the end of sampling (unstyled re-synthesis; composite over source in post for pixel-exact background).",

    # --- Animated Reference add-on -----------------------------------------------------------------
    "animated_ref_mode": "How multi-frame style clips map onto target frames. cycle: loop 0..N-1. pingpong: bounce back "
                         "and forth. stretch: map clip start-to-end across output length. jitter: stop-motion random pick.",
    "animated_ref_speed": "Playback speed multiplier through the reference frames (0.5 = half speed, 2.0 = double speed).",
    "animated_ref_offset": "Starting frame offset into the encoded reference clip.",
    "max_ref_frames": "Maximum frames of a multi-frame style clip to VAE-encode (keeps VRAM bounded; 8-16 is plenty for "
                      "stop-motion paper grain, boiling ink, or flickering light).",

    # --- Anti-Reference add-on ---------------------------------------------------------------------
    "anti_style_image": "A style/look reference to REPEL AWAY FROM (e.g. a clean live-action frame, plastic CGI, or "
                        "flat digital look you want to push out of the render).",
    "anti_ref_strength": "How strongly to push away from anti_style_image. Start around 0.4-0.8.",
    "anti_ref_mode": "single_pass_fast: norm-safe repulsion inside Shared Attention (~2% overhead, fixed share mode). "
                     "two_pass_cfg: full negative CFG pass (slower, works in both fixed and bias modes).",
    "anti_ref_end_percent": "Stop anti-reference repulsion after this fraction of steps (0.6-0.75 keeps late detail clean).",
    "anti_style_prompt": "Optional conditioning for the anti-reference stream.",

    # --- Output AdaIN & Colour add-on --------------------------------------------------------------
    "output_adain": "Matches attention-output feature statistics to the style stream (stronger palette, contrast, and "
                    "ink/paint density). 0 = off; 0.2-0.4 recommended.",
    "output_adain_schedule": "When Output AdaIN ramps in. late (last half of steps) protects layout; triangle peaks mid-run; "
                             "constant applies at all steps.",
    "output_adain_scope": "spatial_only preserves frame-to-frame motion (recommended for video). whole_clip adjusts all "
                          "frames together. per_frame normalizes each frame independently.",
    "output_adain_blocks": "Which blocks apply Output AdaIN, e.g. '40-49' (late texture/colour layers).",
    "output_adain_mode": "full: matches mean and contrast. mean_only: shifts tone/palette without boosting contrast. "
                         "gated: focuses on the highest-variance style channels.",
    "color_calibration": "Matches output latent colour statistics directly to the style image latent. 0 = off; 0.2-0.4.",
    "color_calibration_schedule": "When latent colour calibration ramps in (late is safest).",
    "preserve_luma": "Preserves original brightness/exposure balance during Output AdaIN and Colour Calibration so dark "
                     "or high-contrast prints do not crush faces black or darken daylight scenes. 0 = off, 0.5-0.8 recommended.",

    # --- Head Profile add-on -----------------------------------------------------------------------
    "polarity": "style: keeps style/texture heads open and drops subject-carrying heads (default for style transfer). "
                "content: flips polarity to keep subject/prop identity heads active and drop style/lighting heads "
                "(zero-training Identity / Prop Lock).",
    "head_profile": "Saved per-(block, head) purity profile from profiles/. 'h3_probe_avg.json' is bundled.",
    "head_profile_path": "Optional full path overriding head_profile (wire Head Probe's profile_path directly).",
    "head_pic_gate_mode": "How <Picture 1> vision tokens are gated per head. content_heads: hard slice on non-selected "
                          "heads (fast O(N) FlashAttention). soft_bias: smooth sigmoid blend. off: no per-head gate.",
    "head_pic_keep_frac": "Fraction of heads kept open to read <Picture 1> tokens (0.60 = top 60% style heads in style mode, "
                          "or top 60% subject heads in content mode).",
    "head_pic_gate_text": "Also apply the per-head <Picture 1> gate when prompt text tokens attend to the picture.",
    "head_stream_mode": "Per-head weighting on Shared Attention's ref_share. off: uniform across heads. positive_only: "
                        "scales positive-purity heads only. hard_top_k: keeps top fraction. soft: smooth sigmoid.",
    "head_stream_strength": "Blend from uniform (0) to full per-head weighting (1).",
    "head_stream_keep_frac": "Fraction of heads kept active in soft / hard_top_k stream modes.",
    "head_stream_preserve_share": "Rescale active heads so average ref_share stays constant across the block.",
    "head_stream_max_mult": "Maximum multiplier on any single head when preserve_share is enabled.",
    "head_max_share": "Hard ceiling on any single head's ref_share.",

    # --- Extra Styles, Anti-Leak, Schedules --------------------------------------------------------
    "style_weight_1": "Weight of the main style_image relative to style_image_2 and style_image_3.",
    "style_image_2": "Optional second style reference blended in fixed share mode.",
    "style_weight_2": "Weight of style_image_2.",
    "style_image_3": "Optional third style reference blended in fixed share mode.",
    "style_weight_3": "Weight of style_image_3.",
    "ref_share_curve": "Optional float list (e.g. from KJNodes Spline Editor) overriding ref_share_start/end.",
    "ref_share_points": "Piecewise 'progress:share' curve, e.g. '0:0.15, 0.5:0.30, 1:0.25'.",
    "nope_scale_points": "Piecewise 'progress:nope_scale' curve.",
    "time_scale_points": "Piecewise 'progress:time_scale' curve.",
    "v_shuffle": "SuRe V-shuffle: randomly mixes value tokens across spatial positions to break copied silhouettes (0 = off).",
    "v_shuffle_end": "Progress where V-shuffle fades out to 0.",
    "ref_temp_start": "Attention temperature on style keys at start (> 1 softens sharp copying hot-spots).",
    "ref_temp_end": "Attention temperature on style keys at end.",
    "subject_mask": "Mask marking a subject in style_image to ignore (1.0 = hide subject, 0.0 = clean style region).",
    "subject_mask_bias": "Attention logit penalty on masked style patches (-10000 = completely hidden).",

    # --- Experimental SA add-ons -------------------------------------------------------------------
    "ref_inversion": "RF-invert the style image instead of adding plain Gaussian noise (requires ref_sigma_scale > 0).",
    "inversion_gamma": "Balance between model velocity (1.0) and straight-line prior velocity (0.0) during inversion.",
    "inversion_steps": "Inversion steps (0 = match sampler step count).",
    "nvqg": "StyleKeeper negative guidance strength (0 = off; adds 1 extra pass per active step).",
    "nvqg_leak": "Leak pass strategy: freq_contrast, head_contrast (needs Head Profile), high_share, or query_swap.",
    "nvqg_share": "ref_share used during the high_share leak pass.",
    "nvqg_end_percent": "Stop NVQG after this fraction of sampling steps.",
    "nvqg_high_scale": "Fine-position RoPE scale during freq_contrast / head_contrast leak pass.",
    "nvqg_nope_scale": "NoPE scale during freq_contrast / head_contrast leak pass.",
    "picture_token_blocks": "Blocks where video tokens may read style <Picture> tokens (e.g. '0-999' or '30-49').",
    "picture_token_text_blocks": "Blocks where prompt text tokens may read style <Picture> tokens.",
    "picture_gate_end_percent": "Progress where the picture-token gate turns off.",
    "picture_gate_bias": "Logit penalty applied to gated picture tokens (-10000 = hidden).",
    "ortho_strength": "Score-orthogonal projection strength removing layout-erasing style velocity (0 = off).",
    "ortho_mode": "anti_only: remove only negative layout-erasing component. full_ortho: remove entire parallel component.",
    "ortho_end_percent": "Fade orthogonal projection out by this progress.",
    "band_mid_start": "2D FFT gain on mid-frequency structure bands at step 0 (ramps smoothly to 1.0).",
    "band_low_gain": "2D FFT gain on low-frequency palette/tone band.",
    "band_high_gain": "2D FFT gain on high-frequency grain/linework band.",
    "band_end_percent": "Progress where 2D band-pass filtering fades back to 1.0.",
    "band_low_cut": "Radial frequency cutoff separating low (palette) from mid (shapes).",
    "band_high_cut": "Radial frequency cutoff separating mid (shapes) from high (linework/grain).",
    "vel_guidance_strip_picture": "Strip style <Picture> tokens during the plain baseline pass of Velocity Guidance.",
    "key_adain": "StyleComposer K-only alignment strength (0 = untouched, 1 = full alignment before RoPE).",
    "cap_early": "Maximum reference attention share during early steps.",
    "cap_mid": "Maximum reference attention share during mid steps.",
    "cap_late": "Maximum reference attention share during late steps (1.0 = uncapped).",
    "mid_from": "Progress where cap_mid begins.",
    "late_from": "Progress where cap_late begins.",
    "share_source": "joint (paper): use capped joint softmax share. fixed, cut hot-spots: damp tokens pulling too hard.",
    "hot_ratio": "Hot-spot threshold relative to frame average.",
    "hot_floor": "Minimum share fraction kept on hot-spot tokens.",

    # --- Style Tokens & ST add-ons -----------------------------------------------------------------
    "positive": "Your main prompt conditioning (from CLIPTextEncode, MiniMaxH3ReferenceToVideo, or MiniMaxH3ImageConditioning).",
    "merge": "What to merge into positive: 'image tokens' (richest look), 'probe text' (image-conditioned text, zero picture "
             "tokens — best for V2V), 'image tokens + probe text' (strongest for T2V/T2I), or 'none' (style_prompt only).",
    "placement": "Place style tokens 'before prompt' (default for T2V/T2I) or 'after prompt' (best for V2V so <Video 1> comes first).",
    "token_side": "Longest side of the style image fed to Qwen3-VL (multiple of 32; 448 is the sweet spot).",
    "probe_text": "Style description encoded with the style image when merge includes 'probe text'. Automatically "
                  "overridden when the Auto Caption (VLM) add-on is connected.",
    "style_start": "Delay Style Tokens in `positive` until this fraction of sampling steps (0 = active from step 1). "
                   "Raise this together with Shared Attention's start_percent if you want early steps 100% unstyled.",
    "scramble": "Tile-scramble patch size before Qwen3-VL encoding (0 = off). Prefer AshMoTV H3 Style Swatch for seamless quilting.",
    "drop_sink": "Drop the redundant causal sink token when concatenating conditionings (keep True).",
    "svd_keep_rank": "CleanStyle SVD: keep top-K singular components of vision tokens intact; decay higher ranks (0 = off).",
    "svd_tail_decay": "Exponential decay rate on singular values above svd_keep_rank.",
    "vision_mean_mix": "Blend each vision patch token toward the image-wide mean token (breaks spatial layout).",
    "drop_subject_text": "Comma-separated subject words to project out of style vision tokens (e.g. 'woman, face, dress').",
    "drop_subject_strength": "Projection strength for drop_subject_text.",
    "subject_mask_strength": "How strongly masked subject vision tokens are replaced by the unmasked style mean.",
    "style_delta_boost": "Contrastive boost on text tokens' visual shift (with_image - without_image).",

    # --- Auto Caption (VLM) ------------------------------------------------------------------------
    "vlm_clip": "Small VLM loaded via ComfyUI's built-in CLIPLoader (e.g. Qwen3-VL-4B with type='krea2'). Unloaded right after.",
    "caption_focus": "Controls what the VLM extracts: 'art style & medium' (zero anatomy), 'style + character design language' "
                     "(captures 2D/3D/infographic figure proportions), 'surface material only' (VFX reskin), "
                     "'lighting & colour grade' (relighting), 'animation & craft physics' (stop-motion/cut-paper), or 'custom'.",
    "apply_mask": "Hide pixels marked in subject_mask before the VLM sees the image.",
    "instruction": "Custom VLM prompt (used ONLY when caption_focus is set to 'custom').",
    "merge_mode": "Overrides Style Tokens' merge mode: 'auto (image + probe)' (T2V/T2I), 'probe text (image-conditioned)' (V2V), "
                  "'pure text (Route A, zero bleed)', or 'keep node merge'.",
    "multi_frame": "When style_image is a video batch, sample up to 4 frames into a 2x2 contact sheet so the VLM reads "
                   "temporal craft and animation feel.",
    "max_side": "Max resolution sent to the VLM (512 is fast and sharp).",
    "max_length": "Maximum generated caption tokens.",
    "do_sample": "False = deterministic greedy decoding (recommended).",
    "repetition_penalty": "Penalizes repeat loops (1.1 recommended).",
    "thinking": "Keep False for fast direct descriptions without <think> reasoning tokens.",
    "unload_after": "Immediately unload the VLM from VRAM after captioning so H3's 32B/DiT get full memory.",

    # --- Prompt Builder ----------------------------------------------------------------------------
    "mode": "Workflow prompt template: chooses the exact H3 phrasing for V2V Restyle, VFX Material Reskin, Relight, "
            "Stop-Motion Craft, T2V, H3-Image T2I/I2I, or Content-Head Identity Lock.",
    "scene_or_subject": "What the prompt targets: e.g. 'the jacket' (VFX reskin), 'the dancer' (V2V), or your full scene "
                        "description (T2V / T2I / Identity Lock).",
    "extra_instructions": "Optional extra direction appended at the end (camera angle, mood, constraints).",
    "style_caption": "Optional: wire Auto Caption (VLM)'s `caption` string here if you also want it echoed in the main prompt.",
    "enforce_no_photo": "Append anti-photoreal wording so H3 commits fully to the stylized craft/medium.",

    # --- Inspector, Head Probe, Swatch, Frame Hold -------------------------------------------------
    "inspect": "Connect Style Tokens' inspect output here.",
    "subject_words": "Comma-separated words to visualize on the patch heatmap (empty = reuse drop_subject_text).",
    "dataset_dir": "Folder containing a factorial <style>/<subject>.png grid (at least 2x2, 3x3+ recommended).",
    "profile_name": "Filename saved inside profiles/ (e.g. 'h3_probe_custom.json').",
    "probe_side": "Square side length used when probing the DiT.",
    "probe_fit": "How probe images are fitted to probe_side.",
    "stream_sigmas": "Comma-separated noise levels averaged for stream purity (e.g. '0.001, 0.75').",
    "pic_sigma": "Noise level used when probing <Picture 1> cross-attention purity.",
    "seed": "Random seed.",
    "patch_size": "Quilted patch side in pixels.",
    "overlap_ratio": "Overlap fraction between quilted patches (0.25 default).",
    "out_width": "Output swatch width (0 = same as input).",
    "out_height": "Output swatch height (0 = same as input).",
    "randomness": "Candidate tolerance above best seam match (0.25 gives natural variety without seams).",
    "allow_flip": "Allow horizontally flipped patches in the swatch pool.",
    "avoid_reassembly": "Block adjacent source neighbors from re-stitching the original subject back together.",
    "feather": "Soft feathering width in pixels (Style Swatch) or token-space fraction (Target Mask).",
    "images": "Input video frames [B, H, W, 3] to step into stop-motion / animate-on-2s cadence.",
    "hold_every": "Repeat each sampled frame N times while preserving exact total clip length & audio sync "
                  "(2 = animate on 2s / 12 fps feel, 3 = animate on 3s / 8 fps stop-motion feel).",
    "start_offset": "Starting frame index before stepping.",
}

OUT_TIPS = {
    "sa_addons": "Auto-configured Shared Attention add-on bundle. Wire directly into AshMoTV H3 Shared Attention (Simple)'s addons input.",
    "st_addons": "Auto-configured Style Tokens add-on bundle. Wire directly into AshMoTV H3 Style Tokens (Simple)'s addons input.",
    "style_image": "Prepared style image (zoom-cropped for tiny typography/linework, or original unchanged). Wire to Shared Attention & Style Tokens.",
    "width": "Source-matched output width (divisible by 32). Wire into MiniMaxH3ReferenceToVideo / MiniMaxH3ImageConditioning.",
    "height": "Source-matched output height (divisible by 32). Wire into MiniMaxH3ReferenceToVideo / MiniMaxH3ImageConditioning.",
    "length": "Source-matched H3-optimal frame count (17k + 5). Wire into MiniMaxH3ReferenceToVideo.",
    "plan_report": "Plain-English summary of detected style archetype, source video traits, and auto-chosen settings (wire to PreviewAny).",
    "addons": "Connect to the addons input of Shared Attention, Style Tokens, or another add-on.",
    "MODEL": "The patched MiniMax H3 model. Connect to your sampler or guider.",
    "positive": "Your prompt with style conditioning applied. Connect to your guider's positive input.",
    "style_prompt": "The standalone style conditioning. Connect to Shared Attention's style_prompt input.",
    "inspect": "Connect to AshMoTV H3 Style Tokens Inspector to visualize token edits.",
    "panel": "Diagnostic patch-grid image.",
    "report": "Text summary.",
    "profile_path": "Path of the saved profile JSON. Connect to Head Profile's head_profile_path.",
    "heatmap": "Green (style) vs red (content) per-(block, head) purity heatmap.",
    "swatch": "Seamless quilted style texture.",
    "caption": "Cleaned style/craft caption (connect to PreviewAny or Prompt Builder).",
    "prompt": "Formatted MiniMax H3 prompt string (connect to CLIPTextEncode or MiniMaxH3ReferenceToVideo).",
    "images": "Stepped video frames with original frame count preserved for exact timing/audio sync.",
}


def apply_tips(schema):
    """Fill tooltips into every input and output of a schema."""
    nid = getattr(schema, "node_id", None)
    if nid is None:
        return schema
    for inp in schema.inputs or []:
        tip = TIPS.get(f"{nid}:{inp.id}") or TIPS.get(inp.id)
        if tip:
            inp.tooltip = tip
    for out in schema.outputs or []:
        key = out.display_name or out.id or getattr(out, "io_type", None)
        tip = OUT_TIPS.get(f"{nid}:{key}") or OUT_TIPS.get(key) or OUT_TIPS.get(getattr(out, "io_type", None))
        if tip:
            out.tooltip = tip
    return schema
