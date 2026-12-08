# AshMoTV-H3-StyleSuite — Agent Handoff, Architecture & Troubleshooting Playbook

This document is a technical handoff for any AI agent or developer supporting, debugging, or tuning `AshMoTV-H3-StyleSuite`. It covers the internal architecture, exact execution flow, backward-compatibility aliases, known failure modes, and proven parameter recipes for both **MiniMax H3 Video** and **MiniMax H3 Image**.

---

## 1. System Architecture & Execution Flow

### 1.1 Dual-Channel Style Injection
Style enters MiniMax H3 through two independent pathways that must be diagnosed separately:
1. **Conditioning Channel (`AshMoTV H3 Style Tokens` -> `h3_style_tokens.py` + `__init__.py:run_style_tokens`)**
   * Encodes `style_image` (resized to `token_side`, multiple of 32) through H3's Qwen3-VL-32B CLIP (`clip.tokenize(text, images=...)`).
   * Splits vision tokens (`tag == 0`) from text tokens (`tag == 1`) via `split_presentation()`.
   * Merges into `positive` (`before prompt` or `after prompt`) and records `h3_style_token_span = (start, end)` and `h3_style_cond_len` in conditioning metadata so downstream masks, Subject Removal, and `Head Profile` target **only** the style picture tokens and never touch `<Video 1>` or source `<Picture 1>` vision tokens.
   * **Staging (`style_start`):** If `style_start > 0.0`, `st.stage()` splits `positive` into `[plain_cond (0..style_start), styled_cond (style_start..1.0)]`. Purification/masking runs *before* staging so early plain conditioning is never modified.
   * **Critical Diagnostic Fact:** `AshMoTV H3 Shared Attention`'s `start_percent` **cannot** disable tokens already baked into `positive`. If a user sees style in Step 1 live preview despite raising `start_percent`, `style_start` on `AshMoTV H3 Style Tokens` is still `0.0`.

2. **Attention-Stream Channel (`AshMoTV H3 Shared Attention` -> `h3_shared.py`)**
   * Registers an `APPLY_MODEL` wrapper (`SharedState.apply_model_wrapper`) and per-block `double_block` attention replacements (`SharedBlockPatch`) across H3's 50 DiT blocks (`56` heads × `128` head_dim; `96`-dim RoPE + `32`-dim NoPE).
   * **Capture pass (`mode = "capture"`):** Once per unique `(round(ref_sigma, 6), cond_key)`, runs the style latent `z = (1 - ref_sigma) * x0 + ref_sigma * eps` through the DiT to bank pre-RoPE RMS-normalized `K_ref` and `V_ref` on CPU.
     * *Optimization:* When `output_adain > 0`, `_capture()` runs the extra `_qkv()` + `_sdpa()` + `channel_stats()` pass **only on blocks in `output_adain_blocks`** (e.g., `40-49`), not all 50 blocks.
   * **Injection pass (`mode = "inject"`):** Runs native self-attention (`_native`) and cross-image style attention, then blends in `fixed` mode (`lerp(out, ref_out, alpha)` or motion-preserving `out + alpha * (ref_out - static_base)`) or joint `bias` mode.

### 1.2 Two Cross-Image Attention Engines
* **Untwisting RoPE (`pdr_no_rope = False`, default when StyleID++ is not connected):**
  * Applies target-frame RoPE to `K_ref` and multiplies by `build_scale_vector(head_dim, rot_dim, high, low, beta, time_scale, nope_scale)`.
  * Spatial RoPE pairs follow $\text{scale}(d) = \text{high} + (\text{low} - \text{high}) \cdot d^{\beta}$.
  * `high = 0.0` suppresses high-frequency coordinate lock (prevents layout cloning); `low = 1.4..1.6` restores dot-product contrast on coarse non-position-locked bands.
* **StyleID++ PDR + ACR (`pdr_no_rope = True`, `acr_enabled = True`, `arXiv:2611.33323`):**
  * **PDR (Position-Decoupled Retrieval):** Computes cross-image $Q_{\text{vid}} K_{\text{ref}}^T$ using **pre-RoPE RMS-normalized** tensors while keeping native RoPE on within-video self-attention. Achieves `PEE = 0.0` (zero coordinate leakage) at zero extra speed cost.
  * **ACR (Affinity-Coherent Refinement):** Head-chunked (`acr_head_chunk = 8` for 12 GB VRAM safety) sparse softmax combining each query's top-$\kappa_s$ style keys with the dominant style peaks of its top-$\kappa_q$ content self-attention neighbors (plus adjacent frames $t-1, t+1$ when `acr_temporal_neighbors = True`).
  * **ACR Safety Rule:** Never enable ACR on `3d_craft` (broadcasts isolated buds/buttons across the frame), sparse dark voids (`dark_frac >= 0.45`), pure-white paper (`bright_frac >= 0.80`), or flat/green-screen backgrounds.

### 1.3 VLM-Driven 4-Regime Auto Style Director (`h3_auto_director.py`)
* **Single-Pass VLM Classification (`run_vlm_director_analysis`):** When `vlm_clip` (Qwen3-VL-4B, `type='krea2'`) is connected, one call emits `REGIME` (`linework | 2d_art | 3d_craft | photo_grade`), `CLUTTERED_BG` (`yes | no`), `TINY_DETAIL` (`yes | no`), and `CAPTION`. Without a VLM, falls back conservatively to `2d_art` (only flagging unmistakable dark/white sparse lineart) so woven fabric/embroidery is never misclassified as woodcut.
* **Unconditional Resolution Cap:** `cap_style_resolution()` always Lanczos-caps `prepped_style` to `<= 768px` (divisible by 32) when `auto_prep_style = True`.
* **Continuous `preserve_luma`:** Smoothly tapers from `base_luma` (`0.42–0.55`) at `key_extremeness <= 0.25` down to `0.0` at `key_extremeness >= 0.60`.
* **`soft_keys` Override Mechanism (`__init__.py:resolve_fields`):** Auto Director tags Shared Attention core sliders (`start_percent`, `end_percent`, `ref_share_start/end`, `high/low_scale`, `nope_scale`, `ref_sigma_scale`, `blocks`) as `soft_keys`. If the user leaves a slider at `SA_BASE` default, Auto Director's value applies; if the user edits the slider, the user's value wins and logs `user Shared Attention slider(s) took precedence: ...`.

### 1.4 Backward Compatibility (`__init__.py:LEGACY_NODES`)
* Primary nodes use clean `AshMoTVH3...` node IDs under `AshMoTV-H3-StyleSuite/...`, outputting `ASHMOTV_H3_SA_ADDONS`, `ASHMOTV_H3_ST_ADDONS`, and `ASHMOTV_H3_ST_INSPECT`.
* All 28 legacy `...V026` node IDs remain registered in `LEGACY_NODES` with `category=""` and `is_deprecated=True` (hidden from menus/search by default), preserving positional input order/defaults and legacy output types (`H3_SA_ADDONS_V026`, `H3_ST_ADDONS_V026`, `H3_ST_INSPECT_V026`).
* All inputs accept comma-separated union types (`ASHMOTV_H3_...,H3_..._V026`) so existing workflows and mixed new/legacy node graphs validate and execute identically.

---

## 2. MiniMax-H3-Image vs. H3-Video Critical Differences

| Aspect | MiniMax H3 Video (`ref2va`) | MiniMax H3 Image |
|---|---|---|
| **Sampler & Schedule** | `res_multistep` + `simple`, **20 steps** | **`euler` + `simple`, 6 steps (fixed PDD)** |
| **Latent Shape** | 5D `[B, C, T, H, W]` + Audio stream | Single-stream 5D `[B, 24, 1, H/16, W/16]` with `latent_shapes=[(B, 24, 1, H/16, W/16)]` |
| **VAE Decoder** | Convolutional 3D Video VAE | **24-layer 2D ViT Decoder** (`proj_out` maps each latent cell to a `16×16×3` pixel patch) |
| **6-Step PDD Sigmas** | N/A (20-step flow) | `[1.0, 0.9675, 0.8875, 0.7500, 0.5328, 0.2320, 0.0]` -> `progress = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]` |
| **Required `end_percent`** | `1.0` | **`0.65`** (stops Shared Attention after Step 4 so Steps 5–6 run natively and prevent `16×16` ViT VAE grid stamps) |
| **AdaIN / Colour Schedule** | `late` (last 50% of steps) | **`triangle`** (peaks mid-run during Steps 2–4 while Shared Attention is active) |
| **Head Profile (`h3_probe_avg.json`)** | Required for T2V | **Works directly on H3-Image T2I** (shared 50-block, 56-head backbone); critical to stop `<Picture 1>` subject cloning |

---

## 3. Master Troubleshooting Matrix

### Symptom 1: Repeating `16×16` Pixel Grid / Noisy Stipple on H3-Image
* **Root Cause:** H3-Image's 2D ViT VAE stamps its `16×16` basis pattern whenever the final latent drifts off-manifold on Steps 5–6. Amplified by: (a) `end_percent = 1.0`, (b) `sampler = lcm` (stochastic noise re-injection), (c) `scheduler = beta` (off-grid PDD sigmas), or (d) `color_calibration = 1.0` on `constant`.
* **Fix:**
  1. Set `sampler_name = euler`, `scheduler = simple`, `steps = 6`.
  2. Set **`end_percent = 0.65`** on `AshMoTV H3 Shared Attention` (Simple or Advanced).
  3. Set `ref_sigma_scale = 0.65–0.75` (never `0.0` with `end_percent = 1.0`), `low_scale = 1.4 -> 1.6`.
  4. If using `Output AdaIN & Colour`, use `triangle` schedule, `output_adain = 0.20–0.25`, `color_calibration = 0.15–0.20`, `output_adain_blocks = 40-49`, `preserve_luma = 0.50`.

### Symptom 2: Style Image's Character / Background Clones Into Output (T2V or H3-Image T2I)
* **Root Cause:** Un-gated `<Picture 1>` vision tokens in `positive`, or `start_percent` too low (`0.0–0.05`), or `ref_sigma_scale = 0.0` (which hits H3-Image's native `t = 0.999` image-copy timestep).
* **Fix:**
  1. Connect **`AshMoTV H3 SA Add-on: Head Profile`** (`polarity = style`, `h3_probe_avg.json`, `head_pic_gate_mode = content_heads`, `head_pic_keep_frac = 0.60`). Verify console logs: `per-head <Picture 1> gate ... heads sliced out`.
  2. Wire `style_prompt` from `AshMoTV H3 Style Tokens` into `AshMoTV H3 Shared Attention` (required for `h3_style_token_span` to propagate!).
  3. Raise `start_percent` to `0.10` (H3-Image) or `0.15–0.20` (H3-Video T2V).
  4. If a 3D craft figurine sits on a cluttered bokeh background, wire an RMBG/BiRefNet mask into `style_mask` (`keep_masked_only`) or `Anti-Leak` (`mask_mode = keep_masked_only`), and enable `v_shuffle = 0.30–0.35`.

### Symptom 3: V2V Output Still Looks Photorealistic (Style Refuses to Take Over)
* **Root Cause:** `<Video 1>` latent AND `<Video 1>` Qwen3-VL vision tokens in `positive` overpower the style stream throughout sampling.
* **Fix:**
  1. Ensure `AshMoTV H3 Style Tokens` uses `merge = probe text` and `placement = after prompt`.
  2. On `V2V / I2I Restyle` (or via `source_lock` on Auto Director), set `ref_video_end_percent = 0.30–0.40`, `ref_video_fade = 0.10`, and **`cut_ref_video_vision = True`**.
  3. Ramp `preserve_motion` down over time (`0.60 -> 0.20` or `0.45 -> 0.10` for heavy 2D/craft).
  4. Use `AshMoTV H3 Prompt Builder` with `enforce_no_photo = True`.

### Symptom 4: Realistic Proportions Painted in Style (Want Stylized/Cartoon Anatomy)
* **Root Cause:** `caption_focus = art style & medium` explicitly forbids describing character proportions, and `start_percent > 0` lets Step 1 lock in realistic anatomy.
* **Fix:**
  1. Switch `caption_focus` on `Auto Caption (VLM)` to **`style + character design language`**.
  2. Add a structural cue in the main prompt (e.g., *"exaggerated whimsical storybook cartoon proportions"*).
  3. Lower `start_percent` to `0.0` (keeping `end_percent = 0.65` on H3-Image).

### Symptom 5: `start_percent` Appears Ignored in Live Preview
* **Diagnosis:** Check two things:
  1. Console log: look for `start_percent=...: skipping Shared Attention at early progress ...` and `user Shared Attention slider(s) took precedence`.
  2. Remember `AshMoTV H3 Style Tokens` injects into `positive` at step 0 (`style_start = 0.0`). To make early steps 100% unstyled, set **`style_start`** (under Advanced inputs on `AshMoTV H3 Style Tokens (Simple)`) to match `start_percent`.

### Symptom 6: ComfyUI Workflow Load / Execution Errors
* **`VAEDecodeAudio` refuses `audio_vae`:** Must use key `"vae"` (fixed in all 9 bundled video workflows).
* **`ModelAttentionBackend` falls back to slow PyTorch attention:** Must use key `"attention": "comfy kitchen attention"`, NOT `"backend"` (fixed in all 11 bundled workflows).
* **VLM outputs generic fallback or `<think>` text:** Check that `AshMoTVH3STAutoCaptionVLM` (or legacy `H3STAutoCaptionVLMV026`) has `thinking = False`, `do_sample = False`, `max_length = 160` (if upgraded from an older workflow, delete and recreate the node to reset shifted widget slots).
* **`RuntimeError: shape '[1, 24, 1, 128, 393216]' is invalid`:** Handled via `_is_packed_flat_latent()` in `h3_shared.py`.

---

## 4. Proven Parameter Recipes (Quick Reference)

| Workflow | Key Settings |
|---|---|
| **V2V Balanced Restyle** | `res_multistep / simple / 20`, `ref_share 0.24->0.30`, `ref_sigma 0.75` (RoPE) or `0.45` (PDR), `ref_video_end 0.40`, `pm 0.60->0.20`, `cut_ref_video_vision=True`, ST: `probe text / after prompt`. |
| **V2V Heavy 3D Craft (Felt/Clay/Embroidery)** | `pdr_no_rope=True`, `acr_enabled=False`, `ref_sigma 0.65`, `v_shuffle 0.35`, `ref_temp 1.25->1.05`, `ref_video_end 0.32`, `pm 0.45->0.10`, `preserve_luma 0.55`. |
| **V2V Crisp Linework / Woodcut / Calligram** | `pdr_no_rope=True`, `ref_sigma 0.25–0.30`, `v_shuffle 0.0`, `token_side 512–544`, `preserve_luma 0.0` (on pitch-black/pure-white canvases). |
| **V2V Relight & Colour Grade** | `pdr_no_rope=False` (Untwisting RoPE), `ref_video_end 0.65`, `ref_video_blocks 20-49`, `cut_ref_video_vision=False`, `pm 0.70->0.40`, `caption_focus = lighting & colour grade`. |
| **H3-Image T2I Style** | `euler / simple / 6`, `start_percent 0.10`, **`end_percent 0.65`**, `ref_share 0.25->0.22`, `ref_sigma 0.75`, `low_scale 1.4->1.6`, `Head Profile (style, 0.60)`, AdaIN/Colour `triangle` (`0.25 / 0.15`, `blocks 40-49`, `preserve_luma 0.50`). |
| **H3-Image I2I Restyle** | Same as H3-Image T2I, plus `V2V / I2I Restyle` (`ref_video_end 0.40`, `cut_ref_images=True`, `pm 0.0`), ST: `probe text / after prompt`. |
| **Identity / Prop Lock (T2V)** | `Head Profile` (`polarity = content`, `pic_keep 0.45`, `stream_mode = hard_top_k`, `stream_keep 0.45`), `high_scale 0.8->0.9`, `low_scale 0.6->0.7`, `ref_sigma 0.50`, `start_percent 0.0`. |
