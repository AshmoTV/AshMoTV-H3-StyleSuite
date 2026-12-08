# AshMoTV-H3-StyleSuite

Training-free style transfer, VFX masked material replacement, animated style streaming, negative-style repulsion,
and zero-training identity/prop lock for **MiniMax H3 Video** and **MiniMax H3 Image** in ComfyUI.

> **Backward Compatibility:** All legacy `V026` node IDs (`H3AutoStyleDirectorV026`, `H3SharedAttentionSimpleV026`,
> `H3SharedAttentionAdvancedV026`, `H3StyleTokensSimpleV026`, etc.) and legacy slot types (`H3_SA_ADDONS_V026`,
> `H3_ST_ADDONS_V026`, `H3_ST_INSPECT_V026`) remain registered as hidden compatibility aliases. Existing `v0.26`
> UI and API workflows continue to load and execute without missing-node errors or broken links, and new
> `AshMoTV H3` nodes can connect freely with existing legacy nodes.

---

## Menu Layout (`AshMoTV-H3-StyleSuite`)

- **`AshMoTV-H3-StyleSuite` (Core — 7 nodes):**
  - `AshMoTV H3 Auto Style Director`
  - `AshMoTV H3 Shared Attention (Simple)` / `AshMoTV H3 Shared Attention (Advanced)`
  - `AshMoTV H3 Style Tokens (Simple)` / `AshMoTV H3 Style Tokens (Advanced)`
  - `AshMoTV H3 Prompt Builder`
  - `AshMoTV H3 Style Tokens Inspector`
- **`AshMoTV-H3-StyleSuite/add-ons` (6 nodes):**
  - `AshMoTV H3 SA Add-on: StyleID++ (PDR + ACR)`
  - `AshMoTV H3 SA Add-on: Target Mask (VFX)`
  - `AshMoTV H3 SA Add-on: Animated Reference`
  - `AshMoTV H3 SA Add-on: Anti-Reference`
  - `AshMoTV H3 SA Add-on: Head Profile`
  - `AshMoTV H3 ST Add-on: Auto Caption (VLM)`
- **`AshMoTV-H3-StyleSuite/advanced-overrides` (6 nodes):**
  - `AshMoTV H3 SA Add-on: V2V / I2I Restyle`
  - `AshMoTV H3 SA Add-on: Output AdaIN & Colour`
  - `AshMoTV H3 SA Add-on: Extra Styles`
  - `AshMoTV H3 SA Add-on: Anti-Leak`
  - `AshMoTV H3 SA Add-on: Schedules`
  - `AshMoTV H3 ST Add-on: Subject Removal`
- **`AshMoTV-H3-StyleSuite/tools` (3 nodes):**
  - `AshMoTV H3 Head Probe`
  - `AshMoTV H3 Style Swatch`
  - `AshMoTV H3 Frame Hold (Animate on 2s/3s)`
- **`AshMoTV-H3-StyleSuite/experimental` (6 nodes):**
  - `AshMoTV H3 SA Add-on: NVQG (Experimental)`
  - `AshMoTV H3 SA Add-on: StyleComposer Texture (Experimental)`
  - `AshMoTV H3 SA Add-on: Ref Inversion (Experimental)`
  - `AshMoTV H3 SA Add-on: Picture Token Gate (Experimental)`
  - `AshMoTV H3 SA Add-on: Velocity Guidance (Experimental)`
  - `AshMoTV H3 ST Add-on: Style Delta Boost (Experimental)`

---

## Key Capabilities

1. **VLM-Driven 4-Regime `AshMoTV H3 Auto Style Director`:**
   - Single-pass structured VLM analysis (`vlm_clip` -> `REGIME`, `CLUTTERED_BG`, `TINY_DETAIL`, `CAPTION`) across
     4 physical regimes (`linework`, `2d_art`, `3d_craft`, `photo_grade`) plus a manual `style_type` override dropdown.
   - Continuous physical math (`preserve_luma` taper, unconditional Lanczos cap `<= 768px`, ACR safety gating,
     `17k + 5` H3 frame snapping, and `soft_keys` so manual edits on Shared Attention sliders always win).
2. **Dual Cross-Image Attention Engines:**
   - **StyleID++ (`AshMoTV H3 SA Add-on: StyleID++ (PDR + ACR)`):** Position-Decoupled Retrieval (zero `PEE`
     coordinate leakage) + head-chunked per-frame & temporal Affinity-Coherent Refinement (`arXiv:2611.33323`).
   - **Untwisting RoPE:** Frequency-banded spatial/temporal RoPE key scaling for painterly washes and relighting.
3. **Full MiniMax-H3-Image & H3-Video Support:**
   - Clean 6-step H3-Image PDD defaults (`euler` + `simple`, `end_percent = 0.65`, `triangle` AdaIN/Colour schedules,
     block-gated `_capture()`, and `Head Profile` support to prevent `<Picture 1>` subject cloning).
   - Target Mask (VFX), Animated Style Reference + Frame Hold, Anti-Reference repulsion, and Content-Head Identity Lock.

---

## Bundled Workflows (`workflows/`, drag & drop onto ComfyUI)

| Workflow | Use Case |
|---|---|
| **`00_auto_style_director_v2v.json`** | **Recommended starting point (V2V):** One-page Auto Style Director workflow (`style_type`, `attention_mode`, `style_strength`, `source_lock`). |
| **`00b_auto_style_director_t2v.json`** | **Recommended starting point (T2V):** One-page Auto Style Director workflow for stylized Text-to-Video. |
| `01_t2v_style.json` | Manual T2V with Auto Caption (VLM), Head Profile (Style), and Output AdaIN (`preserve_luma`). |
| `02_v2v_restyle.json` | Manual V2V full restyle with matched 39-frame length, `V2V / I2I Restyle`, and `probe text` after prompt. |
| `03_v2v_vfx_masked_reskin.json` | VFX masked object/material replacement keeping unmasked areas unstyled and conditioned on `<Video 1>`. |
| `04_v2v_animated_stopmotion.json` | Multi-frame animated style clip + `Frame Hold (on 2s)` + multi-frame VLM `animation & craft physics` captioning. |
| `05_v2v_anti_reference.json` | V2V restyle + `Anti-Reference` (`single_pass_fast`) repelling photoreal/unwanted aesthetics. |
| `06_t2v_content_head_identity_lock.json` | Zero-training Subject / Prop Identity Lock using `Head Profile` with `polarity = content`. |
| `07_h3_image_t2i_style.json` | MiniMax-H3-Image Text-to-Image style transfer (6-step PDD Euler/Simple). |
| `08_h3_image_i2i_restyle.json` | MiniMax-H3-Image Image-to-Image restyle with late-step `<Picture 1>` cut (`cut_ref_images = True`). |
| `09_v2v_styleidpp_pdr_acr.json` | Manual V2V restyle powered by StyleID++ (`pdr_no_rope = True` + chunked temporal ACR on blocks `18-45`). |
| `AshMoTV_Style stream_H3 T2V.json` | AshMoTV full T2V Style Stream graph (Advanced Shared Attention + Advanced Style Tokens + VLM Auto Caption + Subject Removal + Head Profile + Anti-Leak + Extra Styles). |
| `AshMoTV_h3_image_t2i_style.json` | AshMoTV H3-Image T2I style graph (Prompt Builder + VLM Auto Caption + Style Tokens + Subject Removal + StyleID++ + Output AdaIN + Head Profile). |

---

## Documentation (`docs/`)

- [Beginner's User Guide](docs/beginner_s_user_guide.md)
- [Complete Node & Parameter Appendix](docs/complete_node_parameter_appendix.md)
- [Agent Handoff & Troubleshooting Playbook](docs/agent_handoff_troubleshooting_guide.md)

---

## Installation & Tests

1. Clone or place this repository inside `ComfyUI/custom_nodes/AshMoTV-H3-StyleSuite/`.
2. Restart ComfyUI (requires ComfyUI v0.38.0+ for H3 Video, v0.45.0+ for H3 Image).
3. Run the standalone CPU unit test suite (no GPU required):
   ```bash
   cd ComfyUI/custom_nodes/AshMoTV-H3-StyleSuite
   python tests/test_ashmotv_h3_stylesuite.py -v
   ```
