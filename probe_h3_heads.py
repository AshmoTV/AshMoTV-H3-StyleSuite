"""CLI helper for AshMoTV-H3_StyleSuite head profiles.

Usage:
  1. Scaffold a 3x3 factorial probe folder + 9 ready-to-generate image prompts:
       python probe_h3_heads.py --make-grid ./probe_grid

  2. Inspect any saved profile JSON and export its green/red heatmap PNG:
       python probe_h3_heads.py --inspect profiles/h3_ref2va_default.json
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import h3_head_probe as hp


DEFAULT_STYLES = {
    "ink_lineart": "black ink line art illustration with crisp crosshatching, wobbly pen outlines, warm cream paper texture, flat muted sepia wash",
    "watercolor": "loose wet-on-wet watercolor painting, soft pigment blooms, translucent pastel washes, delicate pencil underdrawing on rough cold-press paper",
    "oil_impasto": "thick oil impasto painting with bold palette-knife brushstrokes, rich golden and cobalt oil paint ridges, dramatic warm studio chiaroscuro",
}

DEFAULT_SUBJECTS = {
    "woman": "close-up portrait of a young woman wearing a wide-brim hat looking slightly to the side",
    "car": "a vintage 1960s coupe car parked diagonally on a quiet street",
    "cottage": "a small stone cottage with a sloped roof and chimney beside two pine trees",
}


def make_grid(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        "3x3 Factorial Probe Grid — Generate 9 images (any T2I model, e.g. Flux/SDXL/H3 Image) and drop them in these folders:",
        "Tip: Use very distinct subjects (face, vehicle, architecture) and very distinct styles (ink, watercolor, oil).",
        "Even better: add a 4th style (e.g. 'doodle' or 'anime_cel') and 4th subject (e.g. 'cat') for even cleaner head separation!\n",
    ]
    for st_name, st_desc in DEFAULT_STYLES.items():
        st_dir = os.path.join(out_dir, st_name)
        os.makedirs(st_dir, exist_ok=True)
        for su_name, su_desc in DEFAULT_SUBJECTS.items():
            target = os.path.join(st_dir, f"{su_name}.png")
            lines.append(f"[{st_name}/{su_name}.png]")
            lines.append(f"  Prompt: {su_desc}, rendered as {st_desc}\n")
    guide_path = os.path.join(out_dir, "PROMPTS.txt")
    with open(guide_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Created 3x3 probe grid folders and prompt guide at: {guide_path}")


def inspect_profile(json_path):
    prof = hp.load_profile(json_path)
    print(hp.format_profile_report(prof))
    try:
        import numpy as np
        from PIL import Image
        hm = hp.render_profile_heatmap(prof)
        png_path = os.path.splitext(json_path)[0] + "_heatmap.png"
        hm_u8 = (hm[0].clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(hm_u8).save(png_path)
        print(f"\nSaved heatmap PNG to: {png_path}")
    except Exception as exc:
        print(f"(Skipped PNG export: {exc})")


def main():
    ap = argparse.ArgumentParser(description="AshMoTV-H3_StyleSuite Head Style-Purity Profile Helper")
    ap.add_argument("--make-grid", metavar="DIR", help="Create 3x3 subfolder layout + PROMPTS.txt")
    ap.add_argument("--inspect", metavar="PROFILE_JSON", help="Print report & export heatmap PNG for a saved profile")
    args = ap.parse_args()
    if args.make_grid:
        make_grid(args.make_grid)
    elif args.inspect:
        inspect_profile(args.inspect)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
