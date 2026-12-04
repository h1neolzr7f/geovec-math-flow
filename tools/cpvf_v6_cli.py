"""Standalone pure-CPU CPVF-v6 (CSVC) image-to-SVG CLI (reads image bytes from stdin or --input, outputs valid .svg)."""
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import sys

import numpy as np
from PIL import Image

_MOD_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "geovec", "ms_smooth_cell_v6.py")
_SPEC = importlib.util.spec_from_file_location("ms_smooth_cell_v6", _MOD_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["ms_smooth_cell_v6"] = _MOD
_SPEC.loader.exec_module(_MOD)
vectorize_cpvf_v6 = _MOD.vectorize_cpvf_v6


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert any raster anime/illustration image to studio-grade editable .svg via CPVF-v6 (CSVC)")
    ap.add_argument("--input", "-i", type=str, default="-", help="Input image path or '-' for stdin")
    ap.add_argument("--output", "-o", type=str, default="-", help="Output .svg path or '-' for stdout")
    ap.add_argument("--max-side", type=int, default=576, help="Working max side length (preserves exact aspect ratio)")
    ap.add_argument("--regions", type=int, default=520, help="Target Mumford-Shah smooth cell count")
    ap.add_argument("--bezier-err", type=float, default=0.62, help="G1 cubic Bezier fit tolerance in pixels")
    ap.add_argument("--no-strokes", action="store_true", help="Disable Codimension-1 lineart stroke overlay")
    args = ap.parse_args()

    if args.input == "-":
        raw = sys.stdin.buffer.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        im = Image.open(args.input).convert("RGB")

    w, h = im.size
    if max(w, h) > args.max_side:
        scale = args.max_side / float(max(w, h))
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)

    arr = np.asarray(im, dtype=np.float32) / 255.0
    res = vectorize_cpvf_v6(
        arr,
        target_regions=args.regions,
        bezier_err_px=args.bezier_err,
        taubin_iters=10,
        enable_strokes=not args.no_strokes,
    )
    svg_bytes = res["svg_str"].encode("utf-8")

    if args.output == "-":
        sys.stdout.buffer.write(svg_bytes)
        sys.stdout.buffer.flush()
    else:
        with open(args.output, "wb") as f:
            f.write(svg_bytes)


if __name__ == "__main__":
    main()
