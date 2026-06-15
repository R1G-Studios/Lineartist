"""
Lineartist
----------
Batch-converts images into anime-style line art using a locally running
Stable Diffusion Forge server with the ControlNet extension enabled.

It calls Forge's `/controlnet/detect` endpoint, which runs a ControlNet
preprocessor (annotator) on an image and returns the result. No ControlNet
unit needs to be "enabled" in the UI for this - the endpoint runs the
preprocessor standalone.

Usage:
    python lineartist.py --list-modules
    python lineartist.py --input input --output output --module lineart_anime_denoise

Recommended modules for anime-style line art:
    - lineart_anime          : clean, even anime-style lines
    - lineart_anime_denoise  : like above, with extra denoising of the source
                                (good for photos / noisy images)
    - lineart_coarse         : thicker, more confident lines
    - lineart_realistic      : finer detail, more "manga" feel on photos
"""

import argparse
import base64
import os
import sys
from pathlib import Path

import requests

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def image_to_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def b64_to_image(data: str, path: Path) -> None:
    # Forge sometimes prefixes with "data:image/png;base64,"
    if "," in data[:50]:
        data = data.split(",", 1)[1]
    with open(path, "wb") as f:
        f.write(base64.b64decode(data))


def list_modules(server: str) -> None:
    resp = requests.get(f"{server}/controlnet/module_list", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    modules = data.get("module_list", data)
    print("Available preprocessors:")
    for m in modules:
        print(f"  - {m}")


def detect(server: str, image_b64: str, module: str, res: int,
           threshold_a: float, threshold_b: float) -> str:
    payload = {
        "controlnet_module": module,
        "controlnet_input_images": [image_b64],
        "controlnet_processor_res": res,
        "controlnet_threshold_a": threshold_a,
        "controlnet_threshold_b": threshold_b,
    }
    resp = requests.post(f"{server}/controlnet/detect", json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    images = data.get("images")
    if not images:
        raise RuntimeError(f"No image returned. Response: {data}")
    return images[0]


def main():
    parser = argparse.ArgumentParser(description="Generate anime-style line art via Forge ControlNet.")
    parser.add_argument("--server", default="http://192.168.0.29:7860", help="Forge server base URL")
    parser.add_argument("--input", default="input", help="Folder of source images")
    parser.add_argument("--output", default="output", help="Folder to write line art to")
    parser.add_argument("--module", default="lineart_anime_denoise",
                         help="ControlNet preprocessor module name")
    parser.add_argument("--res", type=int, default=1024,
                         help="Processing resolution (controlnet_processor_res)")
    parser.add_argument("--threshold-a", type=float, default=64.0)
    parser.add_argument("--threshold-b", type=float, default=64.0)
    parser.add_argument("--list-modules", action="store_true",
                         help="List available preprocessor modules and exit")
    args = parser.parse_args()

    if args.list_modules:
        list_modules(args.server)
        return

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_dir.exists():
        print(f"Input folder not found: {in_dir}", file=sys.stderr)
        sys.exit(1)

    images = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not images:
        print(f"No images found in {in_dir}")
        return

    print(f"Found {len(images)} image(s). Using module '{args.module}' at res {args.res}.")

    for i, path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {path.name} ...", end=" ", flush=True)
        try:
            b64_in = image_to_b64(path)
            b64_out = detect(args.server, b64_in, args.module, args.res,
                              args.threshold_a, args.threshold_b)
            out_path = out_dir / f"{path.stem}_lineart.png"
            b64_to_image(b64_out, out_path)
            print(f"-> {out_path.name}")
        except Exception as e:
            print(f"FAILED ({e})")


if __name__ == "__main__":
    main()
