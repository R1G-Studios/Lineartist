# Lineartist

Batch-converts images into anime-style line art using a local Forge
(Stable Diffusion WebUI Forge) server with the ControlNet extension.

## How it works

Forge's ControlNet extension exposes a `/controlnet/detect` API endpoint
that runs a preprocessor ("annotator") on an image and returns the result
directly - this is the same thing the "Allow Preview" button in the UI
shows you. **You do not need to enable the ControlNet Unit in the UI** for
this script; it talks to the API independently.

## Setup

1. Make sure Forge is running with `--api` enabled (and reachable at
   `http://192.168.0.29:7860`, or pass `--server` to override).
2. Install the Python dependency:
   ```
   pip install requests
   ```
3. Drop source images into `input/`.

## Usage

List available preprocessors (to confirm the anime lineart annotators are
installed):
```
python lineartist.py --list-modules
```

Run a batch conversion:
```
python lineartist.py --module lineart_anime_denoise
```

Results are written to `output/` as `<name>_lineart.png`.

## Recommended modules

- `lineart_anime` - clean, even anime-style lines, good for already-clean
  illustrations.
- `lineart_anime_denoise` - same, but denoises the source first. Best
  default for photos or noisy reference images.
- `lineart_coarse` - thicker, bolder lines.
- `lineart_realistic` - finer detail, good for photo references where you
  want more linework fidelity.

If a module name 404s or doesn't appear in `--list-modules`, the
ControlNet annotator model for it isn't downloaded yet - Forge will
usually auto-download on first use, or you can grab the `.pth`/`.pt` files
from the `lllyasviel/Annotators` model repo on Hugging Face and place them
in `models/ControlNetPreprocessor` (or similar, depending on your Forge
version).

## Tuning

- `--res` controls the processing resolution (higher = more detail, slower).
- `--threshold-a` / `--threshold-b` tune some preprocessors (e.g. edge
  sensitivity). Defaults work fine for `lineart_*` modules - these mainly
  matter for Canny/MLSD.

## Next steps (optional)

- Add a refinement pass: feed the extracted line map back through
  `/sdapi/v1/img2img` at low denoise with an anime lineart LoRA for line
  weight variation.
- Add SVG vectorization (e.g. via `potrace`) for a vector-art pipeline.
