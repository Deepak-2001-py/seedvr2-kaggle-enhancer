# seedvr2-kaggle-enhancer

Enhances every MP4 in a shared Google Drive folder with SeedVR2 7B (Q4_K_M GGUF) on Kaggle GPU T4 x2.

## Use it
- **With Claude Code:** open this repo, run `/mcp` once to sign in to Kaggle, then `/enhance test` and later `/enhance full`.
- **By hand:** in Kaggle, File > Import Notebook > GitHub, choose `seedvr2_kaggle_enhancer.ipynb`, set the accelerator to GPU T4 x2 (the import resets it to None),
  turn internet on, and choose Save Version > Save & Run All.

The Drive folder must be shared as "Anyone with the link: Viewer". Kaggle has no write access to Drive.

## Two GPUs
SeedVR2 supports several GPUs by dividing the frames. Each GPU loads its own full model, so 2 x 16 GB does not act as 32 GB, and
every job must fit on one card. Here each GPU runs a separate SeedVR2 process and takes the next segment from a shared queue.

## Precision on a T4
A T4 has no native bfloat16, and SeedVR2's transformer overflows in float16: the picture turns black, or loses texture and shows
seams, with every 7B model. So the transformer keeps its values in float32 and only multiplies in float16, after scaling each token to
a safe size. That gives the same picture about three times faster than plain float32. The VAE runs in float16.
`seedvr2_quality_check.ipynb` compares such settings side by side on a few frames. Use it before changing the model, precision or batch size.

## Output, in `/kaggle/working`
| Path | Contents |
|---|---|
| `enhanced/` | Finished videos with original audio and frame rate, plus before/after clips |
| `enhanced/tests/` | Short test comparisons |
| `logs/` | `run.log`, `errors.jsonl`, `gpu_monitor.csv`, and SeedVR2's own log per GPU |
| `state/` | Finished segments, for resuming |
| `checkpoints/` | Model files, reused by the next version |
| `run_summary.json` | Result of the run |

## Errors it handles by itself
| Problem | What it does |
|---|---|
| CUDA out of memory | Smaller batches, more blocks on the CPU, smaller tiles, then a lower resolution (never below the source) |
| System RAM full | Smaller chunks |
| Black or scrambled frames | Runs the segment again with the VAE in bfloat16 |
| GPU fault or hung process | One retry |
| Missing package, damaged checkpoint | Installs or downloads it again |
| Session almost over | Saves and stops cleanly |

Anything else is logged and stops that video only. Its finished segments are kept.

## Limits
- Videos that are already 1080p or larger are skipped. Set `SKIP_LARGER = False` to enhance them at their own size.
- Variable-frame-rate videos are written at their average rate. Length and audio sync are kept.
- HDR videos are skipped, because SeedVR2 works in 8-bit SDR.

Upscaler: [numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) v2.5.24, pinned. Model: SeedVR2 by ByteDance Seed.
