# seedvr2-kaggle-enhancer

Enhances every MP4 in a shared Google Drive folder with SeedVR2 7B (Q4_K_M GGUF) on Kaggle GPU T4 x2.

## Use it
- **With Claude Code:** open this repo, run `/mcp` once to sign in to Kaggle, then `/enhance test` and later `/enhance full`.
- **By hand:** in Kaggle, File > Import Notebook > GitHub, choose `seedvr2_kaggle_enhancer.ipynb`, set the accelerator to GPU T4 x2,
  turn internet on, and choose Save Version > Save & Run All.

The Drive folder must be shared as "Anyone with the link: Viewer". Kaggle has no write access to Drive.

## Two GPUs
SeedVR2 supports several GPUs by dividing the frames. Each GPU loads its own full model, so 2 x 16 GB does not act as 32 GB, and
every job must fit on one card. Here each GPU runs a separate SeedVR2 process and takes the next segment from a shared queue.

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
| Corrupted frames in float16 | Runs the segment again in bfloat16 |
| GPU fault or hung process | One retry |
| Missing package, damaged checkpoint | Installs or downloads it again |
| Session almost over | Saves and stops cleanly |

Anything else is logged and stops that video only. Its finished segments are kept.

## Limits
- Variable-frame-rate videos are written at their average rate. Length and audio sync are kept.
- HDR videos are skipped, because SeedVR2 works in 8-bit SDR.

Upscaler: [numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) v2.5.24, pinned. Model: SeedVR2 by ByteDance Seed.
