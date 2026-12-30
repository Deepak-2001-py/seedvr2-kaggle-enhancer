# seedvr2-kaggle-enhancer

Development happens here. Heavy inference runs on Kaggle GPU T4 x2.

## Rules
- Edit `src/kaggle_enhancer.py`, never the generated notebook. Then run `pytest tests` and `python build_notebook.py`.
- Never change or delete the original videos. The Drive folder is read through its share link only.
- The two GPUs do not pool VRAM. One process and one full model copy per GPU.
- Never run the transformer in plain float16 on a T4. It overflows and ruins the picture, while the run still reports success.
- Look at the test pictures yourself. The automatic check only catches black or scrambled frames, not lost texture.
- Compare settings with `seedvr2_quality_check.ipynb` before changing the model, precision, batch or tile size.
- `SEEDVR2_SRC=<checkout of the pinned SeedVR2 commit> pytest tests` also tests the patches against the real code.
- `main()` must never raise: a failed Kaggle version can lose its output, which holds the resume data.

## Run on Kaggle
Uses the official Kaggle MCP server in `.mcp.json`. Sign in once with `/mcp`.
If the MCP sign-in fails, use the browser: in the notebook's editor, File > Import Notebook > Link with the raw GitHub address of the
commit, check that the accelerator is still GPU T4 x2, then Save Version. Kaggle can only import from a public repo.
1. Check the weekly GPU quota with `get_accelerator_quota`. Stop and tell the user if it is too low.
2. Build with `python build_notebook.py` (test) or `python build_notebook.py --full`. Full mode only after a test was reviewed,
   unless the user asks for `--direct`, which skips the test.
3. `save_notebook` with the notebook JSON as `text`, `kernelExecutionType` SaveAndRunAll, `machineShape` NvidiaTeslaT4, GPU and
   internet on, private. After the first run, add the notebook's own slug to `kernelDataSourcesSetter` to resume and reuse checkpoints.
4. Poll `get_notebook_session_status`. A run counts as good only if `run_summary.json` says so, not because Kaggle says COMPLETE.
5. Read `run_summary.json`, `logs/errors.jsonl` and `logs/seedvr2_gpu*.log` from the output.
   - `tested`: look at `enhanced/tests/*_detail.png`, then report the time estimate to the user.
   - `paused`: save a new version with the previous output attached. It continues with the missing segments.
   - `needs_attention` or `failed`: find the cause in the logs, add a test that reproduces it, fix it, and run again.
     Stop after three failed attempts at the same problem and report it.
