"""Runs the same few frames through several SeedVR2 models and precisions, to choose settings by looking.

The two GPUs take trials from one queue. Trials marked `alone` need most of the system RAM and run
last, one at a time. Results go to /kaggle/working/quality: one PNG per trial, one sheet, one JSON.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import kaggle_enhancer as E

Q4 = E.DIT


@dataclass(frozen=True)
class Trial:
    name: str
    vae: str                # precision of the VAE
    dit: str                # precision of the transformer
    frames: int = 5
    batch: int = 5
    blocks: int = 16
    tile: int = 512
    lap: int = 64
    scaled: bool = True     # matrix products in range-safe float16
    model: str = Q4
    alone: bool = False


REFERENCE = "exact"  # transformer entirely in float32
TRIALS = [Trial(REFERENCE, "float16", "float32", frames=17, batch=17, lap=128, scaled=False),
          Trial("fast", "float16", "float32", frames=17, batch=17, lap=128),
          Trial("fast_tile768", "float16", "float32", frames=33, batch=17, tile=768),
          Trial("fast_tile1024", "float16", "float32", frames=33, batch=17, tile=1024),
          Trial("fast_batch33", "float16", "float32", frames=33, batch=33, tile=768)]


def gray(path: Path, index: int, width: int, height: int):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                          f"select=eq(n\\,{index}),scale={width}:{height}:flags=area,format=gray", "-frames:v", "1",
                          "-f", "rawvideo", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width).astype(np.float32)


def psnr(a, b) -> float:
    import numpy as np
    return round(float(10 * np.log10(255 ** 2 / max(np.mean((a - b) ** 2), 1e-6))), 2)


def scores(plain: Path, out: Path, start: int, index: int, width: int, height: int) -> dict:
    """Compare with the source at the source's own size. A frame offset other than 0 is a bug."""
    b = gray(out, index, width, height)
    by_offset = {k: psnr(gray(plain, start + index + k, width, height), b) for k in range(-5, 6)}
    return {"psnr_vs_source": by_offset[0], "frame_offset": max(by_offset, key=by_offset.get), "by_offset": by_offset}


def against_reference(folder: Path, rows: list[dict]) -> None:
    """How close each trial is to the reference picture, in the same frame."""
    import cv2
    ref = cv2.imread(str(folder / f"{REFERENCE}.png"))
    for row in rows:
        image = cv2.imread(str(folder / f"{row['name']}.png"))
        if ref is not None and image is not None and image.shape == ref.shape:
            row["psnr_vs_reference"] = psnr(image.astype("float32"), ref.astype("float32"))


def phases(log: str) -> dict:
    """Seconds per phase from SeedVR2's own time stamps."""
    marks = [(int(h) * 3600 + int(m) * 60 + float(s), name) for h, m, s, name in
             re.findall(r"\[(\d\d):(\d\d):(\d\d\.\d+)\][^\n]*Phase \d: ([\w -]+?) ━", log)]
    ends = re.findall(r"\[(\d\d):(\d\d):(\d\d\.\d+)\][^\n]*processes completed", log)
    if not marks or not ends:
        return {}
    h, m, s = ends[-1]
    marks.append((int(h) * 3600 + int(m) * 60 + float(s), ""))
    return {name: round((t2 - t1) % 86400, 1) for (t1, name), (t2, _) in zip(marks, marks[1:])}


def main(s: E.Settings, video: str, position: float = 0.25, resolution: int = 1080, trials=TRIALS, limit: float = 2700) -> dict:
    """Never raises, so the output is always saved."""
    out_dir = Path(s.work) / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    E.Log.root = Path(s.work) / "logs"
    s.models = f"{s.temp}/models"  # too large to keep with the output
    report: dict = {"video": video, "trials": []}
    lock = threading.Lock()

    def write():
        (out_dir / "quality.json").write_text(json.dumps(report, indent=2))
    try:
        gpus = [g["index"] for g in E.gpu_stats()]
        if not gpus:
            raise E.EnhancerError("No GPU found. Set Accelerator to GPU T4 x2.")
        E.install(s)
        for model in dict.fromkeys(t.model for t in trials):
            code = ("import sys; from src.utils.downloads import download_weight; "
                    f"sys.exit(not download_weight({model!r}, {E.VAE!r}, {s.models!r}))")
            E.retry(f"download of {model}", lambda: E.run([sys.executable, "-c", code], cwd=s.repo))
            E.Log.say("Model ready:", model)
        source = next(p for p in E.fetch_sources(s) if p.name == video)
        with E.Monitor(E.Log.root / "gpu_monitor.csv", interval=2) as monitor:
            job = E.VideoJob(source, s, monitor, gpus)
            job.prepare()
            start = int((job.frames - 17) * position)  # the same place as the short test
            middle = 2  # the same source frame in every trial
            E.run(["ffmpeg", "-y", "-v", "error", "-i", job.plain, "-vf",
                   f"select=eq(n\\,{start + middle}),scale=-2:{resolution}:flags=lanczos", "-frames:v", "1", out_dir / "source.png"])

            def trial(t: Trial, gpu: int) -> None:
                clip = E.Clip(job.local / f"{t.name}.mp4", start, t.frames, label=t.name)
                own = copy.copy(job)  # attempt() reads the precision from the job's state
                own.state = {"dtype": t.vae, "dit_dtype": t.dit, "scaled": "1" if t.scaled else "0"}
                level = E.Level(t.batch, 0 if t.frames <= t.batch else 1, t.blocks, t.blocks == 36, t.tile, 0, t.lap)
                cmd = own.command(clip, resolution, level, 0, clip.path)
                cmd[cmd.index("--dit_model") + 1] = t.model
                monitor.peak[gpu] = 0.0
                began = time.time()
                code, tail = own.attempt(cmd, gpu, t.name, limit)
                row = {**asdict(t), "gpu": gpu, "exit": code, "seconds": round(time.time() - began),
                       "peak_vram_gb": monitor.peak[gpu]}
                if code == 0 and clip.path.exists():
                    row.update(phases(tail), **scores(job.plain, clip.path, start, middle, job.width, job.height))
                    E.run(["ffmpeg", "-y", "-v", "error", "-i", clip.path, "-vf", f"select=eq(n\\,{middle})",
                           "-frames:v", "1", out_dir / f"{t.name}.png"])
                else:
                    row["error"] = E.diagnose(code, tail)[0] + ": " + tail[-400:]
                with lock:
                    report["trials"].append(row)
                    write()
                E.Log.say(json.dumps({k: v for k, v in row.items() if k not in ("model", "alone")}))
                own.wait_for_vram(gpu)

            queue = [t for t in trials if not t.alone]

            def worker(gpu: int) -> None:
                while True:
                    with lock:
                        if not queue:
                            return
                        t = queue.pop(0)
                    try:
                        trial(t, gpu)
                    except Exception as err:
                        E.Log.error("trial", "go on with the next one", str(err), trial=t.name, gpu=gpu)
            threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            for t in (t for t in trials if t.alone):
                trial(t, gpus[0])
        against_reference(out_dir, report["trials"])
        sheet(out_dir, [t.name for t in trials])
        for row in report["trials"]:
            E.Log.say(row["name"], "| vs reference", row.get("psnr_vs_reference"), "| seconds per new frame",
                      round(sum(row.get(p, 0) for p in ("VAE encoding", "DiT upscaling", "VAE decoding", "Post-processing"))
                            / max(1, row["frames"] - 1), 2), "| peak GB", row["peak_vram_gb"])
        report["status"] = "done"
    except Exception as err:
        E.Log.error("run", "stop", str(err))
        report.update(status="failed", error=str(err)[-1500:])
    write()
    return report


def sheet(folder: Path, names: list[str], size: int = 640) -> None:
    """The centre of the same frame from every trial, at full size."""
    import cv2
    import numpy as np
    tiles = []
    for name in ["source", *names]:
        path = folder / f"{name}.png"
        if not path.exists():
            continue
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        y, x = max(0, (h - size) // 2), max(0, (w - size) // 2)
        tile = np.zeros((size + 28, size, 3), np.uint8)
        crop = image[y:y + size, x:x + size]
        tile[28:28 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(tile, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(folder / "sheet.png"), np.vstack(rows))
