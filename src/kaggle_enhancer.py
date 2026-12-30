"""SeedVR2 7B (Q4_K_M GGUF) batch video enhancer for Kaggle GPU T4 x2.

  * Two GPUs do not pool their VRAM. Each GPU runs its own process with a full copy of
    the model, and the GPUs take video segments from one shared queue.
  * Sources are downloaded read-only from Google Drive. No Drive write access exists, so
    the originals cannot be changed.
  * Every finished segment is saved in /kaggle/working/state. Attach the output of an
    earlier version as an input and the next run continues from there.
  * Failures are logged to logs/errors.jsonl and known ones are fixed and retried.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

DIT = "seedvr2_ema_7b-Q4_K_M.gguf"
VAE = "ema_vae_fp16.safetensors"
SHA256 = {DIT: "db9cb2ad90ebd40d2e8c29da2b3fc6fd03ba87cd58cbadceccca13ad27162789",
          VAE: "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"}
SEEDVR2_URL = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
SEEDVR2_COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"  # v2.5.24
PACKAGES = ["einops", "omegaconf>=2.3.0", "diffusers>=0.33.1", "peft>=0.17.0",
            "rotary_embedding_torch>=0.5.3", "gguf", "safetensors", "psutil", "tqdm", "gdown>=5.2"]
HDR = {"smpte2084", "arib-std-b67"}
STARTED = time.time()


class EnhancerError(RuntimeError):
    """This video cannot be processed. The batch moves on to the next one."""


class Held(EnhancerError):
    """Deliberately not started. Needs the user's decision."""


class OutOfMemory(EnhancerError):
    """Every memory level failed at this resolution."""


class Paused(EnhancerError):
    """The session is nearly over. Finished segments are saved for the next run."""


@dataclass
class Settings:
    drive_folder_id: str = ""
    run_full: bool = False
    skip_test: bool = False            # go straight to the full video
    upscale_only: bool = False         # leave out videos that already have the target size
    target_short_side: int = 1080      # larger sources keep their own size
    skip_larger: bool = True           # leave out videos that already have the target size or more
    session_hours: float = 11.0        # stop cleanly before Kaggle's 12 h limit
    max_gpu_hours_per_video: float = 24.0
    test_frames: int = 17
    context_frames: int = 4            # overlap between segments, dropped on join
    seed: int = 42
    crf: int = 16
    work: str = "/kaggle/working"
    temp: str = "/kaggle/temp"
    inputs: str = "/kaggle/input"
    repo: str = ""
    models: str = ""
    sources: str = ""

    def __post_init__(self):
        self.repo = self.repo or f"{self.temp}/seedvr2"
        self.models = self.models or f"{self.work}/checkpoints"  # kept with the output for the next run
        self.sources = self.sources or f"{self.temp}/sources"


@dataclass(frozen=True)
class Level:
    """One rung of the memory ladder, ordered from fastest to safest."""
    batch: int
    overlap: int
    blocks: int      # of 36 transformer blocks kept in system RAM
    swap_io: bool
    tile: int
    min_free_gb: float
    lap: int = 64


# Batches of 17 frames keep real texture and smooth motion. Batches of 5 smear fine detail, so they are a last resort.
LEVELS = [Level(17, 1, 0, False, 1024, 22.0),
          Level(17, 1, 16, False, 768, 13.5),  # T4 starts here
          Level(17, 1, 28, True, 512, 10.0, 128),
          Level(9, 1, 28, True, 512, 8.0, 128),
          Level(5, 1, 36, True, 384, 6.0),
          Level(5, 1, 36, True, 256, 0.0)]


# ------------------------------------------------------------------------------ logging
class Log:
    lock = threading.Lock()
    root = Path("logs")

    @classmethod
    def say(cls, *parts) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] " + " ".join(map(str, parts))
        with cls.lock:
            print(text, flush=True)
            cls.root.mkdir(parents=True, exist_ok=True)
            with open(cls.root / "run.log", "a") as fh:
                fh.write(text + "\n")

    @classmethod
    def error(cls, kind: str, remedy: str, detail: str, **where) -> None:
        row = {"time": time.strftime("%F %T"), "kind": kind, "remedy": remedy, **where,
               "gpus": gpu_stats(), "ram_used_gb": round(ram_gb()[0], 1), "detail": detail[-3000:]}
        with cls.lock:
            cls.root.mkdir(parents=True, exist_ok=True)
            with open(cls.root / "errors.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
        cls.say(f"  ! {kind}: {remedy}")


# --------------------------------------------------------------------------- monitoring
def gpu_stats() -> list[dict]:
    query = "index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        rows = []
        for line in out.strip().splitlines():
            i, name, total, used, free, util, temp = [x.strip() for x in line.split(",")]
            rows.append({"index": int(i), "name": name, "total_gb": round(float(total) / 1024, 2),
                         "used_gb": round(float(used) / 1024, 2), "free_gb": round(float(free) / 1024, 2),
                         "util": float(util), "temp": float(temp)})
        return rows
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def ram_gb() -> tuple[float, float]:
    info = {k: int(v.split()[0]) / 1024 ** 2 for k, v in
            (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())}
    return info["MemTotal"] - info["MemAvailable"], info["MemTotal"]


class Monitor:
    """Samples VRAM, load and temperature of every GPU, plus system RAM, into a CSV."""

    def __init__(self, path: Path, interval: float = 5.0):
        self.path, self.interval = Path(path), interval
        self.last: dict[int, dict] = {}
        self.peak: dict[int, float] = {}
        self.busy: dict[int, list[float]] = {}
        self.both_busy = 0
        self._stop = threading.Event()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=30)

    def _run(self):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as fh:
            out = csv.writer(fh)
            if new:
                out.writerow(["seconds", "gpu", "vram_used_gb", "vram_total_gb", "gpu_util", "temp_c", "ram_used_gb"])
            while True:
                gpus, ram = gpu_stats(), round(ram_gb()[0], 2)
                for g in gpus:
                    i = g["index"]
                    self.last[i] = g
                    self.peak[i] = max(self.peak.get(i, 0), g["used_gb"])
                    self.busy.setdefault(i, []).append(g["util"])
                    out.writerow([round(time.time() - STARTED), i, g["used_gb"], g["total_gb"], g["util"], g["temp"], ram])
                self.both_busy += len(gpus) > 1 and all(g["util"] > 0 for g in gpus)
                fh.flush()
                if self._stop.wait(self.interval):
                    return

    def line(self) -> str:
        return " | ".join(f"GPU{i} {g['used_gb']:.1f}/{g['total_gb']:.1f} GB {g['util']:.0f}% {g['temp']:.0f}C"
                          for i, g in sorted(self.last.items())) + f" | RAM {ram_gb()[0]:.1f} GB"

    def summary(self) -> dict:
        return {"peak_vram_gb": self.peak, "mean_util": {i: round(sum(v) / len(v), 1) for i, v in self.busy.items()},
                "samples_with_both_gpus_busy": self.both_busy}


# ------------------------------------------------------------------------------- setup
def retry(what: str, fn, tries: int = 4, wait: float = 10):
    for n in range(1, tries + 1):
        try:
            return fn()
        except Exception as err:  # network and installer errors come in many types
            if n == tries:
                raise EnhancerError(f"{what} failed {tries} times: {err}") from err
            Log.error("setup", f"retry {n} of {tries - 1} for: {what}", str(err))
            time.sleep(wait * n)


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if proc.returncode:
        raise EnhancerError(f"{Path(str(cmd[0])).name} failed: {(proc.stderr or proc.stdout).strip()[-900:]}")
    return proc


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


# T4 has no native bfloat16, and SeedVR2's transformer overflows in float16: every 7B model, even the
# unquantized one, then loses texture and shows seams. So on such GPUs the transformer runs in
# float32 and the VAE in float16. T4 multiplies matrices about 5 times faster in float16, so those
# steps scale each token to a safe size, multiply in float16 and scale back in float32.
# Each entry is (file, text that must occur exactly once, replacement).
PATCHES = [
    ("src/optimization/compatibility.py",
     "COMPUTE_DTYPE = torch.bfloat16 if BFLOAT16_SUPPORTED else torch.float16",
     """COMPUTE_DTYPE = torch.bfloat16 if BFLOAT16_SUPPORTED else torch.float16
DIT_DTYPE = COMPUTE_DTYPE
if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False):
    COMPUTE_DTYPE, DIT_DTYPE = torch.float16, torch.float32
if os.environ.get("SEEDVR2_DTYPE"):
    COMPUTE_DTYPE = getattr(torch, os.environ["SEEDVR2_DTYPE"])
if os.environ.get("SEEDVR2_DIT_DTYPE"):
    DIT_DTYPE = getattr(torch, os.environ["SEEDVR2_DIT_DTYPE"])


SCALED_FP16 = (DIT_DTYPE, COMPUTE_DTYPE) == (torch.float32, torch.float16) and os.environ.get("SEEDVR2_SCALED") != "0"


def scaled_linear(x, weight, bias):
    \"\"\"weight @ x is linear in x, so dividing every token by its size and multiplying it back changes nothing.\"\"\"
    size = x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    out = torch.nn.functional.linear((x / size).to(weight.dtype), weight).to(x.dtype).mul_(size)
    return out if bias is None else out.add_(bias)


def scaled_attention(attend, q, k, v, *args, **kwargs):
    \"\"\"Attention is linear in v, and q and k are already normalized. Falls back to float32 if anything overflows.\"\"\"
    size = v.abs().amax().clamp_min(1e-12) / 64
    out = attend(q.half(), k.half(), (v / size).half(), *args, **kwargs)
    if not torch.isfinite(out).all():
        return attend(q, k, v, *args, **kwargs)
    return out.to(v.dtype).mul_(size)


def match_dit_precision(model, dtype):
    \"\"\"Give the small unquantized weights the transformer's precision. GGUF layers adapt by themselves.\"\"\"
    for param in model.parameters():
        if not hasattr(param, "tensor_type") and param.is_floating_point() and param.dtype != dtype:
            param.data = param.data.to(dtype)"""),
    ("src/core/generation_phases.py",
     """    debug.start_timer("phase2_upscaling")
""",
     """    debug.start_timer("phase2_upscaling")
    from ..optimization.compatibility import DIT_DTYPE, match_dit_precision
    vae_compute_dtype, ctx['compute_dtype'] = ctx['compute_dtype'], DIT_DTYPE
    ctx['text_embeds'] = None  # load them again in the transformer's precision
    debug.log(f"Transformer in {DIT_DTYPE}, VAE in {vae_compute_dtype}", category="precision", force=True)
"""),
    ("src/core/generation_phases.py",
     """        # Initialize precision after DiT is materialized with actual weights
        ensure_precision_initialized(ctx, runner, debug)
""",
     """        # Initialize precision after DiT is materialized with actual weights
        match_dit_precision(runner.dit, DIT_DTYPE)
        ensure_precision_initialized(ctx, runner, debug)
"""),
    ("src/core/generation_phases.py",
     """        # Log BlockSwap summary if it was used
""",
     """        ctx['compute_dtype'] = vae_compute_dtype
        # Log BlockSwap summary if it was used
"""),
    ("src/core/model_configuration.py",
     """            compute_dtype = getattr(runner, '_compute_dtype', torch.bfloat16)
            model = CompatibleDiT(""",
     """            from ..optimization.compatibility import DIT_DTYPE as compute_dtype
            model = CompatibleDiT("""),
    ("src/core/model_configuration.py",
     """            compute_dtype = getattr(runner, '_compute_dtype', torch.bfloat16)            
""",
     """            from ..optimization.compatibility import DIT_DTYPE as compute_dtype
"""),
    ("src/optimization/gguf_ops.py",
     """    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Get precision-optimized weight
        weight = self.get_dequantized_weight_for_compute(input)
        
        # Validate weight shape after dequantization
        expected_shape = (self.out_features, self.in_features)
""",
     """    def forward(self, input: torch.Tensor) -> torch.Tensor:
        from .compatibility import SCALED_FP16, scaled_linear
        if SCALED_FP16 and input.dtype == torch.float32:
            return scaled_linear(input, self.dequantize_weight(input.device, torch.float16), self.bias)
        # Get precision-optimized weight
        weight = self.get_dequantized_weight_for_compute(input)
        
        # Validate weight shape after dequantization
        expected_shape = (self.out_features, self.in_features)
"""),
    ("src/models/dit_7b/attention.py",
     """            # PyTorch SDPA
            return pytorch_varlen_attention(
""",
     """            # PyTorch SDPA
            from ...optimization.compatibility import SCALED_FP16, scaled_attention
            if SCALED_FP16 and q.dtype == torch.float32:
                return scaled_attention(pytorch_varlen_attention, q, k, v, cu_seqlens_q, cu_seqlens_k,
                                        max_seqlen_q, max_seqlen_k, **kwargs)
            return pytorch_varlen_attention(
"""),
    ("src/models/dit_7b/normalization.py",
     """        variance = input.pow(2).mean(dim=dims, keepdim=True)
        rms = torch.sqrt(variance + self.eps)
        
        # Normalize
        normalized = input / rms
""",
     """        wide = input.float()  # the square of anything above 256 does not fit in float16
        variance = wide.pow(2).mean(dim=dims, keepdim=True)
        rms = torch.sqrt(variance + self.eps)
        
        # Normalize
        normalized = (wide / rms).to(input.dtype)
"""),
]


def patch(repo: Path) -> None:
    """Apply every patch or none, so a half-patched copy is never used."""
    done, files = repo / ".enhancer_patched", {}
    if done.exists():
        return
    for name, old, new in PATCHES:
        text = files.get(name) or (repo / name).read_text()
        if text.count(old) != 1:
            raise EnhancerError(f"SeedVR2's {name} has changed, so its precision cannot be fixed. Use the pinned commit.")
        files[name] = text.replace(old, new)
    for name, text in files.items():
        compile(text, name, "exec")
        (repo / name).write_text(text)
    done.write_text(SEEDVR2_COMMIT)


def install(s: Settings) -> None:
    repo = Path(s.repo)
    if not (repo / "inference_cli.py").exists():
        repo.mkdir(parents=True, exist_ok=True)

        def clone():
            run(["git", "init", "-q", repo])
            run(["git", "-C", repo, "fetch", "-q", "--depth", "1", SEEDVR2_URL, SEEDVR2_COMMIT])
            run(["git", "-C", repo, "checkout", "-q", "-f", "FETCH_HEAD"])
        retry("SeedVR2 code download", clone)
    patch(repo)
    # Kaggle's own torch, numpy and OpenCV are kept: replacing them can break CUDA.
    retry("package install", lambda: run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES]))


def checkpoints(s: Settings) -> str:
    """Copy the files from an attached earlier version. Only the very first run downloads them."""
    models = Path(s.models)
    models.mkdir(parents=True, exist_ok=True)
    origin = "already present"
    for name, digest in SHA256.items():
        target = models / name
        if target.exists():
            continue
        attached = next((p for p in Path(s.inputs).rglob(name) if sha256(p) == digest), None) \
            if Path(s.inputs).is_dir() else None
        if attached:
            shutil.copyfile(attached, target)
            origin = "copied from the attached input"
            continue
        code = ("import sys; from src.utils.downloads import download_weight; "
                f"sys.exit(not download_weight({DIT!r}, {VAE!r}, {str(models)!r}))")
        retry("checkpoint download", lambda: run([sys.executable, "-c", code], cwd=s.repo))
        origin = "downloaded from Hugging Face"
    return origin


def fetch_sources(s: Settings) -> list[Path]:
    """Copy the folder's MP4s here. The Drive files are only ever read."""
    folder = Path(s.sources)
    folder.mkdir(parents=True, exist_ok=True)
    if s.drive_folder_id:
        import gdown
        found = retry("Google Drive folder listing",
                      lambda: gdown.download_folder(id=s.drive_folder_id, output=str(folder), skip_download=True, quiet=True))
        # Files directly in the folder only, so earlier results in sub-folders are never re-enhanced.
        for item in found or []:
            local = folder / Path(item.path).name
            if Path(item.local_path).parent != folder or local.suffix.lower() != ".mp4" or local.exists():
                continue
            part = local.with_suffix(".part")
            retry(f"download of {local.name}", lambda: gdown.download(id=item.id, output=str(part), quiet=True))
            os.replace(part, local)
            local.chmod(0o444)
    videos = [p for p in folder.iterdir() if p.suffix.lower() == ".mp4" and p.stat().st_size]
    if not videos:
        raise EnhancerError("No MP4 files found. The Drive folder must be shared as 'Anyone with the link'.")
    return sorted(videos, key=lambda p: p.stat().st_size)


def restore(s: Settings) -> int:
    """Bring back finished segments and results from an attached earlier version of this notebook."""
    count = 0
    if not Path(s.inputs).is_dir():
        return 0
    for marker in Path(s.inputs).rglob("run_summary.json"):
        for sub in ("state", "enhanced"):
            for src in (marker.parent / sub).rglob("*"):
                dst = Path(s.work) / sub / src.relative_to(marker.parent / sub)
                if src.is_file() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    count += 1
    return count


def multi_gpu_report(s: Settings, gpus: list[dict]) -> dict:
    cli = (Path(s.repo) / "inference_cli.py").read_text()
    return {"gpus": gpus, "seedvr2_accepts_several_gpus": "--cuda_device" in cli and "_worker_process" in cli,
            "how": "Data parallel. Frames are divided, and every GPU loads its own full copy of the model.",
            "vram_is_pooled": False, "largest_job_must_fit_in_gb": min((g["total_gb"] for g in gpus), default=0),
            "used_here": "One separate SeedVR2 process per GPU, so an error on one GPU does not stop the other."}


# ----------------------------------------------------------------------- media helpers
@functools.lru_cache(maxsize=1)
def vsync() -> str:
    return "-fps_mode" if "-fps_mode" in run(["ffmpeg", "-hide_banner", "-h", "full"]).stdout else "-vsync"


def probe(path) -> dict:
    data = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout)
    v = next((x for x in data["streams"] if x["codec_type"] == "video"
              and not x.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise EnhancerError(f"{Path(path).name} has no video stream")
    r_rate = Fraction(v["r_frame_rate"])
    try:
        avg = Fraction(v["avg_frame_rate"]) or r_rate
    except ZeroDivisionError:
        avg = r_rate
    constant = abs(float(avg / r_rate) - 1) < 0.005
    return {"width": int(v["width"]), "height": int(v["height"]), "constant_fps": constant,
            "fps": r_rate if constant else avg.limit_denominator(1001),
            "duration": float(v.get("duration") or data["format"].get("duration") or 0),
            "audio": sum(x["codec_type"] == "audio" for x in data["streams"]),
            "transfer": v.get("color_transfer"), "primaries": v.get("color_primaries"),
            "space": v.get("color_space"), "codec": v["codec_name"]}


def count_frames(path) -> int:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
               "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path]).stdout
    match = re.search(r"\d+", out)
    return int(match.group()) if match else 0


def readable_frames(path: Path) -> int:
    try:
        return count_frames(path) if path.exists() else 0
    except EnhancerError:
        return 0


def audio_md5(path) -> str:
    return run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-c", "copy", "-f", "md5", "-"]).stdout.strip()


def publish(src: Path, dst: Path) -> Path:
    """Copy to a name that is still free, through a temporary file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    final, n = dst, 2
    while final.exists():
        final, n = dst.with_name(f"{dst.stem}_v{n}{dst.suffix}"), n + 1
    part = final.with_name(final.name + ".part")
    shutil.copyfile(src, part)
    os.rename(part, final)
    return final


def hms(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{max(m, 1)} min"


# --------------------------------------------------------------------------- diagnosis
RULES = [("cuda_oom", r"out of memory|OutOfMemoryError|allocation on device|CUBLAS_STATUS_ALLOC_FAILED"),
         ("disk_full", r"No space left on device|Disk quota exceeded"),
         ("missing_module", r"No module named '([\w.]+)'"),
         ("bad_checkpoint", r"SafetensorError|invalid.*header|GGUF magic|Failed to download required models"),
         ("gpu_fault", r"CUDA error|cuDNN|CUDNN|launch failure|device-side assert|ECC error|fallen off the bus")]


def diagnose(code: int, tail: str) -> tuple[str, str]:
    if code == -999:
        return "stalled", ""
    if code in (-9, 137):
        return "ram_full", ""
    for kind, pattern in RULES:
        if match := re.search(pattern, tail, re.I):
            return kind, match.group(1) if match.groups() else ""
    return "unknown", ""


# --------------------------------------------------------------------------- one video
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


@dataclass
class Clip:
    path: Path
    start: int
    count: int
    context: int = 0
    label: str = ""


@dataclass
class VideoJob:
    source: Path
    s: Settings
    monitor: Monitor
    gpus: list[int]
    state: dict = field(default_factory=dict)

    def __post_init__(self):
        self.digest = sha256(self.source)
        key = json.dumps([self.source.name, self.digest, DIT, self.s.target_short_side, self.s.seed, self.s.context_frames])
        self.key = hashlib.sha1(key.encode()).hexdigest()[:10]
        safe = re.sub(r"[^\w.-]+", "_", self.source.stem)
        self.state_dir = Path(self.s.work) / "state" / f"{safe}-{self.key}"
        self.out_dir = Path(self.s.work) / "enhanced"
        self.local = Path(self.s.temp) / "work" / self.key
        self.local.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.repaired: set[str] = set()
        self.working: dict[str, float] = {}  # seconds per clip without starting up and loading the model
        path = self.state_dir / "state.json"
        self.state = json.loads(path.read_text()) if path.exists() else {}

    def save(self, **changes) -> None:
        with self.lock:
            self.state.update(changes)
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_dir / "state.tmp"
            tmp.write_text(json.dumps(self.state, indent=2))
            os.replace(tmp, self.state_dir / "state.json")

    @property
    def finished(self) -> Path | None:
        path = self.out_dir / self.state["output"] if self.state.get("output") else None
        return path if path and path.exists() else None

    def prepare(self) -> None:
        """Decode the source once to a lossless, constant-rate file that seeks exactly."""
        self.info = probe(self.source)
        if self.info["transfer"] in HDR:
            raise Held("HDR video. SeedVR2 works in 8-bit SDR, so its colours would be wrong.")
        self.fps: Fraction = self.info["fps"]
        self.plain = self.local / "plain.mp4"
        if not self.plain.exists():
            tmp = self.local / "plain.tmp.mp4"
            run(["ffmpeg", "-y", "-v", "error", "-i", self.source, "-map", "0:v:0", "-an",
                 "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_range=tv,format=yuv420p,"
                 "setparams=range=tv:colorspace=smpte170m", vsync(), "cfr", "-r", self.fps,
                 "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-bf", "0", "-g", "30", "-pix_fmt", "yuv420p", tmp])
            os.replace(tmp, self.plain)
        self.frames = count_frames(self.plain)
        if not self.frames:
            raise EnhancerError("No frames could be decoded")
        plain = probe(self.plain)
        self.width, self.height = plain["width"], plain["height"]
        self.short = min(self.width, self.height)
        rate = "" if self.info["constant_fps"] else " (variable, using the average)"
        Log.say(f"  {self.width}x{self.height}, {float(self.fps):.3f} fps{rate}, {self.frames} frames, "
                f"{self.frames / float(self.fps):.1f} s, {self.info['codec']}, {self.info['audio']} audio track(s)")

    def resolutions(self) -> list[int]:
        top = max(self.s.target_short_side, self.short)
        return [top] + [r for r in (1440, 1080, 900, 720) if self.short <= r < top]

    def segment_length(self, resolution: int) -> int:
        """New frames per segment: as many as fit in system RAM, in whole batches so that none is padded."""
        share = (ram_gb()[1] - 3) / len(self.gpus)
        pixels = self.width * self.height * max(1.0, resolution / self.short) ** 2
        most = max(17, min(97, int(3.2e9 * min(1.0, share / 11) / (pixels * 24))))
        lv, context = LEVELS[self.state.get("level", 0)], self.s.context_frames
        step = lv.batch - lv.overlap
        return max(1, (most + context - 1) // step) * step + 1 - context

    # -- one clip on one GPU --------------------------------------------------------
    def command(self, clip: Clip, resolution: int, lv: Level, chunk: int, out: Path) -> list[str]:
        tile, lap = str(lv.tile), str(lv.lap)
        cmd = [sys.executable, "inference_cli.py", str(self.plain), "--output", str(out), "--output_format", "mp4",
               "--video_backend", "ffmpeg", "--model_dir", self.s.models, "--dit_model", DIT,
               "--resolution", str(resolution), "--skip_first_frames", str(clip.start), "--load_cap", str(clip.count),
               "--batch_size", str(lv.batch), "--temporal_overlap", str(lv.overlap), "--uniform_batch_size",
               "--seed", str(self.s.seed), "--color_correction", "lab",
               "--dit_offload_device", "cpu", "--vae_offload_device", "cpu", "--tensor_offload_device", "cpu",
               "--vae_encode_tiled", "--vae_encode_tile_size", tile, "--vae_encode_tile_overlap", lap,
               "--vae_decode_tiled", "--vae_decode_tile_size", tile, "--vae_decode_tile_overlap", lap,
               "--attention_mode", "sdpa"]
        cmd += ["--blocks_to_swap", str(lv.blocks)] if lv.blocks else []
        cmd += ["--swap_io_components"] if lv.swap_io else []
        return cmd + (["--chunk_size", str(chunk)] if chunk else [])

    def attempt(self, cmd: list[str], gpu: int, label: str, limit: float) -> tuple[int, str]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   PYTHONUNBUFFERED="1", SEEDVR2_DTYPE=self.state.get("dtype", ""),
                   SEEDVR2_DIT_DTYPE=self.state.get("dit_dtype", ""), SEEDVR2_SCALED=self.state.get("scaled", ""))
        # If system RAM runs out, Linux should stop this process and not the notebook.
        cmd = ["sh", "-c", 'echo 1000 > /proc/self/oom_score_adj 2>/dev/null; exec "$@"', "sh", *cmd]
        began, tail, killed = time.time(), [], []
        with open(Log.root / f"seedvr2_gpu{gpu}.log", "a", buffering=1) as log:
            log.write(f"\n===== {self.source.name} {label} {time.strftime('%F %T')}\n")
            proc = subprocess.Popen(cmd, cwd=self.s.repo, env=env, text=True, errors="replace",
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            done = threading.Event()

            def watch():  # long GPU phases print nothing, so report on a timer and stop a hung process
                while not done.wait(120):
                    Log.say(f"    GPU{gpu} {label}, {hms(time.time() - began)} | {self.monitor.line()}")
                    if time.time() - began > limit:
                        killed.append(True)
                        proc.kill()
                        return
            threading.Thread(target=watch, daemon=True).start()
            try:
                for line in proc.stdout:
                    log.write(line)
                    if line.strip():
                        tail = (tail + [line.strip()])[-60:]
                proc.wait()
            finally:
                done.set()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        return (-999 if killed else proc.returncode), "\n".join(tail)

    def infer(self, clip: Clip, resolution: int, gpu: int, out: Path) -> float:
        """Run one clip. Known failures are fixed and retried. Returns seconds taken."""
        stats = {g["index"]: g for g in gpu_stats()}
        if gpu not in stats:
            raise EnhancerError(f"GPU {gpu} is no longer available")
        start_level = next(i for i, lv in enumerate(LEVELS) if stats[gpu]["free_gb"] >= lv.min_free_gb)
        expected = self.state.get("test", {}).get("seconds_per_frame_one_gpu", 0) * clip.count
        limit = max(5400.0, 5 * expected)
        while True:
            level_no = max(start_level, self.state.get("level", 0))
            chunk, dtype = self.state.get("chunk", 0), self.state.get("dtype", "")
            lv = LEVELS[level_no]
            out.unlink(missing_ok=True)
            began = time.time()
            code, tail = self.attempt(self.command(clip, resolution, lv, chunk, out), gpu, clip.label, limit)
            if code == 0 and out.exists():
                got = count_frames(out)
                if got != clip.count:
                    raise EnhancerError(f"Expected {clip.count} frames but got {got}")
                if self.looks_right(out, clip):
                    self.save(level=level_no)
                    self.working[clip.label] = sum(phases(tail).values())
                    return time.time() - began
                if dtype == "bfloat16":
                    raise EnhancerError("The enhanced frames do not match the source, even in bfloat16")
                Log.error("corrupt_frames", "retry in bfloat16, which is slower", tail, gpu=gpu, clip=clip.label)
                self.save(dtype="bfloat16")
            else:
                self.repair(*diagnose(code, tail), code, tail, lv, level_no, chunk, clip, gpu, resolution)
            self.wait_for_vram(gpu)

    def repair(self, kind, detail, code, tail, lv, level_no, chunk, clip, gpu, resolution) -> None:
        """Change what caused the failure, or raise when there is nothing safe left to try."""
        where = {"video": self.source.name, "clip": clip.label, "gpu": gpu, "resolution": resolution, "exit": code}
        with self.lock:
            once = f"{kind}:{detail}:{clip.label}"
            if kind == "cuda_oom":
                if level_no + 1 >= len(LEVELS):
                    Log.error(kind, "no safer setting left at this size", tail, **where)
                    raise OutOfMemory(f"CUDA out of memory at {resolution}p with the safest settings")
                nxt = LEVELS[level_no + 1]
                Log.error(kind, f"retry with batch {nxt.batch}, {nxt.blocks} blocks on CPU, {nxt.tile}px tiles", tail, **where)
                self.save(level=max(level_no + 1, self.state.get("level", 0)))
            elif kind == "ram_full":
                smaller = (chunk or clip.count) // 2
                fits = next((i for i in range(level_no, len(LEVELS)) if LEVELS[i].batch < smaller), None)
                if fits is None:
                    raise OutOfMemory("System RAM ran out even with very small chunks")
                Log.error(kind, f"retry in chunks of {smaller} frames, batch {LEVELS[fits].batch}", tail, **where)
                self.save(chunk=min(smaller, self.state.get("chunk") or smaller), level=max(fits, self.state.get("level", 0)))
            elif kind in ("missing_module", "bad_checkpoint", "gpu_fault", "stalled") and once not in self.repaired:
                self.repaired.add(once)
                if kind == "missing_module":
                    package = detail.split(".")[0]
                    if package not in {re.split(r"[<>=]", p)[0] for p in PACKAGES}:
                        Log.error(kind, "unknown package, not installed automatically", tail, **where)
                        raise EnhancerError(f"SeedVR2 needs the Python package '{package}'")
                    Log.error(kind, f"reinstall {package}", tail, **where)
                    run([sys.executable, "-m", "pip", "install", "-q", package])
                elif kind == "bad_checkpoint":
                    Log.error(kind, "check the checkpoint and fetch it again if it is damaged", tail, **where)
                    for name, digest in SHA256.items():
                        path = Path(self.s.models) / name
                        if path.exists() and sha256(path) != digest:
                            path.unlink()
                    checkpoints(self.s)
                else:
                    Log.error(kind, "retry once", tail, **where)
            else:
                Log.error(kind, "stop this video and keep its finished segments", tail, **where)
                raise EnhancerError(f"SeedVR2 stopped ({kind}, exit {code}): {tail[-600:]}")

    def looks_right(self, out: Path, clip: Clip) -> bool:
        """Black, NaN or scrambled frames differ from the source even at 32x32."""
        import numpy as np

        def thumbs(path: Path, first: int):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                                  f"trim=start_frame={first}:end_frame={first + clip.count},setpts=PTS-STARTPTS,"
                                  "setparams=range=tv:colorspace=smpte170m,scale=32:32:flags=area,format=gray",
                                  vsync(), "passthrough", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(-1, 1024).astype(np.int16)
        a, b = thumbs(self.plain, clip.start), thumbs(out, 0)
        return a.shape == b.shape and float(np.abs(a - b).mean(axis=1).max()) < 20

    @staticmethod
    def wait_for_vram(gpu: int, timeout: float = 30) -> None:
        end = time.time() + timeout
        while time.time() < end and any(g["index"] == gpu and g["used_gb"] > 1 for g in gpu_stats()):
            time.sleep(1)

    # -- all GPUs -----------------------------------------------------------------
    def spread(self, clips: list[Clip], resolution: int, on_done=None) -> dict:
        """Every GPU takes clips from one queue until it is empty."""
        queue, errors, timing = list(clips), [], []

        def worker(gpu: int):
            while not self.stop.is_set():
                with self.lock:
                    if not queue:
                        return
                    clip = queue[0]
                    rate = self.state.get("rate", 0)
                    left = self.s.session_hours * 3600 - (time.time() - STARTED)
                    if rate and rate * clip.count * 1.3 + 900 > left:
                        errors.append(Paused(f"Session time is nearly used up, {len(queue)} segments left"))
                        self.stop.set()
                        return
                    queue.pop(0)
                try:
                    local = self.local / f"gpu{gpu}_{clip.path.name}"
                    seconds = self.infer(clip, resolution, gpu, local)
                    part = clip.path.with_name(clip.path.name + ".part")
                    shutil.move(local, part)
                    os.replace(part, clip.path)
                    with self.lock:
                        timing.append((gpu, clip.count, seconds))
                        self.save(rate=seconds / clip.count)
                        if on_done:
                            on_done(clip, gpu, seconds, len(queue))
                except EnhancerError as err:
                    errors.append(err)
                    self.stop.set()
                except Exception as err:  # a bug here must not hang the other GPU
                    Log.error("internal", "stop this video", traceback.format_exc(), video=self.source.name, gpu=gpu)
                    errors.append(EnhancerError(str(err)))
                    self.stop.set()

        self.stop.clear()
        began = time.time()
        threads = [threading.Thread(target=worker, args=(g,)) for g in self.gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:  # a real failure matters more than a pause
            raise next((e for e in errors if not isinstance(e, Paused)), errors[0])
        return {"wall": time.time() - began, "timing": timing}

    # -- step 1: short test ---------------------------------------------------------
    def test(self) -> dict:
        saved = self.state.get("test")
        if saved and (saved.get("skipped") and self.s.skip_test
                      or (self.out_dir / "tests" / saved.get("comparison", "-")).exists()):
            return saved
        if self.s.skip_test:
            resolution = max(self.s.target_short_side, self.short)
            plan = {"resolution": resolution, "segment": self.segment_length(resolution), "skipped": True}
            self.save(test=plan)
            return plan
        count = min(self.s.test_frames, self.frames)
        spots = [0.25, 0.65][:len(self.gpus)] if self.frames >= 4 * count else [0.0]
        for resolution in self.resolutions():
            clips = [Clip(self.local / f"test{i}.mp4", int((self.frames - count) * p), count, label=f"test {i + 1}")
                     for i, p in enumerate(spots)]
            Log.say(f"  Test: {len(clips)} clip(s) of {count} frames at {resolution}p, one per GPU")
            try:
                result = self.spread(clips, resolution)
                break
            except OutOfMemory as err:
                Log.say(f"    {err}")
                self.save(level=0, chunk=0)
        else:
            raise Held("This video does not fit on one GPU without shrinking it below its own size.")

        clip, tests, stem = clips[0], self.out_dir / "tests", self.source.stem
        cmp, still = self.local / "test_compare.mp4", self.local / "test_detail.png"
        self.compare(clip.path, clip.start, count, cmp)
        self.detail(clip.path, clip.start + count // 2, count // 2, still)
        slowest = max(t[2] for t in result["timing"])
        work = max((w for w in self.working.values() if w), default=slowest)
        one, loading = work / count, max(0.0, slowest - work)
        segment = self.segment_length(resolution)
        gpu_seconds = one * self.frames * (1 + self.s.context_frames / segment) + loading * -(-self.frames // segment)
        report = {"resolution": resolution, "segment": segment, "seconds_per_frame_one_gpu": round(one, 2),
                  "estimated_gpu_seconds": round(gpu_seconds), "estimated_wall_seconds": round(gpu_seconds / len(self.gpus)),
                  "seconds_per_gpu": {str(g): round(sec) for g, _, sec in result["timing"]}, "wall_seconds": round(result["wall"]),
                  "peak_vram_gb": dict(self.monitor.peak), "comparison": publish(cmp, tests / f"{stem}_test_compare.mp4").name,
                  "detail": publish(still, tests / f"{stem}_test_detail.png").name}
        self.save(test=report)
        return report

    # -- step 2: full video -----------------------------------------------------------
    def enhance(self) -> Path:
        resolution, segment = self.state["test"]["resolution"], self.state["test"]["segment"]
        seg_dir = self.state_dir / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        plan = []
        for i, start in enumerate(range(0, self.frames, segment)):
            context = min(self.s.context_frames, start)
            plan.append(Clip(seg_dir / f"{i:05d}.mp4", start - context, min(segment, self.frames - start) + context,
                             context, f"segment {i + 1}"))
        todo = [c for c in plan if readable_frames(c.path) != c.count]
        Log.say(f"  {len(plan)} segments, {len(plan) - len(todo)} already done")

        def saved(clip, gpu, seconds, left):
            Log.say(f"  GPU{gpu} saved {clip.label} of {len(plan)}, {seconds / clip.count:.1f} s/frame, {left} waiting")
        if todo:
            self.spread(todo, resolution, saved)

        final = self.local / "final.mp4"
        self.join(plan, final)
        report = self.verify(final)
        out = publish(final, self.out_dir / f"{self.source.stem}_seedvr2-7b_{resolution}p.mp4")
        cmp = self.local / "compare.mp4"
        self.compare(out, 0, min(self.frames, max(1, round(8 * float(self.fps)))), cmp)
        self.save(output=out.name, report=report, comparison=publish(cmp, self.out_dir / f"{out.stem}_compare.mp4").name)
        shutil.rmtree(seg_dir, ignore_errors=True)
        shutil.rmtree(self.local, ignore_errors=True)
        return out

    def tags(self) -> list[str]:
        out = ["-color_range", "tv"]
        for flag, key in (("-colorspace", "space"), ("-color_primaries", "primaries"), ("-color_trc", "transfer")):
            if self.info[key] and self.info[key] not in ("unknown", "reserved"):
                out += [flag, self.info[key]]
        return out

    def join(self, plan: list[Clip], out: Path) -> None:
        """Drop each segment's context frames, encode once, and add the original audio."""
        size = probe(plan[0].path)
        frame = size["width"] * size["height"] * 3 // 2

        def encode(audio: list[str]) -> None:
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                   "-s", f"{size['width']}x{size['height']}", "-framerate", str(self.fps), "-i", "pipe:0",
                   "-i", str(self.source), "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
                   "-c:v", "libx264", "-preset", "medium", "-crf", str(self.s.crf), "-pix_fmt", "yuv420p",
                   *self.tags(), *audio, "-movflags", "+faststart", str(out)]
            err_path = self.local / "join.err"
            with open(err_path, "w") as err:
                enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
                try:
                    for clip in plan:
                        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(clip.path), "-vf",
                                                f"trim=start_frame={clip.context}", vsync(), "passthrough",
                                                "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"], stdout=subprocess.PIPE)
                        while block := dec.stdout.read(frame):
                            enc.stdin.write(block)
                        if dec.wait():
                            raise EnhancerError(f"Could not read {clip.path.name}")
                except BrokenPipeError:
                    pass  # the encoder's own message is reported below
                finally:
                    try:
                        enc.stdin.close()
                    except BrokenPipeError:
                        pass
                    enc.wait()
            if enc.returncode:
                raise EnhancerError(f"Final encode failed: {err_path.read_text()[-600:]}")
        try:
            encode(["-c:a", "copy"])
        except EnhancerError as err:
            if not self.info["audio"]:
                raise
            Log.error("audio_codec", "this audio cannot be copied into MP4, convert it to AAC 256k", str(err))
            encode(["-c:a", "aac", "-b:a", "256k"])

    def verify(self, out: Path) -> dict:
        info, frames, bad = probe(out), count_frames(out), []
        if frames != self.frames:
            bad.append(f"{frames} frames instead of {self.frames}")
        if abs(float(info["fps"] / self.fps) - 1) > 1e-4:
            bad.append(f"{float(info['fps']):.3f} fps instead of {float(self.fps):.3f}")
        if info["audio"] != self.info["audio"]:
            bad.append(f"{info['audio']} audio tracks instead of {self.info['audio']}")
        if sha256(self.source) != self.digest:
            bad.append("the source file changed")
        if bad:
            raise EnhancerError("Output check failed: " + "; ".join(bad))
        audio = "none in source"
        if self.info["audio"]:
            audio = "bit-identical" if audio_md5(out) == audio_md5(self.source) else "converted to AAC"
        return {"size": f"{info['width']}x{info['height']}", "fps": round(float(info["fps"]), 3), "frames": frames,
                "audio": audio, "source_unchanged": True}

    def compare(self, after: Path, start: int, count: int, out: Path) -> None:
        """Side by side: original left, enhanced right."""
        height = 720 if self.height > self.width else 540
        same = "setpts=PTS-STARTPTS,setparams=range=tv:colorspace=smpte170m"
        graph = (f"[0:v]trim=start_frame={start}:end_frame={start + count},{same},scale=-2:{height}:flags=lanczos,setsar=1[a];"
                 f"[1:v]trim=end_frame={count},{same},scale=-2:{height}:flags=lanczos,setsar=1[b];"
                 "[b][a]scale2ref[b2][a2];[a2][b2]hstack=shortest=1,setparams=colorspace=unknown[v]")
        run(["ffmpeg", "-y", "-v", "error", "-i", self.plain, "-i", after, "-filter_complex", graph, "-map", "[v]",
             "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", *self.tags(), "-movflags", "+faststart", out])

    def detail(self, after: Path, before_frame: int, after_frame: int, out: Path) -> None:
        """The centre of one frame at full size, original left and enhanced right."""
        size = probe(after)
        w, h = size["width"], size["height"]
        crop = f"crop={min(w, 720) // 2 * 2}:{min(h, 720) // 2 * 2}"
        graph = (f"[0:v]select=eq(n\\,{before_frame}),scale={w}:{h}:flags=lanczos,{crop},setsar=1[a];"
                 f"[1:v]select=eq(n\\,{after_frame}),{crop},setsar=1[b];[a][b]hstack[v]")
        run(["ffmpeg", "-y", "-v", "error", "-i", self.plain, "-i", after, "-filter_complex", graph, "-map", "[v]",
             "-frames:v", "1", "-update", "1", out])


# ------------------------------------------------------------------------------- batch
def main(s: Settings) -> dict:
    """Never raises: a failed Kaggle version can lose its output, and the output holds the resume data."""
    work = Path(s.work)
    Log.root = work / "logs"
    summary: dict = {"status": "failed", "mode": "full" if s.run_full else "test", "videos": []}

    def write():
        summary["hours"] = round((time.time() - STARTED) / 3600, 2)
        work.mkdir(parents=True, exist_ok=True)
        (work / "run_summary.json").write_text(json.dumps(summary, indent=2))
    write()
    try:
        gpus = gpu_stats()
        used, total = ram_gb()
        for g in gpus:
            Log.say(f"GPU{g['index']} {g['name']}: {g['free_gb']} of {g['total_gb']} GB free")
        Log.say(f"RAM {total - used:.1f} of {total:.1f} GB free")
        if not gpus:
            raise EnhancerError("No GPU found. Set Accelerator to GPU T4 x2.")
        Path(s.temp).mkdir(parents=True, exist_ok=True)
        Log.say(f"Restored {restore(s)} file(s) from an attached earlier run")
        install(s)
        summary["multi_gpu"] = multi_gpu_report(s, gpus)
        summary["checkpoints"] = checkpoints(s)
        Log.say("Checkpoints:", summary["checkpoints"])
        videos = fetch_sources(s)
        with Monitor(Log.root / "gpu_monitor.csv") as monitor:
            batch(videos, s, monitor, [g["index"] for g in gpus], summary, write)
            summary["monitor"] = monitor.summary()
        states = {v["status"] for v in summary["videos"]}
        summary["status"] = ("needs_attention" if states & {"failed", "held"} else "paused" if "paused" in states
                             else "tested" if "tested" in states else "done")
    except Exception as err:
        Log.error("run", "stop", traceback.format_exc())
        summary["error"] = str(err)[-1500:]
    write()
    Log.say("Finished:", summary["status"])
    return summary


def batch(videos, s, monitor, gpus, summary, write) -> None:
    ready = []
    for path in videos:
        Log.say(path.name)
        row = {"video": path.name, "status": "", "output": "", "note": ""}
        summary["videos"].append(row)
        try:
            info = probe(path)
            if s.skip_larger and min(info["width"], info["height"]) >= s.target_short_side:
                row.update(status="skipped", note=f"already {info['width']}x{info['height']}")
                Log.say("  Skipped,", row["note"])
                continue
            job = VideoJob(path, s, monitor, gpus)
            if job.finished:
                row.update(status="done", output=job.finished.name, note="finished in an earlier run")
                continue
            job.prepare()
            if s.upscale_only and job.short >= s.target_short_side:
                row.update(status="skipped", note=f"already {job.width}x{job.height}")
                Log.say("  Skipped,", row["note"])
                continue
            test = job.test()
            if test.get("skipped"):
                Log.say(f"  Going straight to the full video at {test['resolution']}p")
                row.update(status="tested", test=test)
                ready.append((0, job, row))
                continue
            eta = f"about {hms(test['estimated_wall_seconds'])} on {len(gpus)} GPU(s)"
            Log.say(f"  Fits at {test['resolution']}p, {test['seconds_per_frame_one_gpu']} s/frame per GPU, {eta}")
            row.update(status="tested", test=test, note=eta)
            ready.append((test["estimated_gpu_seconds"], job, row))
        except EnhancerError as err:
            record(row, err)
        write()
    if not s.run_full:
        return
    # Videos that need upscaling come before those that already have the target size, and quick ones come first.
    for gpu_seconds, job, row in sorted(ready, key=lambda x: (x[1].short >= s.target_short_side, x[0])):
        Log.say("Enhancing", job.source.name)
        try:
            if gpu_seconds > s.max_gpu_hours_per_video * 3600:
                raise Held(f"Needs about {hms(gpu_seconds)} of GPU work, over the {s.max_gpu_hours_per_video:g} h limit")
            out = job.enhance()
            report = job.state["report"]
            row.update(status="done", output=out.name, report=report,
                       note=f"{report['size']}, {report['fps']} fps, audio {report['audio']}")
            Log.say("  Saved", out.name, "|", row["note"])
        except EnhancerError as err:
            record(row, err)
        write()


def record(row: dict, err: EnhancerError) -> None:
    row.update(status="held" if isinstance(err, Held) else "paused" if isinstance(err, Paused) else "failed", note=str(err)[-800:])
    Log.say(f"  {row['status']}: {row['note']}")
