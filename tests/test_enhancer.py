import json, os, shutil, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np, pytest
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
import kaggle_enhancer as E
import quality_check as Q


def ff(*a): subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], check=True)


def make(path, frames=60, rate="30000/1001", size="320x180", audio=("-c:a", "aac"), extra=()):
    """Each frame's brightness encodes its index, so order and drops are detectable."""
    sec = float(Fraction(frames) / Fraction(rate))
    ff("-f", "lavfi", "-i", f"color=black:s={size}:r={rate},format=yuv420p,geq=lum='70+2*N':cb=110:cr=145",
       *(("-f", "lavfi", "-i", "sine=440") if audio else ()), "-t", sec, "-frames:v", frames,
       "-c:v", "libx264", "-crf", "10", *(audio or ()), *extra, path)


def yuv(path):
    i = E.probe(path); n = i["width"] * i["height"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, n * 3 // 2)
    return f[:, :n].mean(1), f[:, n:n + n // 4].mean(1), f[:, n + n // 4:].mean(1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f"{HERE/'fake/bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.log"))
    monkeypatch.setattr(E, "STARTED", time.time())
    monkeypatch.setattr(E, "install", lambda s: None)
    monkeypatch.setattr(E, "checkpoints", lambda s: "test")
    monkeypatch.setattr(E.VideoJob, "segment_length", lambda self, r: 17)
    src = tmp_path / "sources"; src.mkdir()
    s = E.Settings(run_full=True, work=str(tmp_path / "working"), temp=str(tmp_path / "temp"), inputs=str(tmp_path / "input"),
                   sources=str(src), repo=str(HERE / "fake/repo"), target_short_side=360, test_frames=9)
    return src, s, tmp_path


def go(s): 
    r = E.main(s); return {v["video"]: v for v in r["videos"]}, r
def calls(tmp): return [json.loads(l) for l in (tmp / "calls.log").read_text().splitlines()]
def out(s, row): return Path(s.work) / "enhanced" / row["output"]
def errors(s): return [json.loads(l)["kind"] for l in (Path(s.work) / "logs/errors.jsonl").read_text().splitlines()]


def test_full_run_on_two_gpus(env, monkeypatch):
    src, s, tmp = env; a = src / "a.mp4"; make(a, 60); before = E.sha256(a); monkeypatch.setenv("FAKE_SLEEP", "1")
    v, r = go(s); row = v["a.mp4"]
    assert r["status"] == "done", r
    i = E.probe(out(s, row)); assert i["fps"] == Fraction(30000, 1001) and min(i["width"], i["height"]) == 360
    assert E.sha256(a) == before and row["report"]["audio"] == "bit-identical" and E.audio_md5(out(s, row)) == E.audio_md5(a)
    x, y = yuv(a), yuv(out(s, row)); assert len(y[0]) == 60
    for p, q in zip(x, y): assert np.abs(p - q).max() < 2.5
    c = calls(tmp); assert {k["gpu"] for k in c[:2]} == {"0", "1"} == {k["gpu"] for k in c[2:]}
    assert c[0]["batch_size"] == 17 and c[0]["blocks_to_swap"] == 16 and c[0]["dit_offload_device"] == "cpu"
    assert r["multi_gpu"]["vram_is_pooled"] is False and len(r["multi_gpu"]["gpus"]) == 2
    n = len(c); assert go(s)[1]["status"] == "done" and len(calls(tmp)) == n


def test_single_gpu(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4"); monkeypatch.setenv("FAKE_GPUS", "1")
    assert go(s)[1]["status"] == "done" and {c["gpu"] for c in calls(tmp)} == {"0"}


def test_oom_ladder(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4"); monkeypatch.setenv("FAKE_MAX_TILE", "400")
    assert go(s)[1]["status"] == "done" and "cuda_oom" in errors(s)
    assert all(c["vae_decode_tile_size"] == 384 for c in calls(tmp)[-3:])


def test_resolution_fallback_never_below_source(env, monkeypatch):
    src, s, tmp = env; s.target_short_side = 1080; make(src / "a.mp4", 20); monkeypatch.setenv("FAKE_MAX_RES", "900")
    assert "_900p" in go(s)[0]["a.mp4"]["output"]
    monkeypatch.setenv("FAKE_MAX_RES", "100"); make(src / "b.mp4", 21)
    v, r = go(s); assert v["b.mp4"]["status"] == "held" and v["a.mp4"]["status"] == "done"


def test_ram_kill(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4"); monkeypatch.setenv("FAKE_MAX_CHUNK", "10")
    assert go(s)[1]["status"] == "done" and "ram_full" in errors(s)


def test_transient_gpu_fault(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4"); monkeypatch.setenv("FAKE_FAULT_ONCE", str(tmp / "f"))
    assert go(s)[1]["status"] == "done" and errors(s) == ["gpu_fault"]


def test_crash_then_resume_from_attached_version(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4", 90); monkeypatch.setenv("FAKE_CRASH_AT", "60")
    v, r = go(s); assert r["status"] == "needs_attention" and "unknown" in errors(s); n = len(calls(tmp))
    done = len(list((Path(s.work) / "state").rglob("0*.mp4"))); assert done >= 3
    monkeypatch.delenv("FAKE_CRASH_AT")
    shutil.copytree(s.work, tmp / "input/prev"); s.work = str(tmp / "working2"); shutil.rmtree(s.temp)
    assert go(s)[1]["status"] == "done"; assert len(calls(tmp)) - n == 6 - done


def test_pause_before_session_ends(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4", 90); s.run_full = False; assert go(s)[1]["status"] == "tested"
    s.run_full = True; s.session_hours = 0.1; assert go(s)[1]["status"] == "paused"
    s.session_hours = 11; assert go(s)[1]["status"] == "done"


def test_vfr_rotation_noaudio_and_no_overwrite(env):
    src, s, tmp = env
    make(src / "plain.mp4", 30, "30", audio=None)
    ff("-i", src / "plain.mp4", "-vf", "select='not(eq(mod(n,5),2))'", "-fps_mode", "vfr", src / "v.mp4")
    ff("-display_rotation", "90", "-i", src / "plain.mp4", "-c", "copy", src / "rot.mp4")
    mine = Path(s.work) / "enhanced/plain_seedvr2-7b_360p.mp4"; mine.parent.mkdir(parents=True); mine.write_bytes(b"keep")
    v, r = go(s); assert r["status"] == "done", r
    assert mine.read_bytes() == b"keep" and v["plain.mp4"]["output"].endswith("_v2.mp4")
    i = E.probe(out(s, v["rot.mp4"])); assert i["height"] > i["width"]
    assert abs(E.probe(src / "v.mp4")["duration"] - E.probe(out(s, v["v.mp4"]))["duration"]) < 0.1


def test_corrupt_fp16_and_gate(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4", 20); monkeypatch.setenv("FAKE_BAD_FP16", "1"); s.max_gpu_hours_per_video = 0
    assert go(s)[0]["a.mp4"]["status"] == "held" and "corrupt_frames" in errors(s)


def test_no_gpu_still_writes_summary(env, monkeypatch):
    src, s, tmp = env; monkeypatch.setenv("FAKE_GPUS", "0")
    assert E.main(s)["status"] == "failed" and "T4 x2" in json.loads((Path(s.work) / "run_summary.json").read_text())["error"]


def test_patches_fit_the_pinned_seedvr2(tmp_path):
    """Set SEEDVR2_SRC to a checkout of the pinned commit."""
    src = os.environ.get("SEEDVR2_SRC")
    if not src: pytest.skip("SEEDVR2_SRC not set")
    repo = tmp_path / "repo"; shutil.copytree(Path(src) / "src", repo / "src"); E.patch(repo); E.patch(repo)
    assert "DIT_DTYPE" in (repo / "src/core/generation_phases.py").read_text()
    (repo / ".enhancer_patched").unlink()
    with pytest.raises(E.EnhancerError): E.patch(repo)


def test_rmsnorm_overflow_is_fixed(tmp_path):
    torch, src = pytest.importorskip("torch"), os.environ.get("SEEDVR2_SRC")
    if not src: pytest.skip("SEEDVR2_SRC not set")
    x = torch.full((1, 8), 3000.0, dtype=torch.float16)
    def norm(text):
        ns = {}; exec(compile(text, "n", "exec"), ns); return ns["CustomRMSNorm"](8, 1e-6, False)(x)
    text = (Path(src) / "src/models/dit_7b/normalization.py").read_text()
    _, old, new = next(p for p in E.PATCHES if "normalization" in p[0])
    assert norm(text).abs().max() == 0 and torch.allclose(norm(text.replace(old, new)), torch.ones_like(x))


def test_scaled_fp16_is_as_exact_as_float32():
    torch = pytest.importorskip("torch"); F = torch.nn.functional
    text = next(new for _, _, new in E.PATCHES if "def scaled_linear" in new)
    ns = {"torch": torch}; exec(text[text.index("def scaled_linear"):text.index("def match_dit")], ns)
    torch.manual_seed(0); w, b = torch.randn(64, 256) * 0.3, torch.randn(64)
    x = torch.randn(2, 40, 256) * torch.logspace(-3, 6, 40)[None, :, None]; x[..., 7] *= 30  # tokens of very different size
    want, got = F.linear(x, w, b), ns["scaled_linear"](x, w.half(), b)
    assert not torch.isfinite(F.linear(x.half(), w.half())).all(), "plain float16 must overflow here"
    assert ((got - want).norm(dim=-1) / want.norm(dim=-1)).max() < 2e-3
    q, k, v = torch.randn(3, 1, 8, 50, 32); v = v * 1e6
    att = lambda q, k, v: F.scaled_dot_product_attention(q, k, v); want = att(q, k, v)
    assert (ns["scaled_attention"](att, q, k, v) - want).norm() / want.norm() < 2e-3
    big = q * 1e6  # not representable in float16, so the float32 fallback must be used
    assert torch.equal(ns["scaled_attention"](att, big, big, v), att(big, big, v))


def test_segments_are_whole_batches(env, monkeypatch):
    monkeypatch.undo(); src, s, tmp = env; make(src / "a.mp4", 40)
    monkeypatch.setattr(E, "ram_gb", lambda: (1.0, 31.3))
    job = E.VideoJob(src / "a.mp4", s, None, [0, 1])
    for (w, h), res, level, want in (((1024, 576), 1080, 1, 61), ((3840, 2160), 2160, 1, 13), ((3840, 2160), 2160, 4, 17)):
        job.width, job.height, job.short = w, h, min(w, h); job.state["level"] = level
        n = job.segment_length(res); lv = E.LEVELS[level]
        assert n == want and (n + s.context_frames - 1) % (lv.batch - lv.overlap) == 0


def test_small_videos_come_first(env):
    src, s, tmp = env; make(src / "big.mp4", 10, size="640x360"); make(src / "small.mp4", 60); s.skip_larger = False
    assert go(s)[1]["status"] == "done"; log = (Path(s.work) / "logs/run.log").read_text()
    assert log.index("Enhancing small.mp4") < log.index("Enhancing big.mp4")


def test_large_videos_are_skipped(env):
    src, s, tmp = env; make(src / "big.mp4", 10, size="640x360"); make(src / "small.mp4", 20)
    v, r = go(s); assert r["status"] == "done" and v["big.mp4"]["status"] == "skipped" and v["small.mp4"]["status"] == "done"


def test_direct_run_skips_test_and_large_videos(env):
    src, s, tmp = env; make(src / "big.mp4", 10, size="640x360"); make(src / "small.mp4", 60); s.skip_test = s.upscale_only = True
    v, r = go(s); assert r["status"] == "done" and v["big.mp4"]["status"] == "skipped" and v["small.mp4"]["report"]["frames"] == 60
    assert v["small.mp4"]["report"]["audio"] == "bit-identical" and not (Path(s.work) / "enhanced/tests").exists() and len(calls(tmp)) == 4


def test_diagnose():
    assert E.diagnose(1, "torch.OutOfMemoryError: CUDA out of memory")[0] == "cuda_oom"
    assert E.diagnose(1, "ModuleNotFoundError: No module named 'gguf.x'") == ("missing_module", "gguf.x")
    assert E.diagnose(-9, "")[0] == "ram_full" and E.diagnose(1, "zzz")[0] == "unknown"


def test_quality_check(env, monkeypatch):
    src, s, tmp = env; make(src / "a.mp4", 60, size="640x360")
    monkeypatch.setattr(E, "retry", lambda what, fn, **k: None)
    r = Q.main(s, "a.mp4", resolution=720); assert r["status"] == "done", r
    rows = {x["name"]: x for x in r["trials"]}; assert len(rows) == len(Q.TRIALS) and all(x["exit"] == 0 for x in rows.values())
    good = rows["exact"]
    assert good["psnr_vs_source"] > 35 and good["frame_offset"] == 0 and rows["fast"]["psnr_vs_reference"] > 60
    assert (Path(s.work) / "quality/sheet.png").exists()


def test_phase_times():
    log = """[23:59:50.000]  ━━━━━━━━ Phase 1: VAE encoding ━━━━━━━━
[00:00:05.000]  ━━━━━━━━ Phase 2: DiT upscaling ━━━━━━━━
[00:00:35.500] ✅ All upscaling processes completed successfully in 60s"""
    assert E.phases(log) == {"VAE encoding": 15.0, "DiT upscaling": 30.5}
