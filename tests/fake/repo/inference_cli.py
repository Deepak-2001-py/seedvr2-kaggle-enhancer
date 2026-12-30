"""Stand-in for SeedVR2's CLI: same flags, same cv2 reader and ffmpeg writer, plain resize instead of AI."""
import argparse, json, os, subprocess, sys
import cv2, numpy as np
p = argparse.ArgumentParser(); p.add_argument("input")
for f in ("output","output_format","video_backend","model_dir","dit_model","color_correction","dit_offload_device",
          "vae_offload_device","tensor_offload_device","attention_mode"): p.add_argument("--"+f)
for f in ("resolution","skip_first_frames","load_cap","batch_size","temporal_overlap","seed","vae_encode_tile_size",
          "vae_encode_tile_overlap","vae_decode_tile_size","vae_decode_tile_overlap","blocks_to_swap","chunk_size"):
    p.add_argument("--"+f, type=int, default=0)
for f in ("uniform_batch_size","vae_encode_tiled","vae_decode_tiled","swap_io_components"): p.add_argument("--"+f, action="store_true")
a = p.parse_args()
with open(os.environ["FAKE_LOG"], "a") as f: f.write(json.dumps({**vars(a), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}) + "\n")
import time; time.sleep(float(os.environ.get("FAKE_SLEEP", 0.3)))
once = os.environ.get("FAKE_FAULT_ONCE")
if once:
    try: os.close(os.open(once, os.O_CREAT | os.O_EXCL))  # atomic: only one of the two GPUs faults
    except FileExistsError: pass
    else: print("RuntimeError: CUDA error: unspecified launch failure"); sys.exit(1)
if a.vae_decode_tile_size > int(os.environ.get("FAKE_MAX_TILE", 9999)) or a.resolution > int(os.environ.get("FAKE_MAX_RES", 9999)):
    print("Error during processing: CUDA out of memory. Tried to allocate 2.00 GiB"); sys.exit(1)
if (a.chunk_size or int(cv2.VideoCapture(a.input).get(cv2.CAP_PROP_FRAME_COUNT))) > int(os.environ.get("FAKE_MAX_CHUNK", 9999)): os.kill(os.getpid(), 9)
if int(os.path.basename(a.input).split("_")[1]) >= int(os.environ.get("FAKE_CRASH_AT", 10**9)): print("boom"); sys.exit(1)
assert not a.skip_first_frames, "seeking in OpenCV is not exact"
cap = cv2.VideoCapture(a.input); fps = cap.get(cv2.CAP_PROP_FPS); frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = None
for _ in range(frames):
    ok, fr = cap.read()
    if not ok: break
    h, wd = fr.shape[:2]; s = a.resolution / min(h, wd); W, H = round(wd*s)//2*2, round(h*s)//2*2
    fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_CUBIC)
    if os.environ.get("FAKE_BAD_FP16") and os.environ.get("SEEDVR2_DTYPE") != "bfloat16": fr[:] = 0
    if w is None:
        w = subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(fps),"-i","-",
            "-c:v","libx264","-pix_fmt","yuv420p","-preset","medium","-crf","12",a.output],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    w.stdin.write(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).tobytes())
w.stdin.close(); w.wait()
