#!/usr/bin/env python3
"""Record this installation's dependency pins locally (not for publication)."""
import json
import os
from pathlib import Path
import subprocess as sp

root = Path(__file__).resolve().parents[1]
repo = Path(os.environ.get("TINYGRAD_DIR", str(Path.home() / "repos/tinygrad"))).expanduser()
gguf = Path(os.environ["QWEN_GGUF"]).expanduser().resolve(strict=True)
tag = os.environ.get("QWEN_HIP_IMAGE", "qwen-hip-resident:local")
def cmd(*args):
    return sp.check_output(args, text=True).strip()
data = dict(
    tinygrad_checkout_commit=cmd("git", "-C", str(repo), "rev-parse", "HEAD"),
    gguf_basename=gguf.name, gguf_bytes=gguf.stat().st_size,
    image_tag=tag, image_id=cmd("docker", "--context", "rootless", "image",
                              "inspect", tag, "--format", "{{.Id}}"))
with (root / "runtime-lock.json").open("x") as lock:
    json.dump(data, lock, indent=2)
