#!/usr/bin/env python3
"""Check Qwen-sized argmax and scalar readback with about 1 MiB of scores per trial."""
import argparse
from array import array
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import traceback


VOCAB_SIZE = 248_320


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def run(args, path, report):
    from tinygrad import Device, Tensor, dtypes
    import tinygrad

    repo = Path(tinygrad.__file__).resolve().parent.parent
    report["tinygrad_path"] = str(repo)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    report["tinygrad_commit"] = head.stdout.strip() if head.returncode == 0 else None
    if array("f").itemsize != 4 or sys.byteorder != "little":
        raise RuntimeError("This probe requires little-endian float32 input.")

    def read_winner(scores, trial):
        report["trials"].append(trial)
        trial["started_monotonic"] = time.monotonic()
        trial["stage"] = "upload_scores"
        save(path, report)
        tensor = Tensor(scores.tobytes(), dtype=dtypes.float32, device=args.device).reshape(1, VOCAB_SIZE).realize()
        trial["stage"] = "argmax"
        save(path, report)
        selected = tensor.argmax(axis=-1, keepdim=True).realize()
        trial["stage"] = "item"
        save(path, report)
        trial["token_id"] = int(selected.item())
        if "host_argmax" in trial and trial["token_id"] != trial["host_argmax"]:
            report["finite_status"] = "mismatch"
            trial["stage"] = "repeat_item_on_same_tensor"
            save(path, report)
            trial["repeat_item_id"] = int(selected.item())
        trial["finished_monotonic"] = time.monotonic()
        trial["stage"] = "completed"
        return trial["token_id"]

    # The score pattern is built on the host. Every trial independently uploads real f32 bytes.
    base = array("f", (i % 127 - 63 for i in range(VOCAB_SIZE)))
    for winner in (VOCAB_SIZE - 1, 37, 0, VOCAB_SIZE // 2, VOCAB_SIZE - 2, VOCAB_SIZE - 1):
        scores = base[:]
        scores[winner] = 128.0
        reference = scores.index(max(scores))
        trial = {"kind": "finite", "host_argmax": reference}
        observed = read_winner(scores, trial)
        trial["matches"] = observed == reference
        save(path, report)
        print(f"Host expected {reference}, {args.device} returned {observed}", flush=True)
        if not trial["matches"]:
            return 1

    report["finite_status"] = "passed"
    if args.nan_control:
        # No mathematically valid winner exists here. Only record what this backend returns.
        trial = {"kind": "all_nan_control"}
        observed = read_winner(array("f", [float("nan")]) * VOCAB_SIZE, trial)
        trial["returned_vocab_size"] = observed == VOCAB_SIZE
        print(f"All-NaN control returned {observed} (no valid expected token)", flush=True)
    gc.collect()
    Device[args.device].synchronize()
    if report.get("kind") == "control" or getattr(args, "sampling_buffers", False):
        probe = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-sampling-buffers.py")))
        report["sampling_buffers"] = probe["run"](args.device, path.parent / "sampling-buffers", VOCAB_SIZE)
        save(path, report)
        if not all(trial["passed"] for trial in report["sampling_buffers"]):
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("AMD", "CPU"), default="AMD",
                        help="run on the Chestnut Radeon (default) or on the host CPU")
    parser.add_argument("--nan-control", action="store_true", help="also record argmax on an all-NaN input")
    parser.add_argument("--sampling-buffers", action="store_true", help="compare known logits, the actual random draw, and sampling scores")
    parser.add_argument("--runs-dir", type=Path, default=Path.home() / "chestnut-runs/pi-token-check/sessions")
    args = parser.parse_args()
    os.environ["DEV"] = "USB+AMD:LLVM" if args.device == "AMD" else "CPU"
    if args.device == "AMD":
        os.environ.setdefault("CC", "clang-19")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    path = Path(tempfile.mkdtemp(prefix=started.strftime("%Y%m%dT%H%M%SZ-"), dir=args.runs_dir)) / "result.json"
    report = {"status": "running", "finite_status": "incomplete", "width": VOCAB_SIZE,
              "started_utc": started.isoformat(), "device": args.device, "DEV": os.environ["DEV"],
              "CC": os.environ.get("CC"), "nan_control_requested": args.nan_control, "trials": []}
    save(path, report)
    print(f"Result file: {path}", flush=True)
    previous_hook = sys.unraisablehook
    def record_ignored_error(event):
        report.setdefault("ignored_errors", []).append("".join(traceback.format_exception(event.exc_type, event.exc_value, event.exc_traceback)))
        previous_hook(event)

    sys.unraisablehook = record_ignored_error
    try:
        with ExitStack() as resources:
            if args.device == "AMD":
                # The math pilot takes this lock before opening its own GPU worker.
                lock = Path.home() / "chestnut-runs/pi-math-pilot/pilot.lock"
                lock.parent.mkdir(parents=True, exist_ok=True)
                handle = resources.enter_context(lock.open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("An existing Pi pilot or token check holds the GPU lock.") from None
            result = run(args, path, report)
        report["status"] = "completed" if result == 0 else "mismatch"
        if report.get("ignored_errors"):
            report["status"] = "error"
            result = 2
    except Exception:
        report.update(status="error", traceback=traceback.format_exc())
        print(report["traceback"], file=sys.stderr, end="")
        result = 2
    finally:
        sys.unraisablehook = previous_hook
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(path, report)
    print(f"Finite trials: {report['finite_status']}. Result: {path}", flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
