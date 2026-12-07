#!/usr/bin/env python3
"""Compare Qwen-sized GPU vector exports with known float32 bytes without loading Qwen."""
import argparse
import atexit
from array import array
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback


WIDTH = 248_320


def save(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(path)


def compare(expected, actual):
    if len(actual) != len(expected) or len(actual) % 4:
        raise ValueError(f"Expected {len(expected)} bytes and received {len(actual)}")
    good, got = memoryview(expected).cast("I"), memoryview(actual).cast("I")
    differences = 0
    first = None
    for i, (a, b) in enumerate(zip(good, got)):
        if a != b:
            if first is None:
                first = {"index": i, "expected_hex": f"{a:08x}", "observed_hex": f"{b:08x}"}
            differences += 1
    return {"words": len(got), "mismatched_words": differences, "first_mismatch": first,
            "all_ff": actual.count(255) == len(actual), "observed_sha256": hashlib.sha256(actual).hexdigest()}


def upload_vector(device, raw):
    from tinygrad import Tensor, dtypes
    return Tensor(raw, dtype=dtypes.float32, device=device).reshape(1, len(raw) // 4).realize()


def read_vector(tensor, expected):
    started = time.monotonic()
    actual = tensor.float().flatten().data().cast("B").tobytes()
    finished = time.monotonic()
    return actual, dict(started=started, finished=finished, read_seconds=round(finished-started, 4), **compare(expected, actual))


def retained_reader(device, width, job_dir):
    """Allocate one reference and keep that exact tensor alive across the model's token captures."""
    from tinygrad import Device
    expected = array("f", range(1, width + 1)).tobytes()
    tensor = upload_vector(device, expected)
    Device[device].synchronize()
    digest = hashlib.sha256(expected).hexdigest()

    def sample(label):
        record = {"label": label, "expected_sha256": digest, "started": time.monotonic()}
        try:
            actual, stats = read_vector(tensor, expected)
            record.update(stats)
            record["status"] = "mismatch" if record["mismatched_words"] else "match"
            if record["status"] == "mismatch":
                dest = job_dir / f"reference-{label}.f32"
                dest.write_bytes(actual)
                record["dump"] = dest.name
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}", finished=time.monotonic())
            raise
        finally:
            with (job_dir / "readback.jsonl").open("a") as out:
                out.write(json.dumps(record) + "\n")
        return record
    return sample


def check_vectors(device, result_path):
    """Run in the caller's process. The caller owns the GPU lock and the result directory."""
    from tinygrad import Device

    if sys.byteorder != "little" or array("f").itemsize != 4 or array("I").itemsize != 4:
        raise RuntimeError("This diagnostic requires little-endian 32-bit float and unsigned int arrays")
    result = {"device": device, "width": WIDTH, "status": "running", "stage": "prepare", "reads": []}
    save(result_path, result)
    try:
        expected = {"A": array("f", range(1, WIDTH + 1)).tobytes(),
                    "B": array("f", range(-WIDTH, 0)).tobytes()}
        result["expected_sha256"] = {k: hashlib.sha256(b).hexdigest() for k, b in expected.items()}
        result["stage"] = "upload"
        save(result_path, result)
        started = time.monotonic()
        tensors = {key: upload_vector(device, raw) for key, raw in expected.items()}
        Device[device].synchronize()
        result["upload_and_sync_seconds"] = round(time.monotonic() - started, 4)
        for n, key in enumerate(("A", "B", "A", "B"), 1):
            result["stage"] = f"read_{n}_{key}"
            save(result_path, result)
            # This is the same data export that wrote the four Qwen capture files.
            actual, stats = read_vector(tensors[key], expected[key])
            record = dict(buffer=key, **stats)
            if record["mismatched_words"]:
                dump = result_path.parent / f"read-{n}-{key}.f32"
                dump.write_bytes(actual)
                record["dump"] = dump.name
            result["reads"].append(record)
            save(result_path, result)
            print(f"Read {n} buffer {key}: {record['mismatched_words']}/{WIDTH} differing words, "
                  f"all-FF={record['all_ff']}, {record['read_seconds']:.3f} s", flush=True)
        result["stage"] = "final_sync"
        save(result_path, result)
        tensors.clear()
        Device[device].synchronize()
        result.update(stage="complete", status="mismatch" if any(r["mismatched_words"] for r in result["reads"]) else "passed")
    except Exception:
        result.update(status="error", traceback=traceback.format_exc())
        save(result_path, result)
        raise
    save(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("AMD", "CPU"), default="AMD")
    parser.add_argument("--runs-dir", type=Path, default=Path.home() / "chestnut-runs/pi-vector-check/sessions")
    args = parser.parse_args()
    if args.device == "AMD":
        os.environ.setdefault("CC", "clang-19")
        lock = Path.home() / "chestnut-runs/pi-math-pilot/pilot.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        handle = lock.open("a")
        atexit.register(handle.close)  # Hold through tinygrad's teardown.
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "A Pi GPU job owns the lock. Finish it before running this standalone check.\n")
    os.environ["DEV"] = "USB+AMD:LLVM" if args.device == "AMD" else "CPU"
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    path = Path(tempfile.mkdtemp(prefix=stamp, dir=args.runs_dir)) / "result.json"
    print(f"Result file: {path}", flush=True)
    result = check_vectors(args.device, path)
    print(f"Vector readback {result['status']}. Result file: {path}", flush=True)
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
