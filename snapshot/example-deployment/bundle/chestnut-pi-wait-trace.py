"""Observe the Pi's existing AMD timeline and error reads, without submitting GPU work."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import functools
import itertools
import json
import os
import re
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch


def exception_text(exc):
    return f"{type(exc).__name__}: {exc}" if exc is not None else None


def wait_origin():
    frame = sys._getframe(2)
    origin = {"caller": frame.f_code.co_qualname, "caller_file": frame.f_code.co_filename, "caller_line": frame.f_lineno}
    while frame is not None:
        if frame.f_code.co_qualname == "AMDAllocator._free" and frame.f_globals.get("__name__") == "tinygrad.runtime.ops_amd":
            storage = frame.f_locals["storage"]
            mapping = getattr(getattr(storage, "meta", None), "mapping", None)
            origin.update(free_va=storage.buf, free_mapping_bytes=getattr(mapping, "size", None))
            break
        frame = frame.f_back
    return origin


def preserve_batches(job_dir, wait_row):
    batches = wait_row.get("last_batch") or {}
    saved = {}
    for role in ("last_attempt", "last_return"):
        reference = batches.get(role) or {}
        name = reference.get("manifest")
        if not name or name in saved or not re.fullmatch(r"batch-[0-9]+[.]json", name):
            continue
        try:
            with (job_dir / name).open("rb") as f:
                raw = f.read((4 << 20) + 1)
            if len(raw) > 4 << 20: raise ValueError("manifest exceeds 4 MiB")
            saved[name] = json.loads(raw)
        except (OSError, ValueError) as exc:
            saved[name] = {"retention_error": str(exc)}
    report = {"wait_id": wait_row["id"], "at_wait_entry": batches, "manifests": saved}
    path = job_dir / "wait-first-error-batches.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    tmp.replace(path)


class Wait:
    def __init__(self, number, origin):
        self.lock = threading.RLock()
        self.info = dict(id=number, started=time.monotonic(), target=None, **origin)
        self.samples = {"done": {"reads": 0, "changes": 0}, "transport_error": {"reads": 0, "changes": 0}}
        self.pending = None

    def read(self, kind, view, key):
        with self.lock:
            self.pending = dict(field=kind, index=key, started=time.monotonic())
        try:
            value = view[key]
        except BaseException as exc:
            with self.lock:
                self.info["failed_read"] = dict(**self.pending, finished=time.monotonic(), error=exception_text(exc))
                self.pending = None
            raise
        with self.lock:
            now = time.monotonic()
            stats = self.samples[kind]
            if not stats["reads"]:
                stats.update(first=value, first_at=now)
            elif stats["last"] != value:
                stats.update(changes=stats["changes"] + 1, last_change_at=now)
            stats.update(reads=stats["reads"] + 1, last=value, last_at=now)
            if kind == "done" and value == 0xffffffffffffffff and "first_all_ones_at" not in stats:
                stats["first_all_ones_at"] = now
            self.pending = None
        return value

    def snapshot(self):
        with self.lock:
            return dict(self.info, **{k: v.copy() for k, v in self.samples.items()}, pending_read=self.pending)


class ObservedView:
    def __init__(self, raw, wait, field): self.raw, self.wait, self.field = raw, wait, field
    def __getitem__(self, key): return self.wait.read(self.field, self.raw, key)


class DeviceForWait:
    """Forward the stock _wait_signal receiver, wrapping only error_state.host.view(...)."""
    def __init__(self, dev, wait): self.dev, self.wait = dev, wait
    def __getattr__(self, key): return getattr(self.dev, key)

    @property
    def error_state(self):
        # Follow the same lazy error-buffer and host-view accesses as the original.
        host = self.dev.error_state.host
        def observed_view(*args, **kwargs):
            return ObservedView(host.view(*args, **kwargs), self.wait, "transport_error")
        return SimpleNamespace(host=SimpleNamespace(view=observed_view))


@contextmanager
def trace_wait_device(job_dir, dev, *, batch_snapshot=None):
    from tinygrad.device import Compiled
    stock = dev._wait_signal
    if getattr(stock, "__func__", None) is not Compiled._wait_signal:
        raise RuntimeError("Wait recorder supports the stock tinygrad Compiled._wait_signal on this Pi")
    synchronize, on_hang = dev.synchronize, dev.on_device_hang
    current = ContextVar("chestnut_active_wait", default=None)
    ids = itertools.count(1)
    active = {}
    job_dir = Path(job_dir)
    path = job_dir / "wait-events.jsonl"
    previous = job_dir / "wait-events.jsonl.1"
    output = path.open("xb")
    stop = threading.Event()
    lock = threading.RLock()
    file_lock = threading.RLock()
    write_failed = False

    def emit(event, wait, durable=False, **details):
        nonlocal output, write_failed
        row = dict(event=event, monotonic=time.monotonic(), **wait.snapshot(), **details)
        with file_lock:
            if write_failed: return
            try:
                line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                if output.tell() + len(line) > 2 * 1024 * 1024:
                    output.close()
                    path.replace(previous)
                    output = path.open("xb")
                output.write(line)
                output.flush()
                if durable: os.fsync(output.fileno())
                if event in ("wait_error", "hang_handler_enter", "synchronize_error"):
                    # Keep the earliest failure even if cleanup subsequently rotates the event log.
                    first = job_dir / "wait-first-error.json"
                    if not first.exists():
                        tmp = first.with_suffix(".tmp")
                        tmp.write_bytes(line)
                        tmp.replace(first)
                        if row.get("last_batch"):
                            try: preserve_batches(job_dir, row)
                            except Exception as exc:
                                print(f"Failed to preserve batch manifests: {exc}", file=sys.stderr, flush=True)
            except (OSError, ValueError, TypeError) as exc:
                write_failed = True
                print(f"Wait recorder stopped writing: {exc}", file=sys.stderr, flush=True)

    def watch():
        # This thread inspects Python state only. It persists even the last successful
        # read before a blocked USB call. The polling loop never writes files.
        while not stop.wait(1):
            with lock: waits = tuple(active.values())
            for w in waits:
                if time.monotonic() - w.info["started"] >= 1:
                    emit("still_waiting", w, durable=True)

    @functools.wraps(stock)
    def observe_wait(sig, value, timeout=None):
        w = current.get()
        if w is None: return stock(sig, value, timeout)
        with w.lock: w.info.update(target=value, target_received_at=time.monotonic(), timeout_arg_ms=timeout)
        emit("wait_target", w)
        try:
            return stock.__func__(DeviceForWait(dev, w), ObservedView(sig, w, "done"), value, timeout)
        except BaseException as exc:
            emit("wait_error", w, durable=True, error=exception_text(exc))
            raise

    @functools.wraps(on_hang)
    def observe_hang(*args, **kwargs):
        if (w := current.get()) is not None:
            emit("hang_handler_enter", w, durable=True, preceding_error=exception_text(sys.exc_info()[1]))
        return on_hang(*args, **kwargs)

    @functools.wraps(synchronize)
    def observe_sync(*args, **kwargs):
        number = next(ids)
        origin = wait_origin()
        if batch_snapshot is not None:
            try: origin["last_batch"] = batch_snapshot()
            except Exception as exc: origin["batch_lookup_error"] = exception_text(exc)
        w = Wait(number, origin)
        token = current.set(w)
        with lock: active[number] = w
        try:
            emit("synchronize_begin", w)
            result = synchronize(*args, **kwargs)
        except BaseException as exc:
            emit("synchronize_error", w, durable=True, error=exception_text(exc))
            raise
        else:
            emit("synchronize_return", w)
            return result
        finally:
            with lock: active.pop(number, None)
            current.reset(token)

    worker = threading.Thread(target=watch, name="chestnut-wait-recorder", daemon=True)
    try:
        with ExitStack() as hooks:
            for name, replacement in (("_wait_signal", observe_wait), ("on_device_hang", observe_hang), ("synchronize", observe_sync)):
                hooks.enter_context(patch.object(dev, name, replacement))
            worker.start()
            try: yield
            finally:
                stop.set()
                worker.join()
    finally:
        output.close()


@contextmanager
def trace_waits(job_dir, device_name, *, batch_snapshot=None):
    from tinygrad import Device
    with trace_wait_device(job_dir, Device[device_name], batch_snapshot=batch_snapshot): yield
