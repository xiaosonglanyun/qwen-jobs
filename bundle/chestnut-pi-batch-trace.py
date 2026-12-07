"""Observe actual host HCQ submitter calls in the CPU/USB AMD execution path."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import itertools
import json
import re
import sys
import threading
import time
from unittest.mock import patch
from weakref import ref


@contextmanager
def trace_batches(job_dir, device_name):
    from tinygrad.engine import realize
    from tinygrad.runtime.ops_cpu import CPUProgram
    from importlib.util import find_spec
    if find_spec("tinygrad.codegen.hcq2") is not None:
        from tinygrad.codegen import hcq2
    else:
        from tinygrad.runtime.support import hcq2

    # Capture the runtime invocation even for previously linked graphs and cached CPUProgram instances.
    native = CPUProgram.__call__
    finalize = hcq2._finalize_batch
    compiler_queues = OrderedDict()
    descriptions = OrderedDict()
    counter = itertools.count(1)
    lock = threading.RLock()
    active = {}
    last_attempt = last_return = None
    device_name = str(device_name)
    logpath = job_dir / "batch-events.jsonl"
    out = logpath.open("xb")
    io_failed = False

    def record(event):
        nonlocal out, io_failed
        if io_failed:
            return
        try:
            line = json.dumps(event, separators=(",", ":")).encode() + b"\n"
            if out.tell() + len(line) > 1024 * 1024:
                out.close()
                logpath.replace(logpath.with_suffix(".jsonl.1"))
                out = logpath.open("xb")
            out.write(line)
            out.flush()
        except OSError as exc:
            io_failed = True
            print(f"Batch event trace unavailable: {exc}", file=sys.stderr, flush=True)

    @wraps(finalize)
    def track_compile(ctx, *args, **kwargs):
        sched = finalize(ctx, *args, **kwargs)
        try:
            info = sched.arg.hcq
            if device_name in info.device:
                # HCQInfo retains call names but omits queue labels. Capture the actual scheduler assignments.
                with lock:
                    compiler_queues[id(info)] = (ref(info), tuple(q for _, _, q in ctx.batch))
                    if len(compiler_queues) > 128:
                        compiler_queues.popitem(last=False)
        except Exception as exc:
            with lock:
                record(dict(phase="metadata_error", monotonic=time.monotonic(), error=str(exc)))
        return sched

    def describe(info, program, batch_id):
        key = (id(info), program)
        if cached := descriptions.get(key):
            if cached[0]() is info:
                descriptions.move_to_end(key)
                return cached[1]
            # Python can reuse an expired object's id for new HCQ metadata.
            (job_dir / cached[1]).unlink(missing_ok=True)
            del descriptions[key]
        saved = compiler_queues.get(id(info))
        length = len(info.kernels)
        queues = saved[1] if saved and saved[0]() is info and len(saved[1]) == length else None
        entries = []
        for i, (dev, name, _, _, kernel_key, *_) in enumerate(info.kernels):
            if length > 4096 and 2048 <= i < length-2048:
                continue
            entry = dict(index=i, device=dev, name=re.sub(r"\x1b\[[0-9;]*m", "", str(name))[:240])
            if kernel_key is not None:
                entry["kernel_key"] = kernel_key.hex()
            if queues is not None:
                entry["queue"] = queues[i]
            entries.append(entry)
        name = f"batch-{batch_id:06d}.json"
        path = job_dir / name
        manifest = dict(host_program_key=program, devices=list(info.device), kernel_count=length, operations=entries,
                        omitted_operations=length-len(entries), queues_from_scheduler=queues is not None)
        path.write_text(json.dumps(manifest, separators=(",", ":"))+"\n")
        descriptions[key] = (ref(info), name)
        if len(descriptions) > 12:
            _, (_, prior_name) = descriptions.popitem(last=False)
            (job_dir / prior_name).unlink(missing_ok=True)
        return name

    def snapshot():
        with lock:
            return dict(thread=threading.get_ident(), last_attempt=last_attempt, last_return=last_return, active=list(active.values()))

    @wraps(native)
    def observe(runtime, *args, **kwargs):
        nonlocal last_attempt, last_return
        caller = sys._getframe(1)
        if caller.f_globals is not realize.__dict__ or caller.f_code.co_name != "exec_kernel":
            return native(runtime, *args, **kwargs)
        call = caller.f_locals["call"]
        info = call.arg.hcq
        if info is None or device_name not in info.device:
            return native(runtime, *args, **kwargs)
        with lock:
            seq = next(counter)
            tags = dict(batch=seq, thread=threading.get_ident())
            try:
                program = caller.f_locals["ast"].key.hex()
                ctx = caller.f_locals["ctx"]
                manifest = describe(info, program, seq)
                tags.update(manifest=manifest, kernel_count=len(info.kernels), submitter=runtime.name)
                # Only existing scalar values and frame locals; no device accesses for correlation.
                vals = {str(k):v for k,v in ctx.var_vals.items() if type(v) in (int,bool)}
                extras = dict(host_program_key=program, jit=bool(ctx.jit), scalars=dict(list(vals.items())[:32]))
            except Exception as exc:
                extras = dict(metadata_error=str(exc))
            last_attempt = active[seq] = dict(**tags, phase="host_enter", monotonic=time.monotonic())
            record(dict(**last_attempt, **extras))
        del caller
        try:
            value = native(runtime, *args, **kwargs)
        except BaseException as exc:
            with lock:
                active.pop(seq)
                error = dict(**tags, phase="host_error", monotonic=time.monotonic(), error=f"{type(exc).__name__}: {exc}")
                if last_attempt["batch"] == seq:
                    last_attempt = error
                record(error)
            raise
        with lock:
            active.pop(seq)
            last_return = dict(**tags, phase="host_return", monotonic=time.monotonic())
            if last_attempt["batch"] == seq:
                last_attempt = last_return
            record(last_return)
        return value

    try:
        with patch.object(CPUProgram, "__call__", observe), patch.object(hcq2, "_finalize_batch", track_compile):
            record(dict(phase="start", monotonic=time.monotonic(), device=device_name))
            yield snapshot
    finally:
        with lock:
            record(dict(phase="stop", monotonic=time.monotonic(), **snapshot()))
            out.close()
