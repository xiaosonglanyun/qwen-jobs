"""Record the Pi process's AMD allocation and mapping calls without querying the hardware."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import functools
import inspect
import itertools
import json
import os
import sys
import threading
import time
from unittest.mock import patch


def allocation_origin():
    # bufferize_buf is also called through a compiled PatternMatcher. Its active Python
    # frame still exposes the original named ALLOC, without re-running any tinygrad op.
    frame = sys._getframe(1)
    for _ in range(32):
        if frame is None:
            break
        if frame.f_code.co_name == "bufferize_buf" and frame.f_globals.get("__name__") in ("tinygrad.engine.realize", "tinygrad.runtime.support.hcq2"):
            b = frame.f_locals["b"]
            return {"link_buffer": str(b.arg.name), "link_dtype": str(b.dtype), "link_site": frame.f_lineno}
        frame = frame.f_back
    return {}


def inputs(name, args):
    if name == "_alloc":
        spec = args["options"]
        return dict(bytes=args["size"], options={key: getattr(spec, key) for key in
                    ("uncached", "cpu_access", "host", "nolru", "external_ptr")}, **allocation_origin())
    if name == "_free":
        storage = args["storage"]
        mapping = getattr(storage.meta, "mapping", None)
        return dict(va=storage.buf, mapped_bytes=getattr(mapping, "size", None))
    if name == "flush_tlb":
        return {"ip": args["ip"], "vmid": args["vmid"]}
    vaddr, size = args["vaddr"], args["size"]
    out = dict(va=vaddr, va_end_exclusive=vaddr + size, bytes=size)
    if name == "map_range":
        parts = args["paddrs"]
        out.update(address_space=str(args["aspace"]), uncached=args.get("uncached", False), snooped=args.get("snooped", False),
                   boot=args.get("boot", False), physical_segment_count=len(parts), first_physical_segments=parts[:2])
        if len(parts) > 2:
            out["last_physical_segment"] = parts[-1]
    return out


@contextmanager
def check_fragments(job_dir, mm, active_map):
    # Find the walker used by this exact map_range implementation. Capture each yielded
    # range once, before tinygrad writes its PTEs. Never read a PTE back from the GPU.
    path = job_dir / "fragment-check.json"
    inspect_walk = getattr(mm.map_range, "__globals__", {}).get("PageTableTraverseContext")
    report = dict(status="running", group_checks=0, mismatched_groups=0, examples=[])
    def save():
        report["updated"] = time.monotonic()
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(path)
        except OSError as exc:
            print(f"Could not save fragment checks: {exc}", file=sys.stderr, flush=True)

    if inspect_walk is None:
        report["status"] = "walker_unavailable"
        save()
        yield
        return
    original = inspect_walk.next
    def checked_groups(ctx, groups, map_id):
        try:
            for row in groups:
                off, _, _, count, coverage = row
                report["group_checks"] += 1
                if off:  # At offset zero both expressions are identical by construction.
                    size = count * coverage
                    cursor = ctx.vaddr
                    legacy = mm._frag_size(cursor + off, size)
                    corrected = mm._frag_size(cursor, size)
                    if legacy != corrected:
                        report["mismatched_groups"] += 1
                        if len(report["examples"]) < 8:
                            report["examples"].append(dict(map_id=map_id, monotonic=time.monotonic(),
                                va=mm.va_base + cursor, cursor_relative_to_va_base=cursor, physical_extent_offset=off,
                                group_bytes=size, pte_count=count, bytes_per_pte=coverage,
                                legacy_fragment=legacy, cursor_fragment=corrected))
                            save()
                yield row
        finally:
            groups.close()

    @functools.wraps(original)
    def walk(ctx, *args, **kwargs):
        groups = original(ctx, *args, **kwargs)
        map_id = active_map.get()
        if map_id is None or not ctx.create_pts or ctx.dev.mm is not mm:
            return groups
        return checked_groups(ctx, groups, map_id)

    save()
    try:
        with patch.object(inspect_walk, "next", walk):
            yield
    finally:
        report["status"] = "closed"
        save()


@contextmanager
def trace_device(job_dir, device):
    filename = job_dir / "allocation-events.jsonl"
    previous = job_dir / "allocation-events.jsonl.1"
    parent = ContextVar("chestnut_allocation_parent", default=None)
    active_map = ContextVar("chestnut_map_range", default=None)
    ids = itertools.count(1)
    # Keep the most recent calls even on long generation runs. Flush each line to the
    # Pi kernel before returning. Only exceptions force a disk sync on the shared bus.
    limit = 1024 * 1024
    output = filename.open("xb")
    missed = False
    lock = threading.RLock()
    def record(fields):
        nonlocal output, missed
        with lock:
            if missed:
                return
            try:
                line = json.dumps(dict(monotonic=time.monotonic(), **fields), separators=(",", ":")).encode() + b"\n"
                if output.tell() + len(line) > limit:
                    output.close()
                    filename.replace(previous)
                    output = filename.open("xb")
                output.write(line)
                output.flush()
                if fields["phase"] == "error":
                    os.fsync(output.fileno())
            except (OSError, ValueError, TypeError) as exc:
                missed = True
                print(f"Allocation trace stopped recording: {exc}", file=sys.stderr, flush=True)

    def wrap(original, name):
        signature = inspect.signature(original)
        @functools.wraps(original)
        def call(*args, **kwargs):
            number = next(ids)
            tags = {"id": number, "parent": parent.get(), "op": name}
            try:
                details = inputs(name, signature.bind(*args, **kwargs).arguments)
            except Exception as exc:
                details = {"metadata_error": str(exc)}
            record(dict(**tags, phase="begin", **details))
            token = parent.set(number)
            map_token = active_map.set(number) if name == "map_range" else None
            try:
                answer = original(*args, **kwargs)
            except BaseException as exc:
                record(dict(**tags, phase="error", error=f"{type(exc).__name__}: {exc}"))
                raise
            finally:
                if map_token is not None:
                    active_map.reset(map_token)
                parent.reset(token)
            details = {"va": answer.buf} if name == "_alloc" and isinstance(getattr(answer, "buf", None), int) else {}
            record(dict(**tags, phase="return", **details))
            return answer
        return call

    try:
        impl = device.iface.dev_impl
        with ExitStack() as hooks:
            hooks.enter_context(check_fragments(job_dir, impl.mm, active_map))
            for obj, name in ((device.allocator, "_alloc"), (device.allocator, "_free"),
                              (impl.mm, "map_range"), (impl.mm, "unmap_range"), (impl.gmc, "flush_tlb")):
                hooks.enter_context(patch.object(obj, name, wrap(getattr(obj, name), name)))
            record(dict(phase="start", device=str(device.device)))
            yield
    finally:
        record(dict(phase="stop"))
        output.close()


@contextmanager
def trace_allocations(job_dir, device_name):
    from tinygrad import Device
    with trace_device(job_dir, Device[device_name]):
        yield
