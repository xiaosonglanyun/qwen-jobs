#!/usr/bin/env python3
"""Keep Qwen on the Pi's Radeon and run local diagnostic jobs in submission order."""
import argparse
import atexit
from contextlib import closing, contextmanager, ExitStack
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(os.environ.get("QWEN_RESIDENT_ROOT", str(Path(__file__).resolve().parents[1] / "resident"))).expanduser().resolve()
PILOT_LOCK = Path.home() / "chestnut-runs/pi-math-pilot/pilot.lock"
DEFAULT_GGUF = Path.home() / "models/qwen3.8-27b-iq4-xs.gguf"


def load_module(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job_path(session, number):
    return session / "jobs" / f"{number:04d}"


def process_is_live(session):
    # A separate lease identifies this exact session even after a restart or PID reuse.
    with (session / "owner.lock").open("rb") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def allocation_timeout_details(exc):
    if not isinstance(exc, TimeoutError):
        return None
    frames = {(frame.f_globals.get("__name__"), frame.f_code.co_qualname): frame
              for frame, _ in traceback.walk_tb(exc.__traceback__)}
    linker = frames.get(("tinygrad.engine.realize", "bufferize_buf")) or frames.get(("tinygrad.runtime.support.hcq2", "bufferize_buf"))
    mapping = frames.get(("tinygrad.runtime.support.memory", "MemoryManager.map_range"))
    waiter = frames.get(("tinygrad.helpers", "wait_cond"))
    if not (linker and mapping and waiter) or waiter.f_locals.get("msg") != "flush_tlb timeout":
        return None

    # All values below are existing host bookkeeping. A failed GPU may no longer answer reads.
    arg = linker.f_locals["b"].arg
    requested = frames["tinygrad.device", "Buffer.__init__"].f_locals
    mapped = mapping.f_locals
    flush = next(frame.f_locals for (module, method), frame in frames.items()
                 if module == "tinygrad.runtime.support.am.ip" and method.endswith(".flush_tlb"))
    wait = waiter.f_locals
    return dict(observed_monotonic=time.monotonic(), buffer_name=arg.name, dtype=arg.dtype.name,
                device=requested["device"], requested_bytes=requested["nbytes"],
                virtual_address=hex(mapped["vaddr"]), mapping_bytes=mapped["size"],
                physical_segment_count=len(mapped["paddrs"]), ip=flush["ip"], vmid=flush["vmid"],
                instance=flush.get("inst"), request_word=flush.get("req"),
                expected_masked_ack=wait["value"], last_masked_ack=wait["val"], timeout_ms=wait["timeout_ms"])


@contextmanager
def board_observer(request, dest):
    if not (request.get("trace_mapping_power") and (request.get("trace_allocations") or request.get("trace_submissions"))):
        yield
        return
    command = [sys.executable, "-u", str(Path(__file__).with_name("chestnut-pi-board-watch.py")),
               "--output", str(dest / "board-timeline.jsonl"), "--parent", str(os.getpid())]
    with (dest / "board-observer.log").open("w") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            if child.returncode:
                print(f"Board observer exited with {child.returncode}. Details: {log.name}", flush=True)


def process_jobs(model, model_api, pilot, session, db, progress):
    while True:
        number, accepting = db.execute("""
            SELECT (SELECT min(id) FROM jobs WHERE state='queued'), state FROM service
        """).fetchone()
        if number is None:
            if accepting == "draining":
                return
            time.sleep(0.4)
            continue
        payload, = db.execute("SELECT request FROM jobs WHERE id=?", (number,)).fetchone()
        request = json.loads(payload)
        dest = job_path(session, number)
        dest.mkdir()
        pilot.write_json(dest / "request.json", request)
        with db:
            db.execute("UPDATE jobs SET state='running' WHERE id=?", (number,))
        def job_progress(phase, **fields):
            progress(phase, job=number, **fields)

        try:
            job_progress("running", kind=request["kind"])
            with board_observer(request, dest):
                result = model.run(job_dir=dest, progress=job_progress, **request)
        except model_api.JobInputError as exc:
            result = {"status": "invalid_request", "error": str(exc)}
        except BaseException as exc:
            try:
                if details := allocation_timeout_details(exc):
                    pilot.write_json(dest / "allocation-error.json", details)
            except Exception as context_error:
                print(f"Allocation context unavailable: {context_error}", file=sys.stderr, flush=True)
            pilot.write_json(dest / "result.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt)
                                                    else "failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
        pilot.write_json(dest / "result.json", result)
        with db:
            db.execute("UPDATE jobs SET state=? WHERE id=?", (result["status"], number))
        print(f"Job {number} finished: {result['status']}  {dest / 'result.json'}", flush=True)
        progress("idle")


def run_service(path, session, db):
    os.environ.setdefault("CC", "clang-19")
    os.environ.update(DEV="USB+AMD:HIP", DEBUG="0", PROFILE="0")
    pilot = load_module("chestnut-pi-math-pilot")
    previous_hook = sys.unraisablehook
    def record_ignored_error(event):
        observed = time.monotonic()
        try:
            frames = [{"function": frame.f_code.co_qualname, "line": lineno, "file": frame.f_code.co_filename}
                      for frame, lineno in traceback.walk_tb(event.exc_traceback)]
            pilot.append_record(session / "driver-errors.jsonl", dict(observed_monotonic=observed,
                                error=f"{event.exc_type.__name__}: {event.exc_value}", frames=frames))
        except Exception:
            pass
        previous_hook(event)
    # Keep installed for the lifetime of this worker, including tinygrad's atexit handlers.
    sys.unraisablehook = record_ignored_error
    display = pilot.TransferDisplay()
    events_path = session / "progress.jsonl"
    events_path.touch()
    last_phase = None
    with events_path.open() as events:
        def progress(phase, **fields):
            nonlocal last_phase
            row = dict(phase=phase, updated=time.monotonic(), **fields)
            pilot.write_json(session / "state.json", row)
            pilot.append_record(events_path, row)
            display.update(events)
            if phase != last_phase and phase not in ("load", "idle"):
                print(f"{phase}  {fields}", flush=True)
            last_phase = phase

        progress("starting")
        final = "failed"
        detail = ""
        try:
            from tinygrad import Device
            from tinygrad.llm.model import amd_custom_kernels_supported
            import slopkernels
            slopkernels.UIR_DIR = ROOT.parent / "generated-kernels"
            gpu = Device["AMD"]
            renderer = type(gpu.renderer).__name__
            if renderer != "HIPRenderer" or not gpu.is_usb or not amd_custom_kernels_supported("AMD"):
                raise RuntimeError(f"Expected Chestnut HIP and eligible AMD kernels, got {renderer}")
            smu = gpu.iface.dev_impl.smu
            m = smu.smu_mod
            cap = smu._send_msg(m.PPSMC_MSG_GetPptLimit,m.POWER_SOURCE_AC<<16,read_back_arg=True,timeout=500)
            if cap != 339: raise RuntimeError(f"Expected unchanged factory ceiling, got {cap} W")
            progress("hip_ready", renderer=renderer, target=str(gpu.renderer.target), factory_ceiling_w=cap)
            model_api = load_module("chestnut-pi-resident-model")
            model = model_api.ResidentModel(pilot, path, session, progress)
            print(f"Qwen is resident. Submit jobs from another Pi shell. Results: {session / 'jobs'}", flush=True)
            progress("idle")
            process_jobs(model, model_api, pilot, session, db, progress)
            final = "stopped"
        except KeyboardInterrupt:
            final, detail = "stopped", "Interrupted from the resident terminal"
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            (session / "error.log").write_text(traceback.format_exc())
            print(f"{detail}\nTraceback: {session / 'error.log'}", flush=True)
        finally:
            with db:
                db.execute("UPDATE service SET state=?", (final,))
                db.execute("UPDATE jobs SET state=? WHERE state='running'",
                           ("failed" if final == "failed" else "interrupted",))
                db.execute("UPDATE jobs SET state='cancelled' WHERE state='queued'")
            progress(final, detail=detail)
    return int(final == "failed")


def serve(args):
    PILOT_LOCK.parent.mkdir(parents=True, exist_ok=True)
    # Register before tinygrad imports. Its device teardown must finish under the GPU lock.
    locks = ExitStack()
    atexit.register(locks.close)
    hardware = locks.enter_context(PILOT_LOCK.open("a"))
    try:
        fcntl.flock(hardware, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("The existing Pi pilot, token check, or resident worker still owns the Radeon.")
    if not args.gguf.is_file():
        raise SystemExit(f"Missing cached model file: {args.gguf}")
    sessions = ROOT / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()), dir=sessions))
    lease = locks.enter_context((session / "owner.lock").open("w"))
    fcntl.flock(lease, fcntl.LOCK_EX)
    (session / "jobs").mkdir()
    with closing(sqlite3.connect(session / "queue.sqlite")) as db:
        db.executescript("""
            CREATE TABLE service(state TEXT NOT NULL);
            INSERT INTO service VALUES ('open');
            CREATE TABLE jobs(id INTEGER PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL);
        """)
        link = ROOT / (session.name + ".link")
        link.symlink_to(session)
        link.replace(ROOT / "latest")
        print(f"Resident session: {session}", flush=True)
        # Keep driver and USB diagnostics, including native writes and device teardown messages.
        print(f"Driver log: {session / 'driver.log'}", flush=True)
        with (session / "driver.log").open("ab") as log:
            sys.stderr.flush()
            os.dup2(log.fileno(), 2)
        return run_service(args.gguf, session, db)


def requested_token_budget(args, session):
    budget = getattr(args, "max_tokens", None)
    if args.command != "generate":
        return budget
    metadata = json.loads((session / "model.json").read_text())
    context_budget = metadata.get("context_generation_budget", False)
    if budget is None:
        return None if context_budget else 4096
    if budget > 4096 and not context_budget:
        raise SystemExit("This already-running worker permits at most 4096 output tokens. Context-sized budgets apply after its next start.")
    return budget


def client(args):
    try:
        session = (ROOT / "latest").resolve(strict=True)
    except FileNotFoundError:
        raise SystemExit("No Pi resident session yet. Start one with 'serve'.") from None
    with closing(sqlite3.connect(session / "queue.sqlite", timeout=10)) as db:
        live = process_is_live(session)
        if args.command == "status":
            state, = db.execute("SELECT state FROM service").fetchone()
            print(f"{session}\nWorker: {'live' if live else 'offline'} ({state if live or state in ('stopped','failed') else 'exited without shutdown record'})")
            if args.job is None:
                path = session / "state.json"
                if path.exists():
                    print(path.read_text().strip())
                for number, status in db.execute("SELECT id,state FROM jobs ORDER BY id DESC LIMIT 8"):
                    print(f"Job {number}: {status}")
            else:
                row = db.execute("SELECT state FROM jobs WHERE id=?", (args.job,)).fetchone()
                if row is None:
                    raise SystemExit(f"No job {args.job} in this session.")
                dest = job_path(session, args.job)
                print(f"Job {args.job}: {row[0]}  {dest}")
                result = dest / "result.json"
                if result.is_file():
                    print(result.read_text().strip())
            return
        if not live:
            raise SystemExit("The last resident worker has exited. Its evidence is still in " + str(session))
        with db:
            if args.command == "stop":
                db.execute("UPDATE service SET state='draining' WHERE state='open'")
                print("Stop requested. The worker will exit after all accepted jobs finish.")
                return
            payload = dict(kind=args.command, prompt=getattr(args, "prompt", None),
                           max_tokens=requested_token_budget(args, session), trace_mapping_power=args.power)
            if getattr(args, "check_readback", False):
                payload["check_readback"] = True
            if getattr(args, "trace_allocations", False):
                payload["trace_allocations"] = True
            if getattr(args, "trace_submissions", False):
                payload["trace_submissions"] = True
            insert = db.execute("""
                INSERT INTO jobs(request,state) SELECT ?, 'queued' FROM service WHERE state='open'
            """, (json.dumps(payload),))
            if not insert.rowcount:
                raise SystemExit("This session has stopped accepting jobs.")
            number = insert.lastrowid
        print(f"Queued job {number}. Results: {job_path(session, number)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("serve", help="load the cached model once and serve jobs").add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    for name, help_text in (("scores", "capture the first two token IDs, logits, and scores"),
                            ("generate", "generate a short answer from the resident model"),
                            ("control", "repeat the independent finite-score and NaN controls on the same GPU")):
        sub = cmd.add_parser(name, help=help_text)
        sub.add_argument("--power", action="store_true", help="sample board power and PCIe link during the job")
        sub.add_argument("--trace-submissions", action="store_true",
                         help="record submitted GPU work and the actual completion counters seen while waiting")
        if name != "control":
            sub.add_argument("--prompt", help="plain single-turn prompt (default: previous pilot's first math question)")
        if name == "generate":
            sub.add_argument("--max-tokens", type=int, metavar="N", help="explicit output budget; default: remaining context, or 4096 on the legacy live worker")
        if name == "scores":
            sub.add_argument("--check-readback", action="store_true",
                             help="verify the same known GPU vector before the prompt and just after each pair of score exports")
            sub.add_argument("--trace-allocations", action="store_true",
                             help="record GPU allocation, free, address mapping and TLB flush calls near the failure")
    cmd.add_parser("status", help="read the latest progress or one job's result").add_argument("job", type=int, nargs="?")
    cmd.add_parser("stop", help="finish all accepted jobs, then release the GPU")
    args = parser.parse_args()
    if args.command == "generate" and args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return serve(args) if args.command == "serve" else client(args)


if __name__ == "__main__":
    raise SystemExit(main())
