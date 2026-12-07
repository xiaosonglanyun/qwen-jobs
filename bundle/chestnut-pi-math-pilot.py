#!/usr/bin/env python3
"""A single-sequence Qwen3.8-27B math pilot on the Pi's stock tinygrad USB/AMD path."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback

MODEL = "qwen3.8:27b"
CONTEXT = 16384
WEIGHT_BYTES = 15_705_861_088


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def append_record(path, data):
    with path.open("a") as output:
        output.write(json.dumps(data) + "\n")


def save_vector(path, tensor):
    # Widen only for export. The GPU's argmax consumes its original score dtype.
    values = tensor.float().flatten().data()
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as out:
        out.write(values.cast("B"))
    temp.replace(path)
    nan_count = pos_inf = neg_inf = 0
    best = best_index = None
    for i, value in enumerate(values):
        if math.isnan(value):
            nan_count += 1
            continue
        if value == math.inf:
            pos_inf += 1
        elif value == -math.inf:
            neg_inf += 1
        if best_index is None or value > best:
            best_index, best = i, value
    return dict(file=path.name, dtype="float32", byteorder=sys.byteorder,
                source_dtype=str(tensor.dtype), count=len(values), nan=nan_count,
                positive_infinity=pos_inf, negative_infinity=neg_inf,
                finite=len(values)-nan_count-pos_inf-neg_inf,
                cpu_argmax=best_index if not nan_count else None)


@contextmanager
def observe_token_scores(model, session, enabled, *, include_uniform=False):
    if not enabled:
        yield None
        return

    from unittest.mock import patch
    from tinygrad import Tensor, TinyJit

    forward = model.forward
    stock_argmax, stock_rand_like = Tensor.argmax, Tensor.rand_like
    current = None

    def traced_forward(*args):
        operands = []
        draws = []
        def capture_draw(tensor, **kwargs):
            draw = stock_rand_like(tensor, **kwargs)
            if sys._getframe(1).f_code is forward.__func__.__code__:
                draws.append((tensor, draw))
            return draw

        def capture(scores, axis=None, keepdim=False):
            caller = sys._getframe(1)
            if caller.f_code is forward.__func__.__code__:
                logits = caller.f_locals.get("logits")
                if not isinstance(logits, Tensor) or logits.shape != scores.shape or scores.shape[0] != 1 or axis != -1:
                    raise RuntimeError("Expected a single batch of model logits and a final vocabulary argmax")
                if include_uniform and (len(draws) != 1 or draws[0][0] is not logits):
                    raise RuntimeError("Expected exactly one random draw from the final logits")
                logits = logits.contiguous()
                scores = scores.contiguous()
                # Preserve the exact buffer consumed by this draw, including its RNG.
                operands.extend((logits, scores))
                if include_uniform:
                    operands.append(draws[0][1])
                Tensor.realize(*operands)
            return stock_argmax(scores, axis=axis, keepdim=keepdim)
        from contextlib import nullcontext
        with patch.object(Tensor, "argmax", capture), (patch.object(Tensor, "rand_like", capture_draw) if include_uniform else nullcontext()):
            selected = forward(*args)
        if len(operands) != (3 if include_uniform else 2):
            raise RuntimeError("Expected one final vocabulary argmax in Transformer.forward")
        return selected, *operands

    def instrumented_jit():
        jit = TinyJit(traced_forward)
        def run(*args):
            nonlocal current
            selected, *current = jit(*args)  # Keep the exact draw's outputs on every JIT replay.
            return selected
        return run

    def record(request, position, token):
        stem = f"{request}.token-{position:02d}"
        path = session / (stem + ".json")
        entry = dict(request=request, position=position, returned_id=int(token),
                     vocab_size=int(model.config.vocab_size), observed=time.monotonic(),
                     status="copying")
        entry["id_in_range"] = 0 <= token < entry["vocab_size"]
        write_json(path, entry)  # Preserve the ID even if copying the vector fails.
        names = ("logits", "scores", "uniform") if include_uniform else ("logits", "scores")
        for name, tensor in zip(names, current, strict=True):
            try:
                entry[name] = save_vector(session / f"{stem}.{name}.f32", tensor)
            except Exception as exc:
                entry[name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"{stem}: {name} capture failed: {exc}", file=sys.stderr, flush=True)
            write_json(path, entry)
        scores = entry["scores"]
        if any("error" in entry[name] for name in names):
            entry["status"] = "copy_error"
        elif not entry["id_in_range"]:
            entry["status"] = "out_of_vocabulary"
        elif scores["cpu_argmax"] is None:
            entry["status"] = "nan_scores"
        else:
            entry["status"] = "match" if token == scores["cpu_argmax"] else "mismatch"
        write_json(path, entry)
        return entry

    with patch.object(model, "prefill_jit", instrumented_jit()), patch.object(model, "rollout_jit", instrumented_jit()):
        yield record


def checked_gc_ack(iface, board, result):
    # Only probe a nominal, fault-clear board over its already-open USB handle.
    if board.get("ltssm") != "0x78" or not 11400 <= board.get("board_mv", 0) <= 12600 or board.get("bob_fault") != 0:
        result.update(status="skipped", reason="power, link or fault reading outside the healthy range, or unavailable")
        return
    pci, adev = iface.pci_dev, iface.dev_impl
    index_reg = adev.reg("regGCVM_INVALIDATE_ENG17_ACK")
    index = index_reg.addr[0]  # Same discovered ASIC/instance dword index as AMDev.rreg().
    base, size = pci.bar_info(5)
    offset = 4 * index
    if (adev.is_vf or adev.gfx.xccs != 1 or index_reg.offset != 0x16ce or index_reg.segment != 0
            or adev.mmio.addr != base or adev.mmio.fmt != "I" or not 0 <= offset <= min(size, adev.mmio.nbytes) - 4):
        result.update(status="skipped", reason="unverified direct Navi 31 BAR5 register mapping")
        return
    result.update(register_dword=index, ack_bus_address=hex(base + offset))

    # USBPCIDevice.read_config uses type-1 reads on 04:00.0. Call its underlying
    # transport to read each dword once (cnt=0), even if the device disappears.
    request = pci.usb.pcie_request
    result["stage"] = "pci_id"
    pci_id = request(0x05, 4 << 24, size=4, cnt=0)
    result["pci_id"] = hex(pci_id)
    if pci_id != 0x744c1002:
        result.update(status="skipped", reason="unexpected PCI identity")
        return
    result["stage"] = "bar5"
    bar5 = request(0x05, (4 << 24) | 0x24, size=4, cnt=0)
    result["bar5_raw"] = hex(bar5)
    if bar5 & 7 or bar5 & ~15 != base or not base:
        result.update(status="skipped", reason="live BAR5 differs from the mapped 32-bit memory BAR")
        return
    result["stage"] = "pci_command"
    command = request(0x05, (4 << 24) | 4, size=4, cnt=0) & 0xffff
    result["pci_command"] = hex(command)
    if command == 0xffff or not command & 2:
        result.update(status="skipped", reason="PCI memory decoding unavailable")
        return
    result["stage"] = "gc_ack"
    raw = request(0x20, base + offset, size=4, cnt=0)
    result.update(status="read", ack_raw=hex(raw), vmid0_bit=raw & 1, all_ones=(raw == 0xffffffff))


@contextmanager
def observe_mapping_power(session, device, enabled, *, check_timeout=False):
    if not (enabled or check_timeout):
        yield
        return

    from unittest.mock import patch
    from tinygrad import Device

    iface = Device[device].iface
    usb = iface.pci_dev.usb.usb
    gmc = iface.dev_impl.gmc
    original = gmc.flush_tlb
    next_sample = 0.
    failed = False

    def sample(event, **details):
        nonlocal next_sample
        row = dict(event=event, started=time.monotonic(), **details)
        for field, address in (("atx_gpio_ctrl", 0xC62F), ("ltssm", 0xB450)):
            try:
                row[field] = hex(usb.control_read(0xE4, 1, value=address, timeout=250)[0])
            except Exception as exc:
                row[field + "_error"] = str(exc)
        try:
            mv, ma, fault = struct.unpack("<HhB", usb.control_read(0xC0, 5, timeout=250))
            row.update(board_mv=mv, board_ma=ma, bob_fault=fault)
        except Exception as exc:
            row["board_read_error"] = str(exc)
        row["finished"] = time.monotonic()
        next_sample = row["finished"] + 10
        try:
            append_record(session / "mapping-power.jsonl", row)
        except OSError as exc:
            print(f"Board snapshot could not be saved: {exc}", file=sys.stderr, flush=True)
        return row

    def observed(ip, vmid, *args, **kwargs):
        nonlocal failed
        if failed or ip != "GC" or vmid != 0:
            return original(ip, vmid, *args, **kwargs)
        if enabled and time.monotonic() >= next_sample:
            sample("before_gc_flush")
        started = time.monotonic()
        try:
            return original(ip, vmid, *args, **kwargs)
        except Exception as exc:
            failed = True
            row = sample("gc_flush_error", flush_started=started, error=f"{type(exc).__name__}: {exc}")
            if check_timeout and isinstance(exc, TimeoutError) and str(exc).startswith("flush_tlb timeout."):
                result = dict(event="gc_ack_checked_read", flush_started=started, board_sample_started=row["started"],
                              started=time.monotonic(), stage="register_mapping")
                try:
                    checked_gc_ack(iface, row, result)
                except Exception as diagnostic:
                    result.update(status="error", error=f"{type(diagnostic).__name__}: {diagnostic}")
                result["finished"] = time.monotonic()
                try:
                    append_record(session / "mapping-power.jsonl", result)
                except OSError as diagnostic:
                    print(f"GC acknowledgment diagnostic could not be saved: {diagnostic}", file=sys.stderr, flush=True)
            raise

    if enabled:
        sample("before_first_prompt")
    with patch.object(gmc, "flush_tlb", observed):
        yield sample if enabled else None


def transfer_reporter(state, phase, total):
    last_report, last_bytes = None, None

    def report(done):
        nonlocal last_report, last_bytes
        now = time.monotonic()
        if done != last_bytes and (last_report is None or done == total or now-last_report >= 2):
            state(phase, bytes_done=done, bytes_total=total)
            last_report, last_bytes = now, done
    return report


def download_weights(url, path, state):
    from tinygrad import helpers

    report = transfer_reporter(state, "download", WEIGHT_BYTES)
    original = helpers.tqdm
    # Stock fetch calls update(f.write(chunk)). Forward those byte counts to the supervisor.
    class DownloadMeter(original):
        def update(self, n=0, close=False):
            super().update(n, close)
            if self.n < WEIGHT_BYTES:
                report(self.n)

    report(0)
    helpers.tqdm = DownloadMeter
    try:
        downloaded = helpers.fetch(url, name=path, allow_caching=True)
    finally:
        helpers.tqdm = original
    if downloaded.stat().st_size == WEIGHT_BYTES:
        report(WEIGHT_BYTES)
    return downloaded


@contextmanager
def observe_weight_upload(state):
    from tinygrad import Tensor
    from tinygrad.llm.gguf import gguf_shard

    original = Tensor.realize
    pending = None
    submitted = 0
    report = None

    def counted(tensor, *args, **kwargs):
        nonlocal pending, submitted, report
        # Only count the stock loader's direct realization of packed weights.
        # Other realizations (including nested ones) still run normally.
        caller = sys._getframe(1)
        if caller.f_code is not gguf_shard.__code__:
            return original(tensor, *args, **kwargs)
        if pending is None:
            weights = caller.f_locals.get("packed")
            if not isinstance(weights, dict) or not weights:
                return original(tensor, *args, **kwargs)
            pending = {id(weight): weight.nbytes() for weight in weights.values()}
            report = transfer_reporter(state, "load", sum(pending.values()))
            report(0)
        value = original(tensor, *args, **kwargs)
        if id(tensor) in pending:
            submitted += pending.pop(id(tensor))
            report(submitted)
        return value

    Tensor.realize = counted
    try:
        yield
    finally:
        Tensor.realize = original


def progress_rows(events):
    while True:
        offset = events.tell()
        line = events.readline()
        if not line.endswith("\n"):
            if line:
                events.seek(offset)  # Finish reading this event after the worker appends its newline.
            return
        yield json.loads(line)


def stopwatch(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class TransferDisplay:
    def __init__(self):
        self.terminal = sys.stdout.isatty()
        self.phase = None
        self.started = None
        self.sample = None

    def draw(self, when, final=False):
        row = self.sample
        done, total = row["bytes_done"], row["bytes_total"]
        elapsed = max(0, when - self.started)
        rate = done / elapsed if elapsed else 0
        eta = "--"
        if done == total:
            eta = "0:00"
        elif rate and not final and when - row["updated"] < 30:
            eta = stopwatch(math.ceil((total - done) / rate))
        speed = f"{rate / 1e6:.1f} MB/s" if rate else "-- MB/s"
        stats = (f"{100 * done // total:3d}% {done/2**30:.2f}/{total/2**30:.2f} GiB  "
                 f"elapsed {stopwatch(elapsed)}  ETA {eta}  {speed}")
        width = 20
        if self.terminal:
            width = max(0, min(width, shutil.get_terminal_size().columns - len(stats) - 4))
        filled = width * done // total
        bar = "[" + "#" * filled + "-" * (width - filled) + "] " if width else ""
        prefix = "\r\033[K" if self.terminal else ""
        print(prefix + bar + stats, end="\n" if final or not self.terminal else "", flush=True)

    def update(self, events, *, live=True):
        changed = False
        for row in progress_rows(events):
            if self.sample is not None and row["phase"] != self.phase:
                self.draw(row["updated"], final=True)
                self.sample = None
            self.phase = row["phase"]
            if source := row.get("gguf_source"):
                print(f"GGUF file ready ({source}). Preparing weights for the Radeon.", flush=True)
            if "bytes_total" not in row:
                continue
            if self.sample is None:
                self.started = row["updated"]
                print("GGUF download to Pi" if self.phase == "download" else "GGUF upload submitted", flush=True)
            self.sample = row
            changed = True
            if row["bytes_done"] == row["bytes_total"]:
                self.draw(row["updated"], final=True)
                self.sample = None
        if self.sample is not None and (changed or self.terminal or not live):
            when = max(self.sample["updated"], time.monotonic()) if live and self.terminal else self.sample["updated"]
            self.draw(when, final=not live)
            if not live:
                self.sample = None


def watch_transfers(session):
    display = TransferDisplay()
    try:
        with (session / "progress.jsonl").open() as events:
            while True:
                summary = _pilot_read_json(session / "summary.json")
                display.update(events, live=not summary)
                if summary or display.phase in ("first_token", "decode", "done", "failed"):
                    print(f"Pilot status: {summary.get('status') or display.phase}", flush=True)
                    if display.started is None:
                        print("This session recorded no transfer byte counts.")
                    return 0
                time.sleep(1)
    except KeyboardInterrupt:
        print()
        return 0
    except OSError as exc:
        print(f"Cannot read session {session}: {exc}", file=sys.stderr)
        return 1


def problem(round_no, long):
    rng = random.Random(f"chestnut-soak:{round_no}")
    if not long:
        a, b, s, k = (rng.randint(-15, 15) for _ in range(4))
        prompt = (f"Case {round_no}: take a={a}, b={b}, s={s}, k={k}. "
                  "Write D_a(M)=RHom(M,Q_p(a)). Use the identity "
                  "D_a(M(b)[s])[k] = D_t(M)[u]. Compute the two integers t and u. "
                  "Give one line exactly of the form ANSWER: t,u using the actual integers.")
        return prompt, (a-b, k-s)
    rows = []
    lines = [f"Arithmetic worksheet {round_no}. For each row, compute S=r+p-d and T=j-p."]
    for i in range(24 + (round_no % 4)*4):
        d = rng.randint(1, 25)
        r, p, j = rng.randint(2*d, 3*d), rng.randint(2*d, 3*d), rng.randint(0, d+1)
        tag = f"{rng.getrandbits(24):06x}"
        rows.append((tag, r+p-d, j-p))
        lines.append(f"Source row {i+1}, tag {tag}, dimension d={d}, twist r={r}, compact twist p={p}, degree j={j}.")
    lines.append("Produce cases numbered 1 through 800, starting at row 1 and cycling through the rows in order. "
                 "For each case print one line: case number | tag | S | T. Use the actual integers and the six-digit tag. "
                 "Start immediately with case 1. Give every line explicitly, without a header, ellipsis or program.")
    return "\n".join(lines), rows


def grade(answer, key, long):
    if not long:
        pairs = re.findall(r"^\s*ANSWER:\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*$", answer, re.M | re.I)
        return {"expected": key, "correct": len(pairs) == 1 and tuple(map(int, pairs[0])) == key}
    rows = re.findall(r"^\s*(\d+)\s*\|\s*([0-9a-f]{6})\s*\|\s*([+-]?\d+)\s*\|\s*([+-]?\d+)\s*$", answer, re.M | re.I)
    seen, correct, prefix = set(), 0, 0
    for index, (number, tag, s, t) in enumerate(rows):
        n = int(number)
        ok = 1 <= n <= 800 and n not in seen and (tag.lower(), int(s), int(t)) == key[(n-1) % len(key)]
        if ok:
            correct += 1
            if n == index+1 and prefix == index:
                prefix += 1
        seen.add(n)
    return {"parsed_lines": len(rows), "correct_unique_rows": correct, "correct_prefix": prefix}


def run_workload(args, session, result, state):
    import tinygrad
    from tinygrad import nn
    from tinygrad.helpers import cache_dir
    from tinygrad.llm.cli import models
    from tinygrad.llm.model import Transformer
    from tinygrad.llm.tokenizer import SimpleTokenizer

    repo = Path(tinygrad.__file__).resolve().parents[1]
    def git(*argv):
        return subprocess.check_output(["git", "-C", str(repo), *argv], text=True).strip()
    result.update(commit=git("rev-parse", "HEAD"), tracked_changes=git("status", "--porcelain", "--", "tinygrad"),
                  tinygrad_path=str(repo), model=MODEL, context=CONTEXT, target_decode_minutes=args.minutes,
                  environment={k: os.getenv(k) for k in ("DEV","CC","DEBUG","PROFILE","AM_POWER_LIMIT","AM_PERF_LEVEL")})
    if args.trace_token_scores:
        result.update(target_decode_minutes=None, token_score_trace=[])
    (session / "generate-source.txt").write_text(inspect.getsource(Transformer.generate))
    write_json(session / "run.json", result)
    url = models[MODEL]
    state("download")
    if args.gguf:
        path = Path(args.gguf).expanduser().resolve()
        source = "provided file"
    else:
        folder = Path(cache_dir) / "downloads"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / hashlib.md5(url.encode()).hexdigest()
        source = "cached on Pi"
        if not path.is_file():
            if shutil.disk_usage(folder).free < WEIGHT_BYTES:
                raise ValueError(f"The model needs 14.63 GiB free in {folder}; use --gguf for a file on another disk.")
            path = download_weights(url, path, state)
            source = "downloaded"
    if path.stat().st_size != WEIGHT_BYTES:
        raise ValueError(f"Expected {WEIGHT_BYTES:,} bytes for the pinned IQ4_XS GGUF; check {path}.")
    state("load", gguf_source=source)
    with observe_weight_upload(state):
        model, kv = Transformer.from_gguf(path, max_context=CONTEXT)
    tok = SimpleTokenizer.from_gguf_kv(kv)
    device = nn.state.get_parameters(model)[0].device
    result.update(gguf=str(path), model_name=kv.get("general.name"), gguf_type=kv.get("general.file_type"),
                  parameter_device=str(device), actual_context=model.max_context)
    if str(device).split(":")[0] != "AMD" or model.max_context != CONTEXT or kv.get("general.name") != "Qwen3.8-27B":
        raise ValueError(f"Unexpected model/device/context: {result['model_name']}, {device}, {model.max_context}")
    write_json(session / "run.json", result)
    del kv
    first_ever = None
    started = time.monotonic()
    result.update(requests=0, total_tokens=0, decode_seconds=0., long_qualified=0, controls_correct=0, controls=0,
                  max_intertoken_gap_seconds=0., gaps_at_least_30s=0)

    def request(round_no, kind):
        nonlocal first_ever
        long = kind == "long"
        label = f"{round_no:02d}-{kind}"
        prompt, key = problem(round_no, long)
        # Qwen's single-turn, non-thinking form keeps answers directly gradable.
        rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        (session / f"{label}.prompt.txt").write_text(rendered)
        ids = tok.encode(rendered)
        n_in = len(ids)  # stock generate mutates its input
        cap = 2 if args.trace_token_scores else (4096 if long else 192)
        if n_in+cap >= CONTEXT:
            raise ValueError("Prompt and requested completion exceed model context")
        state("first_token", request=label, input_tokens=n_in, total_tokens=result["total_tokens"])
        begin = last_report = time.monotonic()
        first = None
        previous = None
        max_gap = 0.
        count = 0
        reason = "context_end"
        decoder = tok.stream_decoder()
        reply_path = session / f"{label}.answer.txt"
        with reply_path.open("w") as reply, observe_token_scores(model, session, args.trace_token_scores) as record_scores:
            for token in itertools.islice(model.generate(ids, temperature=0.0), cap):
                now = time.monotonic()
                count += 1  # includes an EOS if the normal generator returned one
                if previous is not None:
                    gap = now-previous
                    max_gap = max(max_gap, gap)
                    result["max_intertoken_gap_seconds"] = max(gap, result["max_intertoken_gap_seconds"])
                    if gap >= 30:
                        result["gaps_at_least_30s"] += 1
                        append_record(session / "gaps.jsonl", {"request": label, "returned_token": count, "gap_seconds": gap})
                previous = now
                if first is None:
                    first = now
                if first_ever is None:
                    first_ever = now
                    result["seconds_to_first_token_since_worker_start"] = round(now-result["worker_started_monotonic"], 2)
                if record_scores is not None:
                    state("score_capture", request=label, position=count, returned_id=int(token))
                    if sample_board is not None:
                        sample_board("token_returned", request=label, position=count, returned_id=int(token))
                    entry = record_scores(label, count, token)
                    result["token_score_trace"].append(entry)
                    print(f"{label} token {count}: id={token}, score check={entry['status']}", flush=True)
                    if not entry["id_in_range"]:
                        reason = "out_of_vocabulary"
                        break
                end = tok.is_end(token)
                if not end:
                    reply.write(decoder(token))
                if count == 1 or now-last_report >= 5:
                    reply.flush()
                    state("decode", request=label, tokens=count, total_tokens=result["total_tokens"]+count)
                    last_report = now
                if end or count == cap:
                    reason = "eos" if end else "token_cap"
                    break
            reply.write(decoder())
        if first is None:
            raise RuntimeError(f"{label} ended without a sampled token")
        decode_s = now-first
        math_score = None if args.trace_token_scores else grade(reply_path.read_text(), key, long)
        rec = dict(request=label, prompt_tokens=n_in, returned_tokens=count, finish=reason, math=math_score,
                   max_intertoken_gap_seconds=round(max_gap, 3),
                   first_token_seconds=round(first-begin, 3), decode_seconds=round(decode_s, 3),
                   decode_tok_s=round((count-1)/decode_s, 2) if decode_s else None)
        append_record(session / "requests.jsonl", rec)
        result["requests"] += 1
        result["total_tokens"] += count
        result["decode_seconds"] += decode_s
        if args.trace_token_scores:
            print(f"{label}: captured {count} returned token(s); see token JSON in {session}", flush=True)
            return
        if long:
            result["long_qualified"] += int(count >= 3072 and n_in+count >= 3500)
        else:
            result["controls"] += 1
            result["controls_correct"] += int(math_score["correct"])
        print(f"{label}: {count} tokens, {rec['decode_tok_s']} tok/s, math {math_score}", flush=True)

    with observe_mapping_power(session, device, args.trace_mapping_power) as sample_board:
        if args.trace_token_scores:
            request(1, "short")
            captures = result["token_score_trace"]
            if len(captures) != 2 or any(row["status"] != "match" for row in captures):
                result["status"] = "token_score_trace_incomplete_or_discrepant"
                return 3
            result["status"] = "two_token_scores_match"
            return 0
        for round_no in range(1, 25):
            request(round_no, "short")
            request(round_no, "long")
            if round_no >= 2 and result["decode_seconds"] >= args.minutes * 60:
                break
        request(round_no+1, "final-check")
    result.update(elapsed_from_first_token=round(time.monotonic()-first_ever, 2),
                  inference_wall_seconds=round(time.monotonic()-started, 2),
                  decode_seconds=round(result["decode_seconds"], 3))
    qualified = result["long_qualified"] >= 2 and result["decode_seconds"] >= args.minutes * 60
    result["exposure_met"] = qualified
    if result["gaps_at_least_30s"]:
        result["status"] = "completed_with_long_token_gaps"
        return 4
    result["status"] = "completed_without_observed_stall" if qualified else "insufficient_decode_exposure"
    return 0 if qualified else 3


def worker(args):
    session = args.worker_dir
    result = {"worker_started_monotonic": time.monotonic()}
    latest = {}
    def state(phase, **fields):
        nonlocal latest
        latest = dict(phase=phase, updated=time.monotonic(), **fields)
        write_json(session / "state.json", latest)
        append_record(session / "progress.jsonl", latest)
    state("setup")
    try:
        code = run_workload(args, session, result, state)
    except Exception as exc:
        result.update(status="worker_error", phase_at_error=latest, error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        code = 1
    write_json(session / "result.json", result)
    state("failed" if code == 1 else "done")
    return code

def _pilot_read_json(path):
    import json
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _pilot_proc_kib(path, name):
    try:
        with open(path) as stream:
            for line in stream:
                if line.startswith(name + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _pilot_stop_worker(child):
    import os, signal, subprocess
    if child.poll() is not None:
        return
    for sig, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(child.pid, sig)
            child.wait(timeout=grace)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def supervise(args):
    import fcntl, json, os, signal, subprocess, sys, tempfile, time
    from pathlib import Path

    sessions = Path.home() / "chestnut-runs" / "pi-math-pilot" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    with (sessions.parent / "pilot.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another Pi math pilot is already running.", file=sys.stderr)
            return 2

        session = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()), dir=sessions))
        print(f"Session {session}\nWorker log {session / 'server.log'}", flush=True)
        env = os.environ.copy()
        env.setdefault("CC", "clang-19")
        env.update(DEV="USB+AMD:LLVM", DEBUG="0", PROFILE="0", PYTHONUNBUFFERED="1")
        command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker-dir", str(session)]
        phase_limits = {"first_token": 1800, "decode": 120, "score_capture": 120, "done": 120, "failed": 120}
        started = time.monotonic()
        child = None
        state = {}
        reason = ""
        supervisor_status = "worker_exited"
        peak_rss = min_available = None
        exit_code = 1
        try:
            with (session / "server.log").open("w") as log, (session / "progress.jsonl").open("a+") as events:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                previous_phase = None
                next_print = started
                display = TransferDisplay()
                while child.poll() is None:
                    now = time.monotonic()
                    state = _pilot_read_json(session / "state.json") or state
                    display.update(events)
                    phase = state.get("phase", "setup")
                    idle = now - state.get("updated", started)
                    rss = _pilot_proc_kib(f"/proc/{child.pid}/status", "VmHWM")
                    available = _pilot_proc_kib("/proc/meminfo", "MemAvailable")
                    if rss is not None:
                        peak_rss = max(peak_rss or 0, rss)
                    if available is not None:
                        min_available = min(available, min_available) if min_available is not None else available
                    if "bytes_total" not in state and (phase != previous_phase or now >= next_print):
                        fields = ("request", "request_id", "case", "task", "round", "tokens", "generated",
                                  "generated_tokens", "completion_tokens", "total_tokens")
                        details = " ".join(f"{key}={str(state[key])[:64]}" for key in fields if key in state)
                        print(f"{now-started:6.0f}s  {phase}  {details}", flush=True)
                        previous_phase, next_print = phase, now + 30
                    limit = phase_limits.get(phase, 7200)
                    if idle >= limit:
                        reason = f"No worker progress report for {limit} seconds in phase {phase}."
                        supervisor_status, exit_code = "watchdog", 124
                        break
                    time.sleep(1)
                if not reason:
                    exit_code = child.wait()
                    display.update(events, live=False)
                    if exit_code < 0:
                        sig = -exit_code
                        reason = f"Worker terminated by signal {signal.Signals(sig).name}. Cause unverified."
                        exit_code = 128 + sig
        except KeyboardInterrupt:
            supervisor_status, reason, exit_code = "interrupted", "Interrupted by user.", 130
        except OSError as error:
            supervisor_status, reason, exit_code = "supervisor_error", str(error), 1
        finally:
            if child is not None:
                _pilot_stop_worker(child)

        state = _pilot_read_json(session / "state.json") or state
        result = _pilot_read_json(session / "result.json")
        summary = {**_pilot_read_json(session / "run.json"), **result}
        if not result and not reason:
            reason = "Worker exited without a readable result.json. See server.log."
        if not result and exit_code == 0:
            exit_code = 1
        if supervisor_status != "worker_exited":
            if "status" in summary:
                summary["worker_status"] = summary["status"]
            summary["status"] = supervisor_status
        elif not result:
            summary["status"] = "worker_failed"
        summary.update(supervisor_status=supervisor_status, exit_code=exit_code,
                       worker_returncode=child.returncode if child else None, last_state=state,
                       elapsed_seconds=round(time.monotonic()-started, 2), peak_worker_rss_kib=peak_rss,
                       min_system_available_kib=min_available)
        if reason:
            summary["supervisor_message"] = reason
            print(reason, flush=True)
        out = session / "summary.json"
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        temp.replace(out)
        print(f"Outcome {summary.get('status', 'finished')} (exit {exit_code})\nSummary {out}", flush=True)
        return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", help="existing pinned Qwen3.8-27B IQ4_XS file; otherwise fetch the stock alias")
    parser.add_argument("--minutes", type=float, default=15,
                        help="minimum active decode minutes (default 15); finishes the current round")
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--watch", type=Path, metavar="SESSION", help="watch an existing pilot's transfer timers")
    parser.add_argument("--trace-mapping-power", action="store_true",
                        help="sample board power and link before the first prompt, during GC memory mapping, and on the first GC flush error")
    parser.add_argument("--trace-token-scores", action="store_true",
                        help="run the first prompt for up to two tokens and save each token ID, logits, actual sampling scores, and CPU comparison")
    args = parser.parse_args()
    if args.watch is not None:
        return watch_transfers(args.watch)
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("--minutes must be positive")
    return worker(args) if args.worker_dir else supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
