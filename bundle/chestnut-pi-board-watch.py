#!/usr/bin/env python3
"""Sample Chestnut power and downstream PCIe state independently of a GPU job."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import struct
import tempfile
import time


def sample(lib, handle):
    def read(request, address, size):
        buf = (ctypes.c_ubyte * size)()
        count = lib.libusb_control_transfer(handle, 0xC0, request, address, 0, buf, size, 250)
        if count != size:
            raise OSError(f"request {request:#x} address {address:#x}: {count}/{size} bytes")
        return bytes(buf)

    row = {"started": time.monotonic()}
    try:
        row["power_started"] = time.monotonic()
        row["board_mv"], row["board_ma"], row["bob_fault"] = struct.unpack("<HhB", read(0xc0, 0, 5))
    except OSError as exc:
        row["power_error"] = str(exc)
    row["power_finished"] = time.monotonic()
    for key, address in (("ltssm", 0xb450), ("atx_gpio_ctrl", 0xc62f), ("perst_ctrl", 0xb480), ("slot_enable_ctrl", 0xc656)):
        try:
            row[key + "_started"] = time.monotonic()
            row[key] = hex(read(0xe4, address, 1)[0])
        except OSError as exc:
            row[key + "_error"] = str(exc)
        row[key + "_finished"] = time.monotonic()
    row["finished"] = time.monotonic()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, help="stop after this many samples (default: until Ctrl+C)")
    parser.add_argument("--output", type=Path, help="create a new JSONL file at this path")
    parser.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    from tinygrad.runtime.autogen import libusb as lib

    root = Path.home() / "chestnut-runs/pi-board-watch"
    root.mkdir(parents=True, exist_ok=True)
    ctx = ctypes.POINTER(lib.libusb_context)()
    rc = lib.libusb_init(ctypes.byref(ctx))
    if rc != 0:
        raise OSError(f"libusb_init returned {rc}")
    handle = None
    try:
        output = (args.output.open("x", buffering=1) if args.output else
                  tempfile.NamedTemporaryFile("w", dir=root, prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()),
                                              suffix=".jsonl", delete=False, buffering=1))
        with output as log:
            print(f"Board readings: {log.name}", flush=True)
            last_status = None
            count = 0
            while args.samples is None or count < args.samples:
                if args.parent and os.getppid() != args.parent:
                    break
                start = time.monotonic()
                if not handle:
                    handle = lib.libusb_open_device_with_vid_pid(ctx, 0x3801, 0x0001)
                if handle:
                    row = sample(lib, handle)
                    if any(key.endswith("_error") for key in row):
                        lib.libusb_close(handle)
                        handle = None
                else:
                    row = {"started": start, "open_error": "Chestnut unavailable", "finished": time.monotonic()}
                log.write(json.dumps(row) + "\n")
                status = (row.get("ltssm"), row.get("bob_fault"), row.get("atx_gpio_ctrl"),
                          tuple(key for key in row if key.endswith("_error")))
                if count == 0 or status != last_status or count % 20 == 0:
                    print(f"{start:.3f} s  {row.get('board_mv', '?')} mV  PCIe {status[0]}  fault {status[1]}"
                          + (f"  {', '.join(status[3])}" if status[3] else ""), flush=True)
                last_status = status
                count += 1
                if count != args.samples:
                    time.sleep(max(0, start + 0.5 - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if handle:
            lib.libusb_close(handle)
        lib.libusb_exit(ctx)


if __name__ == "__main__":
    main()
