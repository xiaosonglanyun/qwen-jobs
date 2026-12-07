#!/usr/bin/env python3
"""Replay the preserved project controller with synthetic sources and a fake model."""
import contextlib
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[1]
SNAPSHOT = BASE / "snapshot/example-deployment"


def load_dispatcher():
    spec = importlib.util.spec_from_file_location(
        "archived_dispatcher", SNAPSHOT / "bundle/chestnut-pi-resident.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value))
    temp.replace(path)


def exercise(root):
    project = root / "example-review"
    project.mkdir()
    shutil.copyfile(SNAPSHOT / "synthetic-review/review.py", project / "review.py")
    with (project / "packets.jsonl").open("w") as packets:
        for i in range(1, 58, 3):
            for paper in "NB":
                source = "\n".join(f"<PARSED TEXT FOR PAGE: {p} / 57>\n"
                    f"Synthetic paper {paper}, page {p}: an injective map has singleton nonempty fibres."
                    for p in range(i, i + 3))
                packets.write(json.dumps({"key": f"{paper}-{i:02}", "pages": list(range(i, i + 3)),
                                          "source": source}) + "\n")
    (project / "literature.md").write_text("Offline fixture. No external citations.\n")
    resident = root / "isolated"
    session = resident / "test-session"
    (session / "jobs").mkdir(parents=True)
    (resident / "latest").symlink_to(session, target_is_directory=True)
    save_json(session / "model.json", {"context": 16384, "context_generation_budget": False})
    db_path = session / "queue.sqlite"
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        db.executescript("CREATE TABLE service(state TEXT NOT NULL); INSERT INTO service VALUES ('open');"
                         "CREATE TABLE jobs(id INTEGER PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL);")
    cli = root / "qwen-hip"
    cli.write_text('#!/bin/sh\nexec "$REPLAY_PYTHON" "$REPLAY_CLIENT" "$@"\n')
    cli.chmod(0o755)
    env = dict(os.environ, QWEN_RESIDENT_ROOT=str(resident),
               REPLAY_PYTHON=sys.executable,
               REPLAY_CLIENT=str(BASE / "bundle/chestnut-pi-resident.py"),
               PYTHONDONTWRITEBYTECODE="1")
    dispatcher = load_dispatcher()
    import time
    original_sleep = time.sleep
    dispatcher.time = SimpleNamespace(sleep=lambda n: original_sleep(min(n, 0.015)), monotonic=time.monotonic)
    seen, errors = [], []

    def fixture_run(*, kind, prompt, job_dir, **kwargs):
        n = int(job_dir.name)
        assert kind == "generate" and kwargs["max_tokens"] == 4096
        seen.append(n)
        if "Reconcile the two drafts" in prompt:
            assert prompt.count("fixture answer #") >= 2
        cap = n in (1, 2)
        return dict(status="ok", answer=f"fixture answer #{n}: clear source, no proof verdict.",
                    finish="token_cap" if cap else "eos", input_tokens=1,
                    first_token_seconds=0, elapsed_seconds=0, tokens=[0] * (1100 if cap else 8))

    def worker():
        try:
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                dispatcher.process_jobs(SimpleNamespace(run=fixture_run),
                                        SimpleNamespace(JobInputError=ValueError),
                                        SimpleNamespace(write_json=save_json),
                                        session, db, lambda *a, **k: None)
        except Exception as e:
            errors.append(e)

    # Real SQLite client, file lease and dispatcher; no model, Docker, or GPU.
    with (session / "owner.lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        controller = """
import contextlib, importlib.util, io, os, runpy, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location('client', os.environ['REPLAY_CLIENT'])
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
sleep = time.sleep
time.sleep = lambda n: sleep(min(n, 0.015))
original_run = subprocess.run
def call(argv, **kwargs):
    if Path(argv[0]).name != 'qwen-hip' or argv[1:3] != ['generate', '--prompt']:
        return original_run(argv, **kwargs)
    assert len(argv) == 4
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        client.client(SimpleNamespace(command='generate', prompt=argv[3], max_tokens=None, power=False))
    return subprocess.CompletedProcess(argv, 0, stdout.getvalue(), '')
subprocess.run = call
runpy.run_path(sys.argv[1], run_name='__main__')
"""
        command = [sys.executable, "-c", controller, str(project / "review.py")]
        try:
            for n in range(2):
                run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=240)
                if run.returncode:
                    raise RuntimeError(run.stdout[-2500:] + run.stderr)
                assert (project / "DONE").is_file() and (project / "digest.md").is_file()
                assert len(seen) == 130, (len(seen), n)
        finally:
            with contextlib.closing(sqlite3.connect(db_path)) as db, db:
                db.execute("UPDATE service SET state='draining'")
            thread.join(10)
    if errors:
        raise errors[0]
    assert not thread.is_alive() and seen == list(range(1, 131))
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs WHERE state='ok'").fetchone() == (130,)
    print("Offline replay passed: 128 planned calls, 2 conditional continuations; FIFO 1–130.")
    print("Comparison consumed both earlier answers; rerun submitted zero additional calls.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="qwen-replay-") as work:
        exercise(Path(work))
