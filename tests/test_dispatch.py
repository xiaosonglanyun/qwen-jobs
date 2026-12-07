import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

BASE = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / "bundle" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class QueueTest(unittest.TestCase):
    def test_fifo_drains_accepted_requests(self):
        worker = load("chestnut-pi-resident")
        with tempfile.TemporaryDirectory() as td, sqlite3.connect(":memory:") as db:
            session = Path(td)
            (session / "jobs").mkdir()
            db.executescript("""CREATE TABLE service(state TEXT NOT NULL);
              INSERT INTO service VALUES ('draining');
              CREATE TABLE jobs(id INTEGER PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL);""")
            for number in (3, 1, 2):
                db.execute("INSERT INTO jobs VALUES (?, ?, 'queued')",
                           (number, json.dumps({"kind":"generate", "prompt":str(number)})))
            seen = []
            def fake_run(**request):
                seen.append(int(request["prompt"]))
                if request["prompt"] == "1":
                    raise ValueError("fixture rejection")
                return {"status":"ok", "answer":request["prompt"]}
            pilot = SimpleNamespace(write_json=lambda path, value: path.write_text(json.dumps(value)))
            worker.process_jobs(SimpleNamespace(run=fake_run), SimpleNamespace(JobInputError=ValueError),
                                pilot, session, db, lambda *args, **kwargs: None)
            self.assertEqual(seen, [1, 2, 3])
            self.assertEqual(db.execute("SELECT id,state FROM jobs ORDER BY id").fetchall(),
                             [(1,"invalid_request"), (2,"ok"), (3,"ok")])
            self.assertEqual(json.loads((session / "jobs/0003/result.json").read_text())["answer"], "3")

    def test_output_budget(self):
        model = load("chestnut-pi-resident-model")
        self.assertEqual(model.generation_budget("generate", None, 10000, 16384), 6384)
        self.assertEqual(model.generation_budget("generate", 4096, 10000, 16384), 4096)
        with self.assertRaises(model.JobInputError):
            model.generation_budget("generate", 8192, 10000, 16384)

    def test_project_start_barrier_distinguishes_queued_draining_and_idle(self):
        spec = importlib.util.spec_from_file_location("example", BASE / "examples/manuscript_review.py")
        ex = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "latest").mkdir()
            with sqlite3.connect(root / "latest" / "queue.sqlite") as db:
                db.executescript("CREATE TABLE service(state); CREATE TABLE jobs(state);"
                                 "INSERT INTO service VALUES ('open'); INSERT INTO jobs VALUES ('queued');")
                self.assertFalse(ex.worker_is_idle(root))
                db.execute("UPDATE jobs SET state='ok'")
                db.commit()
                self.assertTrue(ex.worker_is_idle(root))
                db.execute("UPDATE service SET state='draining'")
                db.commit()
                self.assertFalse(ex.worker_is_idle(root))

    def test_example_dry_run(self):
        p = subprocess.run([sys.executable, str(BASE / "examples/manuscript_review.py")],
                           capture_output=True, text=True, check=True)
        self.assertIn("independent prompt", p.stdout)
        self.assertIn("<saved answer>", p.stdout)


if __name__ == "__main__":
    unittest.main()
