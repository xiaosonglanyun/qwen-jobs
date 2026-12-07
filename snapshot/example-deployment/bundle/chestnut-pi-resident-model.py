"""Model owner for the Chestnut Pi resident diagnostics runner."""
from contextlib import closing, ExitStack, nullcontext
from pathlib import Path
import runpy
import subprocess
import time
from types import SimpleNamespace


class JobInputError(ValueError):
    """The job parameters can be rejected before starting inference."""


def generation_budget(kind, requested, input_tokens, context):
    remaining = context - input_tokens
    if remaining < 1:
        raise JobInputError(f"Input ({input_tokens} tokens) leaves no output space in context {context}")
    if requested is None:
        requested = 2 if kind == "scores" else remaining
    if type(requested) is not int or requested < 1:
        raise JobInputError("Select a positive output budget")
    if kind == "scores" and requested != 2:
        raise JobInputError("The scores diagnostic captures exactly two token positions unless generation ends early")
    if requested > remaining:
        raise JobInputError(f"Input ({input_tokens} tokens) and output budget ({requested}) exceed context {context}")
    return requested


def format_prompt(prompt):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class ResidentModel:
    def __init__(self, pilot, path: Path, session: Path, progress):
        import tinygrad
        from tinygrad import nn
        from tinygrad.llm.model import Transformer
        from tinygrad.llm.tokenizer import SimpleTokenizer

        self.pilot = pilot
        path = path.expanduser().resolve()
        if path.stat().st_size != pilot.WEIGHT_BYTES:
            raise ValueError(f"Expected the {pilot.WEIGHT_BYTES:,}-byte Qwen IQ4_XS GGUF at {path}")
        repo = Path(tinygrad.__file__).resolve().parents[1]
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                text=True, capture_output=True, check=True).stdout.strip()
        progress("load", gguf_source="provided file")
        started = time.monotonic()
        with pilot.observe_weight_upload(progress):
            self.model, kv = Transformer.from_gguf(path, max_context=pilot.CONTEXT)
        self.device = nn.state.get_parameters(self.model)[0].device
        if (str(self.device).split(":")[0] != "AMD" or self.model.max_context != pilot.CONTEXT
                or kv.get("general.name") != "Qwen3.8-27B"):
            raise ValueError(f"Unexpected model/device/context: {kv.get('general.name')}, {self.device}, {self.model.max_context}")
        self.tokenizer = SimpleTokenizer.from_gguf_kv(kv)
        self.metadata = dict(model=kv["general.name"], gguf=str(path), context=self.model.max_context,
                             device=str(self.device), commit=commit, context_generation_budget=True, load_seconds=round(time.monotonic()-started, 3))
        pilot.write_json(session / "model.json", self.metadata)

    def run(self, kind, job_dir: Path, progress, *, prompt=None, max_tokens=None, trace_mapping_power=False, check_readback=False,
            trace_allocations=False, trace_submissions=False):
        with ExitStack() as hooks:
            if trace_submissions:
                batch = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-batch-trace.py")))
                waits = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-wait-trace.py")))
                batch_snapshot = hooks.enter_context(batch["trace_batches"](job_dir, self.device))
                hooks.enter_context(waits["trace_waits"](job_dir, self.device, batch_snapshot=batch_snapshot))
            if trace_allocations:
                trace = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-allocation-trace.py")))
                hooks.enter_context(trace["trace_allocations"](job_dir, self.device))
                # A reference-baseline allocation can fail before generation begins.
                sampler = hooks.enter_context(self.pilot.observe_mapping_power(job_dir, self.device, trace_mapping_power, check_timeout=True))
                board_watch = nullcontext(sampler)
            else:
                board_watch = self.pilot.observe_mapping_power(job_dir, self.device, trace_mapping_power)
            return self._run_job(kind, job_dir, progress, prompt=prompt, max_tokens=max_tokens,
                                 trace_mapping_power=trace_mapping_power, check_readback=check_readback, board_watch=board_watch)

    def _run_job(self, kind, job_dir, progress, *, prompt, max_tokens, trace_mapping_power, check_readback, board_watch):
        if check_readback and kind != "scores":
            raise JobInputError("Paired reference reads require a scores job")
        if kind == "control":
            if prompt is not None or max_tokens is not None:
                raise JobInputError("The control diagnostic takes no prompt or token budget")
            control = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-token-check.py")))
            report = dict(kind=kind, width=control["VOCAB_SIZE"], device=str(self.device), finite_status="incomplete",
                          nan_control_requested=True, trials=[])
            path = job_dir / "control.json"
            progress("control")
            with board_watch:
                code = control["run"](SimpleNamespace(device=self.device, nan_control=True), path, report)
            report["status"] = "ok" if code == 0 else "discrepancy"
            self.pilot.write_json(path, report)
            return report
        if kind not in ("scores", "generate"):
            raise JobInputError(f"Unknown diagnostic {kind!r}")
        if prompt is None:
            prompt, _ = self.pilot.problem(1, False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise JobInputError("The prompt must contain text")
        rendered = format_prompt(prompt)
        ids = self.tokenizer.encode(rendered)
        n_in = len(ids)
        context_budget = kind == "generate" and max_tokens is None
        max_tokens = generation_budget(kind, max_tokens, n_in, self.model.max_context)

        (job_dir / "prompt.txt").write_text(rendered)
        # On the Pi revision, a start position of zero resets the conv/recurrent state and
        # causes attention to overwrite its cache as it consumes this fresh prompt.
        self.model._cached_tokens.clear()
        if self.model.get_start_pos(ids) != 0:
            raise RuntimeError("The model did not return to prompt position zero")
        vocab = int(self.model.config.vocab_size)
        self.pilot.write_json(job_dir / "inference.json", dict(kind=kind, input_tokens=n_in, max_tokens=max_tokens,
                              temperature=0.0, start_position=0, trace_mapping_power=trace_mapping_power, check_readback=check_readback))
        read_reference = None
        reference_reads = []
        if check_readback:
            progress("reference_baseline")
            vector_check = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-vector-check.py")))
            read_reference = vector_check["retained_reader"](self.device, vocab, job_dir)
            baseline = read_reference("baseline")
            reference_reads.append(baseline)
            if baseline["status"] != "match":
                return dict(kind=kind, status="discrepancy", finish="reference_baseline_mismatch", reference_reads=reference_reads)
        tokens, captures = [], []
        status, finish = "ok", "context_end"
        decode = self.tokenizer.stream_decoder()
        progress("first_token", input_tokens=n_in)
        begin = time.monotonic()
        first = None
        answer_path = job_dir / "answer.txt"
        with board_watch as sample_board, \
                self.pilot.observe_token_scores(self.model, job_dir, kind == "scores") as record_scores, \
                closing(self.model.generate(ids, temperature=0.0)) as generated, answer_path.open("w") as answer:
            for position, token in enumerate(generated, 1):
                now = time.monotonic()
                if first is None:
                    first = now
                tokens.append(token)
                self.pilot.append_record(job_dir / "tokens.jsonl", dict(position=position, token=token, elapsed_s=round(now-begin, 3)))
                if record_scores is not None:
                    progress("score_capture", position=position, returned_id=token)
                    if sample_board is not None:
                        sample_board("token_returned", request=kind, position=position, returned_id=token)
                    entry = record_scores(kind, position, token)
                    captures.append(entry)
                    if read_reference is not None:
                        progress("reference_read", position=position, returned_id=token)
                        sample = read_reference(f"token-{position:02d}")
                        reference_reads.append(sample)
                        if sample["status"] != "match":
                            status = "discrepancy"
                    if entry["status"] == "copy_error":
                        raise RuntimeError(f"Score readback failed at token {position}; see {kind}.token-{position:02d}.json")
                    if entry["status"] != "match":
                        status = "discrepancy"
                if not 0 <= token < vocab:
                    status, finish = "discrepancy", "out_of_vocabulary"
                    break
                end = self.tokenizer.is_end(token)
                if not end:
                    answer.write(decode(token))
                    answer.flush()
                progress("decode", position=position, returned_id=token)
                if end or position == max_tokens:
                    finish = "eos" if end else ("context_end" if context_budget else "token_cap")
                    break
            answer.write(decode())
        if kind == "scores" and status == "ok":
            status = "two_token_scores_match" if len(captures) == 2 else "ended_early"
        if not tokens:
            status = "ended_early"
        return dict(kind=kind, status=status, finish=finish, tokens=tokens, input_tokens=n_in,
                    first_token_seconds=None if first is None else round(first-begin, 3),
                    elapsed_seconds=round(time.monotonic()-begin, 3), answer=answer_path.read_text(),
                    token_score_trace=captures, reference_reads=reference_reads)
