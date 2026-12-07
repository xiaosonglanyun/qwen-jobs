"""Exercise the stock Qwen sampling expression and check its three captured operands."""
from array import array
from pathlib import Path
import math
import runpy
from types import SimpleNamespace


def run(device, directory, width):
    from tinygrad import Tensor, dtypes
    from tinygrad.llm.model import Transformer

    class Embedding:
        weight = SimpleNamespace(device=device)

        def __call__(self, values):
            return values.unsqueeze(1)

    class Sampler:
        # Supply a deterministic projection to the installed Transformer's real forward method.
        forward = Transformer.forward
        token_embd = Embedding()
        output_norm = staticmethod(lambda x: x)
        output = staticmethod(lambda x: 2 * x - 1)
        config = SimpleNamespace(hc=None, attn_res_block_size=0, loop=None,
                                 logit_softcap=None, vocab_size=width)
        blk = ()
        prefill_jit = rollout_jit = None

    pilot = runpy.run_path(str(Path(__file__).with_name("chestnut-pi-math-pilot.py")))
    sampler = Sampler()
    directory.mkdir(parents=True, exist_ok=True)
    trials = []
    with pilot["observe_token_scores"](sampler, directory, True, include_uniform=True) as record:
        # Exercise the first call, JIT capture, and replay with different input buffers and winners.
        for pos, (winner, temperature) in enumerate(((width - 1, 0.0), (37, 1.0), (width // 2, 1.0)), 1):
            data = array("f", (i % 13 - 6 for i in range(width)))
            data[winner] = 100
            x = Tensor(data.tobytes(), device=device, dtype=dtypes.float32).reshape(1, width).realize()
            temp = Tensor([temperature], device=device, dtype=dtypes.float32).realize()
            token = int(sampler.rollout_jit(x, temp).item())
            capture = record("synthetic", pos, token)
            if capture["status"] == "copy_error":
                raise RuntimeError(f"Sampling buffer read failed at position {pos}: {capture}")
            def load(name):
                return memoryview((directory / capture[name]["file"]).read_bytes()).cast("f")

            logits, scores, uniform = map(load, ("logits", "scores", "uniform"))
            wrong_logits = invalid_draws = wrong_scores = 0
            if len(logits) != width or len(uniform) != width or len(scores) != width:
                raise RuntimeError("Incomplete sampling buffer")
            for i, (logit, score, u) in enumerate(zip(logits, scores, uniform, strict=True)):
                expected_logit = 2 * data[i] - 1
                wrong_logits += logit != expected_logit
                if not 0.0 <= u < 1.0 or not (u * 2**23).is_integer():
                    invalid_draws += 1
                    continue
                expected_score = expected_logit / max(temperature, 1e-12) - math.log(-math.log(max(u, 1e-12)))
                wrong_scores += not math.isclose(score, expected_score, rel_tol=2e-5, abs_tol=3e-5)
            trial = dict(position=pos, temperature=temperature, expected_token=winner, returned_token=token,
                         logits_mismatches=wrong_logits, invalid_uniform_values=invalid_draws,
                         logits_equal_uniform=logits.cast("B") == uniform.cast("B"),
                         score_mismatches=wrong_scores, score_status=capture["status"])
            trial["passed"] = (token == winner and wrong_logits == invalid_draws == wrong_scores == 0
                               and not trial["logits_equal_uniform"] and capture["status"] == "match")
            trials.append(trial)
            pilot["write_json"](directory / "comparison.json", trials)
            print(f"Sampling buffers, trial {pos}: {trial}", flush=True)
            if not trial["passed"]:
                break
    return trials
