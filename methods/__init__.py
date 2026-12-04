"""Methods evaluated by eval/eval.py: On-LoRA (onlora.py), Oracle (oracle.py), Frozen LLM (frozen.py).

Each module's build(...) returns a Method:
  model        module used for decoding
  resident     tensors / modules the method keeps beyond the backbone (exact bytes via MEMSTATIC)
  prep_req     (prompt, enc, task) -> None: per-request work done before decoding (timed as setup), or None
  adapter_off  context manager: the same model with the method's adapter switched off (GPU kernel time, eval.py gpu_time)
  info()       dict merged into the result (cache statistics, ...)
"""
import contextlib


class Method:
    model = None
    resident = ()
    prep_req = None

    def adapter_off(self):
        return contextlib.nullcontext()

    def info(self):
        return {}
