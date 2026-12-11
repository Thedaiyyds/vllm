"""Install a benchmark-only two-arm dispatch in a hard-linked source copy."""
import os
import shutil
import subprocess
from pathlib import Path

root = Path(os.environ["ROOT"])
tree = root / "source-switch"
subprocess.run(["cp", "-al", str(root / "source"), str(tree)], check=True)
directory = tree / "vllm/v1/worker/gpu/sample"
mod = directory / "bad_words.py"
assert mod.read_bytes() == (root / "ab/candidate.py").read_bytes()
shutil.copyfile(root / "ab/base.py", directory / "_bench_original_bad_words.py")
tmp = directory / "bad_words.py.new"
tmp.write_text(mod.read_text() + """
# Benchmark harness only. The candidate and baseline Triton functions stay intact.
import mmap as _mmap
import os as _os
from ._bench_original_bad_words import apply_bad_words as _base_apply

_candidate_apply = apply_bad_words
with open(_os.environ["BAD_WORDS_BENCH_STATE"], "r+b") as _fd:
    _state = _mmap.mmap(_fd.fileno(), 3)
_arms = (_base_apply, _candidate_apply)

def apply_bad_words(*args, **kwargs):
    arm = _state[0]
    _state[1 + arm] = (_state[1 + arm] + 1) % 256
    return _arms[arm](*args, **kwargs)
""")
tmp.replace(mod)
(root / "ab/http-switch.state").write_bytes(bytes(3))
