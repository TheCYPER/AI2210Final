"""Run LightGBM work in a fresh interpreter.

LightGBM (Homebrew libomp) and PyTorch (bundled libomp) load different OpenMP
runtimes; on macOS a process that runs both crashes or deadlocks. The pytest
process runs the torch tests, so anything that trains LightGBM goes through
`run_isolated`. `fn` must be a module-level function (it is pickled by name).
"""

import multiprocessing
from typing import Any, Callable


def run_isolated(fn: Callable[..., Any], *args: Any) -> Any:
    pool = multiprocessing.get_context("spawn").Pool(1)
    try:
        return pool.apply(fn, args)
    finally:
        pool.close()  # graceful exit (not terminate) so coverage can save the child's data
        pool.join()
