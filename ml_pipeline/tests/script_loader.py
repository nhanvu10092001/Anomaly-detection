"""Load digit-prefixed pipeline scripts (not importable by name) as modules."""

import importlib.util
from pathlib import Path

_PIPELINE = Path(__file__).resolve().parents[1]


def load_script(filename: str):
    spec = importlib.util.spec_from_file_location(
        "_script_" + Path(filename).stem.replace("-", "_"), _PIPELINE / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
