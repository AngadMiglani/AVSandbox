"""Run cosmos-framework's export_model, but load the full training config from the run's config.pkl.

Why: the SFT-TOML training run writes config.yaml without the root `_type` key that export_model's
structure_config() needs, so `--config-file config.yaml` dies with `ConfigKeyError: Missing key _type` when it
builds the Edge action-policy metadata (BUGS #14). config.pkl is the same finalized config, pickled
("for re-instantiation", docs/training.md), and loads as a Config object. The model config dict still comes from
config.yaml as NVIDIA's recipe does; only the full-config load is redirected.

    python cosmos_ft/export_with_pkl.py <config.pkl> -- <export_model args...>     (run from the framework dir)
"""

import pickle
import runpy
import sys

pkl, rest = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
from cosmos_framework.inference.common import args as ckargs  # noqa: E402

for cls in vars(ckargs).values():
    if isinstance(cls, type) and "load_config" in vars(cls):
        cls.load_config = lambda self, _p=pkl: pickle.load(open(_p, "rb"))
sys.argv = ["export_model", *rest]
runpy.run_module("cosmos_framework.scripts.export_model", run_name="__main__")
