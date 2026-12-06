"""Run cosmos-framework's export_model on our AV fine-tune run, with two redirections (BUGS #14).

1. The full training config is loaded from the run's config.pkl: the SFT-TOML run writes config.yaml without the
   root `_type` key that export_model's structure_config() needs ("Missing key _type"). config.pkl is the same
   finalized config, pickled for re-instantiation (docs/training.md).
2. The Edge action-policy metadata (chunk size, conditioning fps, domain) is read from where our run keeps its
   dataset: dataloader_train.dataloader.datasets.<name>.dataset (PackingDataLoader -> RankPartitionedDataLoader).
   export_model only looks at dataloader_train.dataloaders.action_data.dataloader.dataset ("Key 'dataloaders' is not
   in struct"). fps and domain are what our clip dataset hands the model for every sample (10 fps, domain "av":
   cosmos_ft/av_clip_dataset.py); the chunk length is the config's.
NVIDIA's export code is otherwise unchanged; the model config dict still comes from config.yaml as in the recipe.

    python cosmos_ft/export_with_pkl.py <config.pkl> -- <export_model args...>     (run from the framework dir)
"""

import pickle
import sys

AV_CONDITIONING_FPS = 10.0
AV_DOMAIN = "av"

pkl, rest = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
from cosmos_framework.inference.common import args as ckargs  # noqa: E402
from cosmos_framework.scripts import export_model as em  # noqa: E402

for cls in vars(ckargs).values():
    if isinstance(cls, type) and "load_config" in vars(cls):
        cls.load_config = lambda self, _p=pkl: pickle.load(open(_p, "rb"))


def av_policy_metadata(training_config):
    datasets = training_config.dataloader_train.dataloader.datasets
    chunks = {int(d.dataset.chunk_length) for d in datasets.values()}
    if len(chunks) != 1:
        raise ValueError(f"datasets disagree on chunk_length: {chunks}")
    return {"action_chunk_size": chunks.pop(), "conditioning_fps": AV_CONDITIONING_FPS, "domain_name": AV_DOMAIN}


em._build_edge_policy_metadata = av_policy_metadata
sys.argv = ["export_model", *rest]
em.main()  # the imported module, so the patched function is the one it calls
