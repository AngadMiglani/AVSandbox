# Datasets and generators: licenses and access

Checked before downloading anything. Rule: never bypass a license gate or an application; if access needs the user's
action, it's written here and the work stops until it's done. Nothing generated from these goes into git (scenes,
renders and clips live in `outputs/` or `/usr/xtmp`, both ignored).

## Realistic indoor rooms (EXPERIMENTS #13)

Checked 2026-12-05.

| source | what | license | access | status here |
|---|---|---|---|---|
| **Infinigen** (Princeton VL) | procedural generator: rooms, furniture, materials are made by code, no downloaded assets | **BSD-3-Clause** (repo `LICENSE`; PyPI `license = "BSD-3-Clause"`) | open: `pip install infinigen` | **used**: `infinigen==1.26.0` (the 2.0 line's current release, 2026-11-11), Python 3.11, `bpy==4.2.0` |
| **HSSD** (`hssd/hssd-hab` on Hugging Face) | 211 artist-made houses, 18k real-looking object models (Habitat format) | **CC BY-NC 4.0** (dataset card `license: cc-by-nc-4.0`) | click-through: the card asks you to *"agree to use this dataset under the CC BY-NC 4.0 license terms"*; `hssd/hssd-models` is gated (`gated: auto`) | not downloaded |
| **3D-FRONT / 3D-FUTURE** (Alibaba) | 18k furnished rooms, 13k textured furniture models | terms on the application page (the Tianchi pages are rendered by JavaScript, so the license text couldn't be read automatically) | **application form** on Alibaba Tianchi; approval by email | not downloaded |

Notes:
- Dataset v3 (`ft_data_v3`, 2026-12-06) uses Infinigen rooms only (18 generated, 12 used); nothing gated was
  downloaded, so the licensing above is unchanged.
- Infinigen scenes are generated locally from code (BSD-3-Clause), so there are no third-party asset terms for the
  rooms themselves. `bpy` (Blender as a Python module) is GPL; we only run it, we don't redistribute it.
- CC BY-NC (HSSD) allows research use with attribution, not commercial use. Renders or clips made from HSSD would
  carry the same NonCommercial restriction; keep them out of this MIT repo either way.

What the user must do to use the gated ones (Claude won't do these on your behalf):
- **HSSD:** sign in to huggingface.co with your own account, open https://huggingface.co/datasets/hssd/hssd-hab and
  https://huggingface.co/datasets/hssd/hssd-models, read the CC BY-NC 4.0 terms and click the accept button on each.
  Then the cluster's token (`/usr/xtmp/asm159/hf/token`) can download them.
- **3D-FRONT:** open https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset, read the terms, and
  submit the application with your Duke details. Download links arrive by email; put the files under
  `/usr/xtmp/asm159/3dfront/` and record the license text you agreed to in this file.

## Other data used in this repo

- **NVIDIA NuRec** street scenes: see `docs/NUREC.md` (NVIDIA dataset license; no redistribution of scenes or renders).
- **Cosmos 3** weights: see `docs/COSMOS.md` (NVIDIA OpenMDW).
