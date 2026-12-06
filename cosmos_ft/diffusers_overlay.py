"""Overlay the newer libraries the Cosmos3-Edge diffusers converter needs on top of the cosmos-framework venv (BUGS #15).

The framework venv pins diffusers 0.39, which can't build the Edge transformer ("does not accept ... ['hidden_act',
'qk_norm_for_text']"). The AVSandbox venv has diffusers from git (0.44.dev), which can, but it also needs the newer
huggingface_hub, transformers, tokenizers, httpx2/httpcore2 and truststore. This links exactly those packages (and their
dist-info) from the AVSandbox venv into an overlay directory that goes first on PYTHONPATH for the conversion step.
Neither venv is modified. Iterates: try the converter's imports, link whatever is missing, repeat.

    python3 cosmos_ft/diffusers_overlay.py [overlay_dir]      -> prints IMPORT OK when ready
"""
import glob, os, re, subprocess, sys
D = sys.argv[1] if len(sys.argv) > 1 else f"/usr/xtmp/{os.environ['USER']}/diffusers_overlay"
os.makedirs(D, exist_ok=True)
PRESEED = ["diffusers", "huggingface_hub", "transformers", "tokenizers", "httpx2", "httpcore2", "truststore"]
S = os.path.expanduser("~/AVSandbox/.venv/lib/python3.13/site-packages")
FW = os.path.expanduser("~/cosmos-framework")
TEST = ("import diffusers, huggingface_hub, inspect\n"
        "from diffusers import Cosmos3OmniTransformer\n"
        "p = inspect.signature(Cosmos3OmniTransformer.__init__).parameters\n"
        "assert 'hidden_act' in p and 'qk_norm_for_text' in p\n"
        "import cosmos_framework.scripts.convert_model_to_diffusers\n"
        "print('IMPORT OK', diffusers.__version__, huggingface_hub.__version__)\n")

def link(m):
    hits = [p for p in [f"{S}/{m}", f"{S}/{m}.py"] if os.path.exists(p)]
    hits += glob.glob(f"{S}/{m}-*.dist-info") + glob.glob(f"{S}/{m.replace('-', '_')}-*.dist-info")
    for p in hits:
        dst = f"{D}/{os.path.basename(p)}"
        if not os.path.lexists(dst):
            os.symlink(p, dst)
    return hits

for m in PRESEED:
    link(m)
env = dict(os.environ, PYTHONPATH=f"{D}:.", CUDA_VISIBLE_DEVICES="", COSMOS_DEVICE="cpu")
for i in range(15):
    r = subprocess.run([f"{FW}/.venv/bin/python", "-c", TEST], cwd=FW, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if "IMPORT OK" in out:
        print([l for l in out.splitlines() if "IMPORT OK" in l][0]); break
    m = re.findall(r"(?:No module named|No package metadata was found for) '?([A-Za-z0-9_.\-]+)'?", out)
    if not m:
        print(out[-1500:]); break
    name = m[-1].split(".")[0]
    print("overlaying", name, "->", [os.path.basename(h) for h in link(name)] or "NOT FOUND")
    if not link(name) and not os.path.lexists(f"{D}/{name}"):
        print(out[-800:]); break
print(sorted(os.listdir(D)))
