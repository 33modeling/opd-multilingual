"""Download every student and teacher of the size grid into the Hugging Face cache (the runtime loads with
local_files_only=True). Models without a pinned revision in the config are pinned at the commit downloaded now, and
the pins are written to the file given by --pins (merged into the config by scripts/grid/run.sh), so every node and
every later task loads the same weights.
Usage: python scripts/grid/prefetch_models.py --config configs/grid-h100.json --pins <work>/model-revisions.json"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from opdgrid.grid import load_config  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--config", default=None)
parser.add_argument("--pins", required=True)
args = parser.parse_args()
cfg = load_config(args.config)
pins_path = Path(args.pins)
pins = json.loads(pins_path.read_text())["model_revisions"] if pins_path.exists() else {}
revisions = {**pins, **(cfg.get("model_revisions") or {})}
g = cfg["grid"]
models = sorted(set(g["students"]) | set(g["teachers"]) | {g["handoff_teacher"]} | ({g["t_en"]["teacher"]} if g.get("t_en") else set()))
for repo in models:
    revision = revisions.get(repo) or HfApi().model_info(repo).sha
    path = snapshot_download(repo, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    revisions[repo] = revision
    print(repo, revision, path, flush=True)
pins_path.write_text(json.dumps({"model_revisions": revisions}, indent=1) + "\n")
print("pins:", pins_path)
