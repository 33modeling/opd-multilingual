"""Design v14 addition G: a fingerprint of the design v13 analysis of stored evaluation responses (where the
reasoning goes, D1 and D2; the check of the language measure: text of known language, the second identifier, the
sheet for the human check). That analysis needs the lid.176 model and rows files, so registration_fingerprint leaves
it out; here it runs with stub identifiers on synthetic rows written for every evaluation it reads. Only opdgrid
functions that exist unchanged since code 71666fa are called, so the same function run on `git archive 71666fa`
(configs v4-v13) gives the digest stored in configs/prereg-v14.json ("v13_stored_unchanged")."""
from __future__ import annotations

import gzip
import hashlib
import json

GERMAN = {"die", "der", "das", "und", "ist", "hat", "sie", "er", "summe", "ein", "eine", "wie", "viele"}
TEXT = {"de": "Das ist die Summe von allem.", "ja": "これは合計です。", "bn": "এটি মোট যোগফল।"}


class StubLid:
    """lid.176 stand-in: German by common German words, English for other mostly-ASCII text, 'xx' otherwise."""
    def predict(self, text):
        words = set("".join(c if c.isalpha() else " " for c in text.lower()).split())
        if words & GERMAN:
            return "de"
        letters = [c for c in text if c.isalpha()]
        return "en" if letters and sum(c.isascii() for c in letters) / len(letters) > 0.5 else "xx"


class StubGlot(StubLid):
    """GlotLID stand-in: as StubLid, but a sentence with 'seven' is 'xx' (so the two disagree on some responses)."""
    def predict(self, text):
        return "xx" if "seven" in text.lower() else super().predict(text)


def _rows(id, unit):
    d = hashlib.sha256(id.encode()).digest()
    lang = unit.split("-", 1)[1]
    rows = []
    for k in range(3):
        for sample in range(2):
            n_target, n_en = 1 + d[2 * k + sample] % 3, d[8 + 2 * k + sample] % 3
            text = " ".join([TEXT[lang]] * n_target + ["The total is seven apples."] * n_en) + "\n#### 7"
            rows.append({"id": f"{unit}:{k}", "unit": unit, "set": "mgsm" if k < 2 else "msvamp", "sample": sample,
                         "text": text, "r": n_target / (n_target + n_en), "lenient": float(d[16 + k] % 2),
                         "strict": float(d[16 + k] % 2), "tokens": 20, "truncated": 0})
    return rows


def _round4(x):
    if isinstance(x, float):
        return round(x, 4) + 0.0
    if isinstance(x, dict):
        return {k: _round4(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round4(v) for v in x]
    return x


def stored_fingerprint(configs, runs, root="."):
    """{"evaluations": n, "analysis": sha256} of v13.stored_responses with StubLid / StubGlot on synthetic rows."""
    from opdgrid import v13
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.util import write_json
    cfg = load_config(configs, {"paths": {"runs": str(runs)}})
    ctx = Context(cfg, root=root)
    tasks = build_queue(ctx)
    ids = v13.where_ids(ctx, {t["id"] for t in tasks})
    for arm, s, u, seed, id in ids:
        d = ctx.runs / PAIR / id
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / "eval.rows.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in _rows(id, u):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(d / "COMPLETE.json", {"task": id, "acc": 0.5, "strict_acc": 0.5})
    ctx = Context(cfg, root=root)
    ctx._identifier = StubLid()
    got = v13.stored_responses(ctx, tasks, glot=StubGlot())
    text = json.dumps(got, sort_keys=True, default=str).replace(str(ctx.runs), "RUNS")
    return {"evaluations": len(ids),
            "analysis": hashlib.sha256(json.dumps(_round4(json.loads(text)), sort_keys=True).encode()).hexdigest()}
