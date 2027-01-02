"""Read-only access to the processed data of both earlier studies, under one unit naming.

  MGSM units (mgsm-<lang>): data/processed/processed.json of the multilingual study (built by `python -m mlopd data
  build`). Pool P = 1,024 MGSM8KInstruct items, parallel across languages; evaluation E_l = MGSM 250 + MSVAMP 250.
  Math and code units: mathcode/data/processed/processed.json (built by `python -m mcopd data build` in mathcode/).
  Pool per unit up to 1,024 items; evaluation = the unit's test set (500 items, KodCode 250).

Splits per seed follow the earlier studies exactly (same draw labels and split seeds), so the 0.6B cells of the grid
use the same F (handoff) and U (second-stage) items as before: MGSM S0 256 / F 112 / U 128 (shared across languages),
math and code S0 128 / F 64 / U 128 per unit. Exception (grid only): gsm8k F/U leave out questions in the MGSM F/U of
the same seed, since MGSM8KInstruct translates GSM8K train and one handoff trains on all units.
"""
from __future__ import annotations

from pathlib import Path

from . import global_mgsm, v40_data
from .util import GLOBAL, L10, MATH_UNITS, CODE_UNITS, MORE_MATH, READING, domain_of, draw, language_of, read_json, sha256_json


def _norm(text):
    return " ".join(str(text).lower().split())


class Dataset:
    def __init__(self, mgsm=None, mathcode=None, *, splits=None):
        self.mgsm, self.mc = mgsm, mathcode
        self.split_cfg = splits or {}
        self.sha256 = sha256_json({"mgsm": sha256_json(mgsm) if mgsm else None,
                                   "mathcode": sha256_json(mathcode) if mathcode else None})

    @classmethod
    def load(cls, mgsm_path=None, mathcode_path=None, *, splits=None):
        mgsm = read_json(mgsm_path) if mgsm_path and Path(mgsm_path).exists() else None
        mc = read_json(mathcode_path) if mathcode_path and Path(mathcode_path).exists() else None
        return cls(mgsm, mc, splits=splits)

    def units(self):
        out = []
        if self.mgsm:
            pool = self.mgsm["pool"]
            out += [f"mgsm-{l}" for l in L10 if all(l in self.mgsm["items"][x]["questions"] for x in pool)]
        if self.mc:
            out += [u for u in MATH_UNITS + CODE_UNITS if self.mc["units"].get(u, {}).get("pool")]
        return out

    def _need(self, unit):
        source = self.mgsm if domain_of(unit) == "mgsm" else self.mc
        if source is None:
            raise RuntimeError(f"no processed data for {unit}")
        return source

    # ------------------------------------------------------------ problems
    def problem(self, item_id, unit):
        if unit.startswith(GLOBAL):
            return global_mgsm.problem(item_id, unit)
        if unit.startswith((READING, MORE_MATH)):
            return v40_data.problem(item_id, unit)
        source = self._need(unit)
        if domain_of(unit) == "mgsm":
            item = source["items"][item_id]
            lang = language_of(unit)
            return {"id": item_id, "unit": unit, "domain": "mgsm", "lang": lang, "set": None,
                    "question": item["questions"][lang], "gold": item["gold"],
                    "english_question": item["english_question"]}
        item = source["items"][item_id]
        if item["unit"] != unit:
            raise ValueError(f"{item_id} belongs to {item['unit']}, not {unit}")
        return {**item, "set": None}

    def problems(self, ids, unit):
        return [self.problem(x, unit) for x in ids]

    def eval_problems(self, unit, limit=None):
        """The evaluation set of a unit. MGSM: MGSM 250 + MSVAMP 250; a limit takes the first ceil(limit / 2) items of
        each subset."""
        if unit.startswith(GLOBAL):
            return global_mgsm.evaluation(unit, limit)
        if unit.startswith((READING, MORE_MATH)):
            return v40_data.evaluation(unit, limit)
        source = self._need(unit)
        if domain_of(unit) == "mgsm":
            rows = [dict(r, unit=unit, domain="mgsm") for r in source["eval"][language_of(unit)]
                    if r["set"] in ("mgsm", "msvamp")]
            if limit:
                rows = [r for r in rows if int(r["id"].split(":")[1]) < -(-limit // 2)]
            return rows
        rows = [dict(r) for r in source["eval"][unit]]
        return rows[:limit] if limit else rows

    # ------------------------------------------------------------ splits
    def splits(self, seed, unit):
        if unit.startswith(GLOBAL):   # the same training problems for every seed; the order depends on the seed
            return {"S0": [], "F": [], "U": list(global_mgsm.TRAIN)}
        if unit.startswith((READING, MORE_MATH)):
            return v40_data.splits(seed, unit)
        source = self._need(unit)
        if domain_of(unit) == "mgsm":
            s = self.split_cfg["mgsm"]
            pool = source["pool"]
            s0 = draw(pool, s["S0"], s["split_seed"], "S0", label="mlopd")
            rest = sorted(set(pool) - set(s0))
            f = draw(rest, s["F"], seed, "F", label="mlopd")
            u = draw(sorted(set(rest) - set(f)), s["U"], seed, "U", label="mlopd")
            return {"S0": s0, "F": f, "U": u}
        s = self.split_cfg["mathcode"]
        pool = list(source["units"][unit]["pool"])
        s0 = draw(pool, s["S0"], s["split_seed"], "S0", unit, label="mcopd")
        rest = sorted(set(pool) - set(s0))
        if unit == "gsm8k" and self.mgsm:
            # MGSM8KInstruct is a translation of GSM8K train: 906 of the 1,024 gsm8k pool questions are MGSM pool
            # questions. One handoff SFT trains on every unit, so a gsm8k item whose English question is in the MGSM
            # F or U of the same seed is left out (no F/U item is seen twice across the two studies; MGSM splits
            # are unchanged).
            m = self.splits(seed, "mgsm-en")
            taken = {_norm(self.mgsm["items"][x]["english_question"]) for x in m["F"] + m["U"]}
            rest = [x for x in rest if _norm(source["items"][x]["question"]) not in taken]
        f = draw(rest, s["F"], seed, "F", unit, label="mcopd")
        u = draw(sorted(set(rest) - set(f)), s["U"], seed, "U", unit, label="mcopd")
        return {"S0": s0, "F": f, "U": u}

    # ------------------------------------------------------------ design v7 dev split
    @staticmethod
    def english_text(problem):
        """The English question of a problem (MGSM: the MGSM8KInstruct English source; math: the question; code: the
        task text), normalised as in the gsm8k split rule."""
        if problem.get("domain") == "mgsm":
            return _norm(problem.get("english_question") or "")
        return _norm(problem.get("question") or problem.get("task") or problem.get("prompt") or "")

    def dev_problems(self, unit, *, exclude_seeds=(), units=()):
        """Design v7 dev items: the fixed S0 split of `unit` (independent of the seed, never in any seed's F or U of
        the same unit, not the evaluation set), minus every item whose English question equals the English question
        of an F or U item of any of `units` at `exclude_seeds` (MGSM8KInstruct translates GSM8K train)."""
        cache = self.__dict__.setdefault("_dev_taken", {})
        key = (tuple(exclude_seeds), tuple(units))
        if key not in cache:
            taken = set()
            for seed in exclude_seeds:
                for v in units:
                    try:
                        sp = self.splits(seed, v)
                    except RuntimeError:   # no processed data for this unit
                        continue
                    for x in sp["F"] + sp["U"]:
                        text = self.english_text(self.problem(x, v))
                        if text:
                            taken.add(text)
            cache[key] = taken
        s0 = self.splits(exclude_seeds[0] if exclude_seeds else 0, unit)["S0"]
        return [p for p in self.problems(s0, unit) if self.english_text(p) not in cache[key]]
