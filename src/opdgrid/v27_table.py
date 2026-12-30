"""Printed table of the v27 result: every problem count with the seeds finished so far (v27.py itself is registered)."""
FIELDS = ("r", "acc", "strict_acc", "joint", "truncated", "english_r")


def _f(x):
    return "-" if x is None else f"{x:.2f}"


def _row(name, s):
    return f"  {name} [{s['seeds']} seeds] " + "  ".join(f"{k} {_f(s.get(k))}" for k in FIELDS)


def table(result):
    """Descriptive means as stored in v27.json; rows without a finished evaluation are left out."""
    out = ["test means by problem count (descriptive; percent; finished seeds in brackets)"]
    for key, cell in result["measured"].items():
        rows = [_row(k, s) for k, s in cell["controls"].items() if s["seeds"]]
        for arm, a in cell["arms"].items():
            rows += [_row(f"{arm} {n} problems", x["test"]) for n, x in a["levels"].items() if x["test"]["seeds"]]
        if rows:
            out += [f" {key}", *rows]
    return "\n".join(out if len(out) > 1 else out + ["  none finished yet"])
