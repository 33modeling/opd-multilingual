"""Capture only RNG state for streams used by this process. No CUDA initialization on CPU."""
import hashlib
import random
import sys


def capture():
    import torch
    streams = dict(python=random.getstate(), cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    if "numpy" in sys.modules:
        import numpy as np
        name, keys, pos, gauss, cached = np.random.get_state()
        streams["numpy"] = (name, keys.tolist(), pos, gauss, cached)
    return streams


def signature(streams):
    digest = hashlib.sha256()
    for key in ("python", "numpy"):
        digest.update(repr(streams.get(key)).encode("ascii"))
    for state in [streams["cpu"], *streams["cuda"]]:
        digest.update(bytes(state.tolist()))
    return digest.hexdigest()


def restore(streams):
    import torch
    if streams.get("cuda") and torch.cuda.device_count() != len(streams["cuda"]):
        # A one-GPU task may be saved by a pair worker and continued by a one-GPU worker, or the other way round. Its
        # models are on the first device (runtime.Runtime), and a two-GPU task never starts with one visible device,
        # so the streams of the devices both workers have are all that this task uses.
        shared = min(torch.cuda.device_count(), len(streams["cuda"]))
        if not shared:
            raise ValueError("incompatible checkpoint: saved on a GPU, continued without one")
        streams = {**streams, "cuda": streams["cuda"][:shared]}
    if "numpy" in streams:
        import numpy as np
        np.random.set_state(streams["numpy"])
    random.setstate(streams["python"])
    torch.set_rng_state(streams["cpu"])
    if streams["cuda"]:
        for device, state in enumerate(streams["cuda"]):
            torch.cuda.set_rng_state(state, device)
    check = capture()
    check["cuda"] = check["cuda"][:len(streams["cuda"])]
    if "numpy" not in streams:
        check.pop("numpy", None)
    if signature(check) != signature(streams):
        raise ValueError("random streams differ after recovery")


def matches(rows, plan):
    """Repeated prompts in different cycles are legal. The scheduled identity must agree at each step."""
    for row in rows:
        index = row["step"]
        if type(index) is not int or not 0 <= index < len(plan["steps"]):
            return False
        spec = plan["steps"][index]
        method = spec.get("method", plan["kind"])
        if row["method"] != method:
            return False
        if method == "sft" and "targets" in spec:
            targets = plan.get("targets", [])
            if any(type(i) is not int or not 0 <= i < len(targets) for i in spec["targets"]):
                return False
            if row.get("items") != [[targets[i]["item"], targets[i]["unit"]] for i in spec["targets"]]:
                return False
        if method in ("opd", "rl", "fixed"):
            if "item" in spec and row.get("scheduled_item", row.get("item")) != spec["item"]:
                return False
            if "unit" in spec and row.get("unit") != spec["unit"]:
                return False
            if row.get("cycle", 0) != spec.get("cycle", 0):
                return False
            if method == "rl" and "item" in spec:
                candidates = spec.get("candidates") or [spec["item"]]
                if row.get("item") not in candidates:
                    return False
                if "tries" in row:
                    tried = [attempt.get("item") for attempt in row["tries"]]
                    if not tried or tried != candidates[:len(tried)] or row["item"] != tried[-1]:
                        return False
    return True
