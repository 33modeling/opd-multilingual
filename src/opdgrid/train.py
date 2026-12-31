"""SFT, OPD and RL updates with resumable units and the per-run records (size grid, docs/DESIGN-v3).

One unit = one training run: a start adapter (or the fresh adapter of the initial student), a fresh AdamW
(lr 1e-4, no weight decay), gradient clipping at 1, and a fixed list of steps.

  sft   one step = 8 target sequences; loss = summed token cross-entropy / tokens in the batch (English record).
  opd   one problem, 4 student samples (temperature 1, rollout cap 512 tokens for every unit); loss per sample =
        mean over response positions of the full-vocabulary forward KL(teacher || student); the update averages the
        4. The teacher scores the student's response under its own prompt (T-def = the student prompt; T-en).
  rl    GRPO: 4 samples per problem, reward = strict (code is executed), advantages (r - mean) / (std + 1e-4)
        with the unbiased std, loss per sample = -A * mean token log-prob; the update averages the 4. Dynamic
        sampling: a problem whose 4 samples all get the same reward gives no gradient, so the update moves on to the
        next candidate problem (up to 8) and uses the first one with mixed rewards.

Equal rollout budget (design v3 §5.1): plan["rollout_budget"] counts every student response a run samples, the
responses of skipped RL candidates included. OPD uses 128 updates x 4 = 512; an RL run stops when its 512 responses
are used, so it makes at most 128 updates and fewer when candidates are skipped. Each update row records its
"responses".

Design v6: plan["snapshot_every"] = N keeps the adapter after every N-th update (adapter@u<N>.pt, listed with its
sha256 in COMPLETE.json "update_snapshots") for the held-out curve; plan["rollout_budget"] = None lets an RL run make
all its scheduled updates however many responses dynamic sampling uses.

Design v7: plan["objective"] = "rkl_sample_rew" adds the group-normalised strict reward advantage of the same 4 OPD
samples (grpo_advantages, weight plan["reward_weight"]) to the sampled-token reverse-KL advantage; plan["rollout"]
["max_new"] may be the unit's evaluation cap (length arms); plan["lr"] may come from the S0 selection task.

Design v13: plan["reward"] = "lenient" makes the RLVR reward the last-number (lenient) score of the response, which
does not ask for an answer line; the update row then names the reward ("reward") and stores the strict scores of the
same responses next to it ("strict_rewards", also in every try). Plans of v3-v12 carry no such key (reward = strict).

Design v14: plan["gpu_budget"] = {"target_gpu_seconds", "gpus", ...} stops the run before the next update once
its own training GPU-seconds (summed update seconds x gpus) reach the target (the GPU-seconds of a finished OPD run),
at most the scheduled steps; COMPLETE.json "gpu_budget" records the target, what was spent and whether it was reached.

Design v16: plan["reward"] = "strict+lang" (MGSM units whose language measure is the script rule) makes the RLVR
reward 1 only when the response is strict-correct and its reasoning is in the question language (language_reward:
the response's own r, the measure the evaluation reports, is at least 0.5). The update row and every try store the
strict scores ("strict_rewards") and the language condition of each response ("language_ok") next to the reward.

Design v22: a run may cycle through several languages, plan["teacher_routes"] = {unit: adapter of the teacher for it},
and plan["advantage"] = "rloo" replaces the GRPO advantages.

Design v21: method "fixed" trains on stored teacher solutions of one problem per update (sampled-token cross-entropy
or forward KL to the teacher on the same tokens; loss = the mean over the solutions of their per-token means, as in
opd_step); plan["token_budget"] = {"target_tokens", "source"} stops a run before the next update once the tokens that
carried a loss reach the target; plan["record_cost"] adds the prompt tokens to every update row.

Design v27: each OPD update weights sampled reverse KL to the teacher by v27_alpha and to the initial RL adapter
by 1 - v27_alpha. The original sampled OPD path handles every update with v27_alpha = 1.

Rollout seeds are stable_seed(seed, tag, item, unit, cycle, j), so two arms with the same seed, items, order and
rollout tag draw from the same seeds (the first update of an OPD and an RL arm sees identical samples).
"""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
import time

import torch

from . import lora
from . import h100_ops, h100_recovery, receipt, replay, resume
from .lease import LeaseLost
from .v17 import REWARDS as V17_REWARDS, components
from .tasks import answer_part, score_responses, segments, think_closed
from .util import attempt_start, length_group, read_json, read_jsonl, sha256_file, sha256_json, stable_seed, write_json, write_jsonl

SEGMENTS = ("first", "answer", "boxed", "fence", "doc", "body", "eos")
CONVENTION_SEGMENTS = ("answer", "boxed", "fence", "doc")


def grpo_advantages(rewards):
    values = torch.as_tensor(rewards, dtype=torch.float32)
    return (values - values.mean()) / (values.std() + 1e-4)


def rloo_advantages(rewards):
    """Design v22: r minus the mean reward of the other responses of the group (no division by the SD)."""
    values = torch.as_tensor(rewards, dtype=torch.float32)
    return (values - values.mean()) * len(values) / (len(values) - 1)


REWARDS = ("strict", "lenient", "random", "strict+lang", *V17_REWARDS)
LANGUAGE_REWARD = "strict+lang"


def language_ok(score):
    """Language condition of the design v16 reward for one scored response: 1 when the target-language ratio r of
    the response is at least 0.5, else 0. This is score["language_match"], which tasks.langid.language_metrics
    computes for every MGSM response in rollouts and in evaluations alike: r = share of question-script characters
    among the letters of the text before the last "####" (the whole response without one; digits, math symbols,
    LaTeX commands and markdown symbols removed), match = r is not None and r >= langid.MATCH_THRESHOLD (0.5). A
    response without letters (r None) fails. Units without the measure (math, code) have no such key: an error."""
    if score.get("language_match") is None:
        raise ValueError("the language reward needs the language measure of the response (MGSM units only)")
    return int(bool(score["language_match"]))


def language_reward(score):
    """Design v16 reward "strict+lang": 1 when the response is strict-correct and language_ok, else 0."""
    return int(bool(score["strict"]) and bool(language_ok(score)))


def rollout_seeds(seed, tag, item, unit, cycle, samples):
    return [stable_seed(seed, tag, item, unit, cycle, j, "rollout") for j in range(samples)]


def save_adapter(path, runtime, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")   # two writers never share a temporary file
    torch.save({"adapter": lora.adapter_state(runtime.student), "policy_hash": runtime.policy_hash(),
                **(extra or {})}, tmp)
    tmp.replace(path)
    return sha256_file(path)


def load_adapter(path, runtime, *, sha256=None):
    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"{path}: sha256 differs from the recorded value")
    state = torch.load(path, map_location="cpu", weights_only=False)
    lora.load_adapter_state(runtime.student, state["adapter"])
    if runtime.policy_hash() != state["policy_hash"]:
        raise ValueError(f"{path}: policy hash mismatch after loading")
    return state


def start_adapter(runtime, plan):
    if plan.get("start"):
        load_adapter(plan["start"]["adapter"], runtime, sha256=plan["start"].get("sha256"))
    else:
        runtime.reset_adapter(plan.get("adapter_seed"))


class Unit:
    def __init__(self, runtime, dataset, plan, out_dir, *, executor=None, identifier=None, guard=None, lease=None):
        self.runtime, self.dataset, self.plan = runtime, dataset, plan
        self.lease = lease
        self.guard = guard   # true once the task's lease was taken over: stop without writing results (not in plan)
        self.out = Path(out_dir)
        self.executor, self.identifier = executor, identifier
        self.plan_hash = sha256_json(plan)
        self.eos = runtime.eos
        # design v11: plan["thinking"] renders every prompt of the run with thinking on and scores the answer part
        # of each rollout (after the last "</think>"); plans of v3-v10 carry no such key
        self.thinking = bool(plan.get("thinking"))
        runtime.thinking = self.thinking

    # ---------------------------------------------------------------- driver
    def run(self):
        complete = self.out / "COMPLETE.json"
        if complete.exists():
            record = receipt.prepare(self.out, None, getattr(self, "guard", None) or (lambda: False),
                                     getattr(self, "lease", None))
            if record is not None:
                return record
        self.out.mkdir(parents=True, exist_ok=True)
        runtime = self.runtime
        runtime.thinking = self.thinking
        start_adapter(runtime, self.plan)
        if "v27_arm" in self.plan and self.plan["kind"] == "opd":
            from .v27_strength import reference_adapter
            self.v27_reference = reference_adapter(runtime, self.plan)
        start_hash = runtime.policy_hash()
        optimizer = runtime.optimizer(self.plan["lr"])
        rows, step = self._restore(optimizer)
        write_json(self.out / "plan.json", self.plan)
        if step:
            print(f"training continues: {len(rows)} saved updates, next step {step}", flush=True)
        steps = self.plan["steps"]
        every = int(self.plan.get("checkpoint_every", 16))
        saved_at, saved_step = time.monotonic(), step
        monitor = getattr(self, "monitor", None)
        if monitor:
            monitor.progress(step, len(steps), saved=step > 0)
        save_cost = None

        def commit_step():
            nonlocal saved_at, saved_step, save_cost
            began = time.monotonic()
            self._check_guard()
            h100_recovery.io_retry(lambda: self._keep_previous(rows, saved_step), self._check_guard)
            h100_recovery.io_retry(lambda: write_jsonl(self.out / "updates.jsonl", rows), self._check_guard)
            self._history_hash = sha256_json(rows)
            h100_recovery.io_retry(lambda: self._checkpoint(optimizer, step), self._check_guard)
            saved_at, saved_step = time.monotonic(), step
            save_cost = saved_at - began
            if monitor:
                monitor.checkpoint_cost(save_cost, (self.out / "latest.pt").stat().st_size)
                monitor.progress(step, len(steps), saved=True)
        budget = self.plan.get("rollout_budget")
        per_unit = self.plan.get("rollout_budget_per_unit")   # design v22 teachers: every language gets the same
        snapshots = {int(x) for x in self.plan.get("snapshot_responses") or ()}
        snap_every = int(self.plan.get("snapshot_every") or 0)   # design v6: kept adapter every N updates
        gpu_budget = self.plan.get("gpu_budget")   # design v14: stop once this run's GPU-seconds reach the target
        token_budget = self.plan.get("token_budget")   # design v21: stop once the tokens with a loss reach the target
        while step < len(steps):
            left = None if budget is None else budget - sum(r.get("responses", 0) for r in rows)
            if left is not None and left < self.plan["rollout"]["samples"]:
                break
            if per_unit is not None:
                mine = per_unit - sum(r.get("responses", 0) for r in rows if r["unit"] == steps[step]["unit"])
                if mine < self.plan["rollout"]["samples"]:
                    step += 1                                   # this language has spent its responses
                    continue
                left = mine if left is None else min(left, mine)
            if gpu_budget and self._gpu_seconds(rows) >= gpu_budget["target_gpu_seconds"]:
                break
            if token_budget and loss_tokens(rows) >= token_budget["target_tokens"]:
                break
            self._optimizer_started = False
            self._before_step = replay.capture()
            try:
                row = self.step(optimizer, step, steps[step], budget_left=left)
            except KeyboardInterrupt:
                # The worker converts SIGTERM/INT to KeyboardInterrupt. A forward
                # or backward pass has changed gradients only. Never label a
                # partially applied optimizer update as the preceding step.
                if not self._optimizer_started and rows and rows[-1]["step"] + 1 == step and step > saved_step:
                    replay.restore(self._before_step)
                    commit_step()
                raise
            self._check_guard()
            row["step"] = step
            rows.append(row)
            step += 1
            self._progress(step, len(steps), rows, budget)
            if monitor:
                monitor.progress(step, len(steps))
            used = sum(r.get("responses", 0) for r in rows)
            for k in snapshots:   # design v4 learning curve: the adapter at the update whose responses first reach k
                if used - rows[-1].get("responses", 0) < k <= used:   # (same rollout spend for OPD and RL)
                    save_adapter(self.out / f"adapter@{k}.pt", runtime,
                                 {"plan_hash": self.plan_hash, "step": step, "responses": used})
            made = len(rows)     # equals step unless a language that had spent its responses was passed over
            if snap_every and made % snap_every == 0:
                save_adapter(self.out / f"adapter@u{made}.pt", runtime,
                             {"plan_hash": self.plan_hash, "step": made, "responses": used})
            if (made % every == 0 or step == len(steps)
                    or time.monotonic() - saved_at >= h100_ops.interval(resume.save_seconds(), save_seconds=save_cost)):
                commit_step()
        self._check_guard()
        write_jsonl(self.out / "updates.jsonl", rows)
        sha = save_adapter(self.out / "adapter.pt", runtime, {"plan_hash": self.plan_hash})
        summary = {"kind": self.plan["kind"], "updates": len(rows), "scheduled_updates": len(steps),
                   "responses": sum(r.get("responses", 0) for r in rows), "rollout_budget": budget,
                   "plan_hash": self.plan_hash,
                   "start_policy_hash": start_hash, "final_policy_hash": runtime.policy_hash(),
                   "adapter": str(self.out / "adapter.pt"), "adapter_sha256": sha,
                   "adapter_bytes": (self.out / "adapter.pt").stat().st_size, "history_sha256": sha256_json(rows),
                   "records": summarize_updates(rows), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if snapshots:
            summary["snapshots"] = {}
            for k in sorted(snapshots):
                path = self.out / f"adapter@{k}.pt"
                if not path.exists():
                    raise RuntimeError(f"snapshot at {k} responses is missing ({summary['responses']} used)")
                state = torch.load(path, map_location="cpu", weights_only=False)
                summary["snapshots"][str(k)] = {"adapter": str(path), "adapter_sha256": sha256_file(path),
                                                "policy_hash": state["policy_hash"], "step": state["step"],
                                                "responses": state["responses"]}
        if snap_every:   # design v6 recording: every kept adapter, for the held-out curve (curve task)
            summary["snapshot_every"] = snap_every
            summary["update_snapshots"] = {}
            for k in range(snap_every, len(rows) + 1, snap_every):
                path = self.out / f"adapter@u{k}.pt"
                if not path.exists():
                    raise RuntimeError(f"adapter at update {k} is missing ({len(rows)} updates)")
                state = torch.load(path, map_location="cpu", weights_only=False)
                if state.get("plan_hash") != self.plan_hash or state.get("step") != k:
                    raise RuntimeError(f"{path}: written by another plan or step")
                summary["update_snapshots"][str(k)] = {"adapter": str(path), "adapter_sha256": sha256_file(path),
                                                       "policy_hash": state["policy_hash"], "step": k,
                                                       "responses": state["responses"]}
        summary["train_seconds"] = sum(r.get("seconds", 0.) for r in rows)
        if gpu_budget:   # design v14: what the GPU-time stop did
            spent = self._gpu_seconds(rows)
            summary["gpu_budget"] = {"source": gpu_budget["source"],
                                     "target_gpu_seconds": gpu_budget["target_gpu_seconds"],
                                     "spent_gpu_seconds": round(spent, 3),
                                     "reached": spent >= gpu_budget["target_gpu_seconds"],
                                     "capped": spent < gpu_budget["target_gpu_seconds"]}
        if token_budget:
            spent = loss_tokens(rows)
            summary["token_budget"] = {**token_budget, "spent_tokens": spent,
                                       "reached": spent >= token_budget["target_tokens"]}
        self._check_guard()
        with receipt.publish(self.out, summary, write_json, getattr(self, "lease", None)):
            for name in ("latest.pt", "latest.json", "latest.next.json", "previous.pt", "previous.json"):
                (self.out / name).unlink(missing_ok=True)
        return summary

    def _keep_previous(self, rows, step):
        """Keep the last confirmed optimizer, adapter and matching history together."""
        if not step:
            return
        meta = read_json(self.out / "latest.json")
        history = [r for r in rows if r["step"] < step]
        history_hash = sha256_json(history)
        src = self.out / "latest.pt"
        if (meta["step"] != step or meta["plan_hash"] != self.plan_hash
                or meta["sha256"] != sha256_file(src)
                or meta.get("history", history_hash) != history_hash):
            raise ValueError("refusing to rotate a changed checkpoint")
        tmp = self.out / f".previous-{uuid.uuid4().hex}.tmp"
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            self._check_guard()
            tmp.replace(self.out / "previous.pt")
            write_json(self.out / "previous.json", {**meta, "history": history_hash, "rows": history})
        finally:
            tmp.unlink(missing_ok=True)

    def _restore(self, optimizer):
        latest, previous = self.out / "latest.pt", self.out / "previous.pt"
        published = self.out / "latest.json"
        if not any(p.exists() for p in (latest, published, previous, self.out / "previous.json")):
            return [], 0  # a first save may have reached only latest.next.json
        digest = sha256_file(latest) if latest.is_file() else None
        for name in ("latest.json", "latest.next.json", "previous.json"):
            source = self.out / name
            backup = name == "previous.json"
            try:
                meta = read_json(source)
            except (FileNotFoundError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            if meta.get("plan_hash", self.plan_hash) != self.plan_hash:
                raise ValueError(f"{source}: plan hash differs; refusing to resume")
            step = meta.get("step")
            if (type(step) is not int or not 0 < step <= len(self.plan["steps"])
                    or not meta.get("policy_hash") or not meta.get("plan_hash")):
                continue
            weights = previous if backup else latest
            if backup and not previous.is_file():
                continue
            expected = sha256_file(previous) if backup else digest
            if not expected or expected != meta.get("sha256"):
                continue
            try:
                rows = meta.pop("rows") if backup else [
                    r for r in read_jsonl(self.out / "updates.jsonl") if r["step"] < step]
                indices = [r["step"] for r in rows]
                if (not rows or indices[-1] != step - 1 or indices != sorted(set(indices)) or not replay.matches(rows, self.plan)
                        or (self.plan.get("rollout_budget_per_unit") is None and indices != list(range(step)))
                        or ((backup or "history" in meta) and meta.get("history") != sha256_json(rows))):
                    continue
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                continue
            state = torch.load(weights, map_location="cpu", weights_only=False)
            if state["step"] != step:
                continue
            if "rng" in state and replay.signature(state["rng"]) != meta.get("rng_sha256"):
                continue
            lora.load_adapter_state(self.runtime.student, state["adapter"])
            if self.runtime.policy_hash() != meta["policy_hash"]:
                continue
            optimizer.load_state_dict(state["optimizer"])
            if "rng" in state:
                replay.restore(state["rng"])
            if changes := h100_recovery.changes(state.get("environment"), h100_recovery.environment()):
                print("resume environment changed: " + ", ".join(changes), flush=True)
            if backup:
                self._promote_backup(meta, rows, digest)
            elif source != published:
                # Publish the exact manifest verified against the weights and history before reusing it.
                self._check_guard()
                write_json(published, meta)
            return rows, step
        raise ValueError(f"{latest}: checkpoint has no valid generation; preserving weights and history")

    def _promote_backup(self, meta, rows, digest):
        latest, previous = self.out / "latest.pt", self.out / "previous.pt"
        published = self.out / "latest.json"
        # Leave the backup in place through a second interruption during recovery.
        tmp = self.out / f".recover-{uuid.uuid4().hex}.tmp"
        try:
            shutil.copyfile(previous, tmp)
            if sha256_file(tmp) != meta["sha256"]:
                raise ValueError("checkpoint copy failed verification")
            self._check_guard()
            write_json(self.out / "latest.next.json", meta)
            write_jsonl(self.out / "updates.jsonl", rows)
            tmp.replace(latest)
            write_json(published, meta)
            write_json(self.out / "recovery.json", {"step": meta["step"], "bad_sha256": digest,
                                                     "restored_sha256": meta["sha256"], "time": time.time()})
        finally:
            tmp.unlink(missing_ok=True)

    def _check_guard(self):
        guard = getattr(self, "guard", None)   # subclasses that skip __init__ have none
        if guard is not None and guard():
            raise LeaseLost(f"{self.out}: lease taken over by another worker; this run stops without results")

    def _gpu_seconds(self, rows):
        """Training GPU-seconds of this run so far (design v14 gpu_budget): summed update seconds x its GPUs."""
        return sum(float(r.get("seconds", 0.)) for r in rows) * int(self.plan["gpu_budget"]["gpus"])

    def _progress(self, step, total, rows, budget):
        """progress.json for `opdgrid queue status` (not read by training)."""
        try:
            extra = {}
            if self.plan.get("gpu_budget"):   # design v14: the stop is the GPU-time target, not the step count
                extra = {"gpu_spent": round(self._gpu_seconds(rows), 1),
                         "gpu_target": self.plan["gpu_budget"]["target_gpu_seconds"]}
            now = {"stage": "train", "done": step, "total": total, **extra}
            self._first = attempt_start(getattr(self, "_first", None), now)
            write_json(self.out / "progress.json", {**now, "responses": sum(r.get("responses", 0) for r in rows),
                                                    "budget": budget, "time": time.time(), "from": self._first})
        except OSError:
            pass

    def _checkpoint(self, optimizer, step):
        path = self.out / "latest.pt"
        tmp = path.with_name(f"latest.pt.tmp{os.getpid()}")
        rng = replay.capture()
        torch.save({"adapter": lora.adapter_state(self.runtime.student), "optimizer": optimizer.state_dict(),
                    "rng": rng, "environment": h100_recovery.environment(), "step": step}, tmp)
        with tmp.open("rb") as saved:
            os.fsync(saved.fileno())
        meta = {"step": step, "sha256": sha256_file(tmp), "plan_hash": self.plan_hash,
                "rng_sha256": replay.signature(rng),
                "policy_hash": self.runtime.policy_hash()}
        if hasattr(self, "_history_hash"):
            meta["history"] = self._history_hash
        self._check_guard()
        write_json(self.out / "latest.next.json", meta)
        tmp.replace(path)
        write_json(self.out / "latest.json", meta)

    def step(self, optimizer, index, spec, budget_left=None):
        method = spec.get("method", self.plan["kind"])
        began = time.monotonic()
        if method == "sft":
            row = self.sft_step(optimizer, spec)
        elif method == "opd":
            row = self.opd_step(optimizer, spec)
        elif method == "rl":
            row = self.rl_step(optimizer, spec, budget_left=budget_left)
        elif method == "fixed":
            row = self.fixed_step(optimizer, spec)
        else:
            raise ValueError(f"unknown method {method}")
        row["method"], row["seconds"] = method, time.monotonic() - began
        return row

    def _finish(self, optimizer):
        params = list(self.runtime.parameters().values())
        norm = torch.nn.utils.clip_grad_norm_(params, float(self.plan.get("clip", 1.)))
        if not torch.isfinite(norm):
            raise RuntimeError("nonfinite gradient")
        self._optimizer_started = True
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.runtime.student.eval()
        return float(norm)

    # ---------------------------------------------------------------- SFT
    def sft_step(self, optimizer, spec):
        runtime = self.runtime
        targets = [self.plan["targets"][i] for i in spec["targets"]]
        tokens = sum(len(t["response_ids"]) for t in targets)
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        total = 0.
        for t in targets:
            prompt = runtime.student_prompt(self.dataset.problem(t["item"], t["unit"]))
            logp, _ = runtime.student_logprob_and_kl(prompt, t["response_ids"])
            loss = -logp.sum() / tokens
            loss.backward()
            total += float(loss.detach())
        norm = self._finish(optimizer)
        return {"loss": total, "tokens": tokens, "sequences": len(targets), "gradient_norm": norm,
                "items": [[t["item"], t["unit"]] for t in targets]}

    # ---------------------------------------------------------------- stored teacher solutions (design v21)
    def fixed_step(self, optimizer, spec):
        runtime = self.runtime
        problem = self.dataset.problem(spec["item"], spec["unit"])
        ids = [self.plan["targets"][i]["response_ids"] for i in spec["targets"]]
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        prompt, losses = fixed_backward(runtime, problem, ids, self.plan["objective"])
        norm = self._finish(optimizer)
        return {"item": spec["item"], "unit": spec["unit"], "cycle": spec.get("cycle", 0),
                "objective": self.plan["objective"], "responses": 0, "sequences": len(ids),
                "target_tokens": [len(x) for x in ids], "prompt_tokens": prompt, "loss": sum(losses) / len(losses),
                "gradient_norm": norm}

    # ---------------------------------------------------------------- rollouts
    def rollouts(self, spec):
        runtime = self.runtime
        rollout = self.plan["rollout"]
        problem = self.dataset.problem(spec["item"], spec["unit"])
        prompt = runtime.student_prompt(problem)
        seeds = rollout_seeds(self.plan["seed"], rollout.get("tag", "r0"), spec["item"], spec["unit"],
                              spec.get("cycle", 0), rollout["samples"])
        max_new = rollout["max_new"]
        if isinstance(max_new, dict):
            max_new = max_new[length_group(spec["unit"])]
        samples = runtime.sample(runtime.student, [prompt] * len(seeds), seeds, max_new=max_new,
                                 batch_seqs=int(self.plan.get("sample_batch", 32)))
        for s in samples:
            s["text"] = runtime.decode(s["response_ids"])
        texts = [s["text"] for s in samples]
        if self.thinking:   # reward and records from the answer part; no "</think>" = no answer = wrong
            texts = [answer_part(x) for x in texts]
        scores = score_responses(texts, [problem] * len(samples), executor=self.executor,
                                 truncated=[s["truncated"] for s in samples], identifier=self.identifier)
        for s, sc in zip(samples, scores):
            s["score"] = sc
            if self.thinking:
                s["think_closed"] = think_closed(s["text"])
        return problem, prompt, samples

    @staticmethod
    def _common(samples):
        return {"response_tokens": [len(s["response_ids"]) for s in samples],
                "truncated": [int(s["truncated"]) for s in samples],
                "c": [s["score"]["c"] for s in samples], "format": [s["score"]["format"] for s in samples],
                "r": [s["score"].get("r") for s in samples],   # design v8: target-language ratio (MGSM; else None)
                "lenient": [s["score"]["lenient"] for s in samples],
                **({"think_closed": [s["think_closed"] for s in samples]}   # design v11 thinking runs only
                   if samples and "think_closed" in samples[0] else {})}

    # ---------------------------------------------------------------- OPD
    def opd_step(self, optimizer, spec):
        runtime = self.runtime
        problem, prompt, samples = self.rollouts(spec)
        probe = None
        if "v36" in spec:
            from .v36_train import Step
            probe = Step(spec["v36"], samples, problem["unit"], self.identifier, self.plan.get("objective"))
        condition = spec.get("condition", "T-def")
        teacher_prompt = runtime.teacher_prompt(problem, condition)
        first = int(self.plan.get("segment_first", 16))
        unit = problem["unit"]
        route = (self.plan.get("teacher_routes") or {}).get(unit)   # design v22: this language's teacher adapter
        if self.plan.get("teacher_routes"):
            runtime.route_teacher(route["task"])
        with runtime.teacher_ready():  # one device move for the 4 teacher passes
            teacher = [runtime.teacher_logprobs(teacher_prompt, s["response_ids"], unit=unit)
                       if s["response_ids"] else (None, []) for s in samples]
        reference = None
        if "v27_arm" in self.plan and spec["v27_alpha"] < 1:
            from .v27_strength import mixed_objective, reference_logprobs
            reference = reference_logprobs(runtime, self.v27_reference, prompt, samples)
            teacher_kls, reference_kls = [], []
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        kl_seg = {k: 0. for k in SEGMENTS}
        tok_seg = {k: 0 for k in SEGMENTS}
        losses, kl_means, mass = [], [], []
        name = self.plan.get("objective", "fkl")
        rewards = [s["score"]["strict"] for s in samples]
        # design v7 rkl_sample_rew: the strict reward of the same samples, group-normalised as in rl_step
        advantages = grpo_advantages(rewards).tolist() if name == "rkl_sample_rew" else [None] * len(samples)
        weight = float(self.plan.get("reward_weight", 1.0))
        token_adv = []
        for i, (s, (logq, teacher_mass), adv) in enumerate(zip(samples, teacher, advantages)):
            if not s["response_ids"]:
                continue
            labels = segments(runtime.tokenizer, s["response_ids"], self.eos, unit=unit, first=first)
            if reference is None:
                objective, record = runtime.student_objective(prompt, s["response_ids"], logq, name,
                                                              advantage=adv, weight=weight)
            else:
                objective, record, teacher_kl, reference_kl = mixed_objective(
                    runtime, prompt, s["response_ids"], logq, reference[i], spec["v27_alpha"])
                teacher_kls.append(teacher_kl)
                reference_kls.append(reference_kl)
            if adv is not None:
                token_adv.append(float(record.abs().mean()))
            loss = (probe.loss(i, objective, record) if probe else objective.mean()) / len(samples)
            loss.backward()
            kl = record
            detached = record.cpu().tolist()
            for value, lab in zip(detached, labels):
                kl_seg[lab] += value
                tok_seg[lab] += 1
            losses.append(float(kl.detach().mean()))
            kl_means.append(sum(detached) / len(detached))
            mass.append(sum(teacher_mass) / len(teacher_mass) if teacher_mass else None)
        measurements = probe.finish(runtime.parameters()) if probe else {}
        norm = self._finish(optimizer) if losses else None
        row = {"item": spec["item"], "unit": unit, "cycle": spec.get("cycle", 0), "condition": condition,
               "objective": name,
               **measurements,
               "responses": len(samples), "loss": sum(losses) / len(losses) if losses else None,
               "kl_mean": sum(kl_means) / len(kl_means) if kl_means else None,
               "kl_by_segment": kl_seg, "tokens_by_segment": tok_seg,
               "teacher_mass": [x for x in mass if x is not None],
               "strict_rewards": rewards, "gradient_norm": norm, **self._common(samples),
               **({"teacher_adapter": route["task"]} if route else {}),
               **({"prompt_tokens": len(prompt), "teacher_prompt_tokens": len(teacher_prompt)}
                  if self.plan.get("record_cost") else {})}
        if "v27_arm" in self.plan:
            tokens, scored = sum(row["response_tokens"]), len(kl_means)
            row.update(v27_arm=self.plan["v27_arm"], v27_alpha=spec["v27_alpha"],
                       teacher_tokens=tokens, teacher_input_tokens=tokens + scored * len(teacher_prompt),
                       reference_tokens=tokens if reference is not None else 0,
                       reference_input_tokens=tokens + scored * len(prompt) if reference is not None else 0,
                       teacher_kl=_mean(teacher_kls) if reference is not None else row["kl_mean"],
                       reference_kl=_mean(reference_kls) if reference is not None else None,
                       response_ids=[s["response_ids"] for s in samples],
                       language_ok=[language_ok(s["score"]) for s in samples])
        if name == "rkl_sample_rew":   # design v7 records: |a_t| mean, |A_hat| mean, rewards mixed in the group
            row.update(reward_weight=weight, advantages=advantages,
                       token_advantage_abs_mean=sum(token_adv) / len(token_adv) if token_adv else None,
                       reward_advantage_abs_mean=sum(abs(a) for a in advantages) / len(advantages),
                       mixed_rewards=int(len(set(rewards)) > 1))
        return row

    # ---------------------------------------------------------------- RL
    def rl_step(self, optimizer, spec, budget_left=None):
        runtime = self.runtime
        # Dynamic sampling: try the candidate problems in order until one gives mixed rewards (spec["candidates"],
        # built by experiment.rl_candidates; the first is spec["item"]). Retry j uses rollout cycle + 1000 j.
        candidates = spec.get("candidates") or [spec["item"]]
        if budget_left is not None:
            candidates = candidates[:max(1, budget_left // self.plan["rollout"]["samples"])]
        tries = []
        key = self.plan.get("reward", "strict")   # design v13: "lenient" = last-number score; v3-v12: strict
        for j, item in enumerate(candidates):
            sub = dict(spec, item=item, cycle=spec.get("cycle", 0) + 1000 * j)
            problem, prompt, samples = self.rollouts(sub)
            details = {}
            if "v26_arm" in self.plan:
                from .v26 import training_signal
                rewards = [s["score"]["strict"] for s in samples]
                shaped, details = training_signal(samples, rewards, self.plan["v26_arm"], self.identifier,
                                                  spec["unit"].split("-", 1)[1])
            elif key in V17_REWARDS:
                rewards = [s["score"]["strict"] for s in samples]
                progress = 0.
                if key == "adaptive-lang":
                    budget = self.plan.get("rollout_budget")
                    if budget_left is None or budget != 512:
                        raise ValueError("adaptive-lang requires the remaining 512-response training budget")
                    progress = (budget - budget_left + j * len(samples)) / (budget - len(samples))
                shaped, details = components(samples, key, progress)
                details["zero_advantage"] = int(not shaped.any())
            elif key == "random":   # design v15: a reward that does not depend on the response (Bernoulli 0.5, seeded)
                rewards = [int(stable_seed(self.plan["seed"], "random-reward", sub["unit"], item, sub["cycle"], k)
                               % 2) for k in range(len(samples))]
            elif key == LANGUAGE_REWARD:   # design v16: strict-correct and reasoning in the question language
                rewards = [language_reward(s["score"]) for s in samples]
            else:
                rewards = [s["score"][key] for s in samples]
            tries.append({"item": item, "rewards": rewards, **(details if key in V17_REWARDS else {}),
                          **({"strict_rewards": [s["score"]["strict"] for s in samples]} if key != "strict" else {}),
                          **({"language_ok": [language_ok(s["score"]) for s in samples]}
                             if key == LANGUAGE_REWARD else {}),
                          **({"prompt_tokens": len(prompt)} if self.plan.get("record_cost") else {}),
                          **self._common(samples)})
            informative = bool(shaped.any()) if details else len(set(rewards)) > 1
            if informative:
                break
        advantages = shaped if details else rloo_advantages(rewards) if self.plan.get("advantage") == "rloo" else \
            grpo_advantages(rewards)
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        losses = []
        zero = not informative
        if not zero:
            for s, a in zip(samples, advantages.tolist()):
                if not s["response_ids"]:
                    continue
                logp, _ = runtime.student_logprob_and_kl(prompt, s["response_ids"])
                loss = -a * logp.mean() / len(samples)
                loss.backward()
                losses.append(float(loss.detach()) * len(samples))
            norm = self._finish(optimizer)
        else:
            # All advantages are exactly 0, so the policy-gradient loss has a zero gradient. As in the English runs
            # (which backpropagated the zero loss), AdamW still steps with zero gradients: its moments decay and
            # earlier momentum still moves the weights. Zero gradients are set directly instead of a forward pass.
            for parameter in runtime.parameters().values():
                parameter.grad = torch.zeros_like(parameter)
            norm = self._finish(optimizer)
        group = "all_correct" if all(rewards) else ("all_wrong" if not any(rewards) else "mixed")
        return {"item": item, "scheduled_item": spec["item"], "tries": tries, "unit": spec["unit"],
                "responses": sum(len(t["rewards"]) for t in tries),
                "cycle": spec.get("cycle", 0), "rewards": rewards,
                "reward_mean": sum(rewards) / len(rewards), "advantages": advantages.tolist(), "group": group, **details,
                "zero_advantage": int(zero), "loss": sum(losses) / len(losses) if losses else 0.,
                "gradient_norm": norm, **self._common(samples),
                **({"reward": key, "strict_rewards": [s["score"]["strict"] for s in samples]}
                   if key != "strict" else {}),
                **({"language_ok": [language_ok(s["score"]) for s in samples]} if key == LANGUAGE_REWARD else {})}


def fixed_backward(runtime, problem, ids, objective):
    """Backward pass on stored responses `ids` of one problem: "ce" = -log p of the stored tokens, "fkl" / "rkl_sample"
    = the OPD objectives on the same tokens (the runtime needs its teacher). Per-response token means, averaged over
    the responses. Returns (prompt tokens, losses)."""
    prompt = runtime.student_prompt(problem)
    if objective == "ce":
        teacher = [None] * len(ids)
    else:
        with runtime.teacher_ready():
            teacher = [runtime.teacher_logprobs(runtime.teacher_prompt(problem, "T-def"), x)[0] for x in ids]
    losses = []
    for x, logq in zip(ids, teacher):
        if objective == "ce":
            each = -runtime.student_logprob_and_kl(prompt, x)[0]
        else:
            each, _ = runtime.student_objective(prompt, x, logq, objective)
        (each.mean() / len(ids)).backward()
        losses.append(float(each.detach().mean()))
    return len(prompt), losses


def loss_tokens(rows):
    """Response tokens that carried a loss: the student's (OPD) or the stored solutions' (design v21 "fixed")."""
    return sum(sum(r.get("target_tokens") or r.get("response_tokens") or []) for r in rows)


def summarize_updates(rows):
    """Run-level records of §5.5."""
    out = {"updates": len(rows)}
    tokens = [t for r in rows for t in r.get("response_tokens", [])]
    if tokens:
        truncated = [t for r in rows for t in r["truncated"]]
        c = [t for r in rows for t in r["c"]]
        fmt = [t for r in rows for t in r["format"]]
        out.update(mean_rollout_tokens=sum(tokens) / len(tokens), rollout_truncation_rate=sum(truncated) / len(truncated),
                   rollout_c_rate=sum(c) / len(c), rollout_format_rate=sum(fmt) / len(fmt), rollout_responses=len(tokens),
                   rollout_c_by_quarter=_quarters([r["c"] for r in rows if r.get("c")]))
        closed = [t for r in rows for t in r.get("think_closed") or []]
        if closed:   # design v11: share of rollouts whose thinking ended within the rollout cap
            out["rollout_think_closed_rate"] = sum(closed) / len(closed)
    rl = [r for r in rows if r["method"] == "rl"]
    if rl:
        groups = [r["group"] for r in rl]
        out["rl"] = {"updates": len(rl), "group_shares": {g: groups.count(g) / len(groups)
                                                          for g in ("all_correct", "all_wrong", "mixed")},
                     "reward_mean": sum(r["reward_mean"] for r in rl) / len(rl),
                     "zero_advantage_updates": sum(r["zero_advantage"] for r in rl),
                     "problems_tried": sum(len(r.get("tries", [None])) for r in rl),
                     "first_try_zero_advantage": sum(
                         r["tries"][0].get("zero_advantage", len(set(r["tries"][0]["rewards"])) == 1)
                         if r.get("tries") else r["zero_advantage"] for r in rl),
                     "per_update_group": groups}
    opd = [r for r in rows if r["method"] == "opd"]
    if opd:
        kl = {k: sum(r["kl_by_segment"][k] for r in opd) for k in SEGMENTS}
        tok = {k: sum(r["tokens_by_segment"][k] for r in opd) for k in SEGMENTS}
        kl_total, tok_total = sum(kl.values()), sum(tok.values())
        marker = [x for r in opd for x in r["teacher_mass"]]
        out["opd"] = {"updates": len(opd), "loss_mean": _mean([r["loss"] for r in opd]),
                      "kl_mean": _mean([r["kl_mean"] for r in opd]),
                      "kl_share": {k: (kl[k] / kl_total if kl_total else None) for k in SEGMENTS},
                      "kl_share_convention": (sum(kl[k] for k in CONVENTION_SEGMENTS) / kl_total if kl_total else None),
                      "token_share_convention": (sum(tok[k] for k in CONVENTION_SEGMENTS) / tok_total
                                                 if tok_total else None),
                      "token_share": {k: (tok[k] / tok_total if tok_total else None) for k in SEGMENTS},
                      "kl_to_token_share_ratio": {k: ((kl[k] / kl_total) / (tok[k] / tok_total)
                                                      if kl_total and tok[k] else None) for k in SEGMENTS},
                      "teacher_mass_mean": _mean(marker),
                      "loss_by_update": [r["loss"] for r in opd]}
    sft = [r for r in rows if r["method"] == "sft"]
    if sft:
        out["sft"] = {"updates": len(sft), "loss_first": sft[0]["loss"], "loss_last": sft[-1]["loss"],
                      "tokens": sum(r["tokens"] for r in sft), "sequences": sum(r["sequences"] for r in sft)}
    return out


def _quarters(per_update):
    """Mean of a per-update list of 0/1 values in each quarter of the run (convention drift over training)."""
    if not per_update:
        return None
    n = len(per_update)
    out = []
    for q in range(4):
        part = [x for r in per_update[q * n // 4:(q + 1) * n // 4] for x in r]
        out.append(sum(part) / len(part) if part else None)
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
