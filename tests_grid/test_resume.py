"""A sampling call killed part-way continues from its saved rows and gives the rows of an uninterrupted call."""
import pytest

from conftest import make_model, make_tokenizer


class Killed(RuntimeError):
    pass


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    from opdgrid.runtime import Runtime
    from opdgrid.util import read_json
    from pathlib import Path
    base = tmp_path_factory.mktemp("models")
    tokenizer = make_tokenizer(base / "tok")
    paths = {}
    for name, layers, seed in (("Qwen3-0.6B", 1, 1), ("Qwen3-1.7B", 2, 2)):
        make_model(base / name, tokenizer, layers=layers, seed=seed)
        tokenizer.save_pretrained(base / name)
        paths[name] = str(base / name)
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs" / "grid.json")["runtime"]
    cfg = {**cfg, "device": "cpu", "dtype": "float32", "max_context": 1024, "local_files_only": True}
    return Runtime({"student": paths["Qwen3-0.6B"], "teacher": paths["Qwen3-1.7B"], "revisions": {}}, cfg,
                   adapter_seed=1, load_student=True, load_teacher=True, gpus=1)


def problems(n):
    return [{"id": f"p{i}", "unit": "math", "set": "gsm8k", "task": "math", "lang": "en", "answer": str(2 * i),
             "question": f"Tom has {i} apples and buys {i} more." + " Why?" * (i % 3)} for i in range(n)]


@pytest.mark.parametrize("role,stats", [("student", False), ("student", True), ("initial", False), ("teacher", False)])
def test_killed_sampling_continues(runtime, tmp_path, monkeypatch, role, stats):
    from opdgrid import resume
    from opdgrid.measure import network
    prompts = [runtime.tokenizer.encode(p["question"], add_special_tokens=False) for p in problems(6) for _ in range(2)]
    seeds = list(range(len(prompts)))
    kw = dict(max_new=10, **({"stats": True} if stats else {}))
    with network(runtime, role) as model:
        reference = runtime.sample(model, prompts, seeds, batch_seqs=4, **kw)
        real, calls, limit = type(runtime).sample, [], [2]

        def sample(self, net, rows, *a, **k):
            if len(calls) >= limit[0]:
                raise Killed()
            calls.append(len(rows))
            return real(self, net, rows, *a, **k)
        monkeypatch.setattr(type(runtime), "sample", sample)
        path = tmp_path / "x.jsonl"
        with pytest.raises(Killed):
            resume.saved_sample(runtime, model, prompts, seeds, path=path, role=role, batch_seqs=4, **kw)
        assert len(resume.read_lines(path)) == 8
        with open(path, "a") as handle:
            handle.write('{"key": "x')                     # a write cut by the kill
        calls.clear()
        limit[0] = 99
        got = resume.saved_sample(runtime, model, prompts, seeds, path=path, role=role, batch_seqs=4, **kw)
        assert got == reference and calls == [4]
        other = "initial" if role == "student" else "student"
        calls.clear()
        resume.saved_sample(runtime, model, prompts, seeds, path=path, role=other, batch_seqs=4, **kw)
        assert calls == [4, 4, 4]                          # rows of another network are not used


def test_rows_are_written_once_per_interval(tmp_path, monkeypatch):
    from opdgrid import resume
    now = [0.]
    monkeypatch.setattr(resume.time, "monotonic", lambda: now[0])
    saver = resume.Saver(tmp_path / "x.jsonl")
    for k in range(9):
        now[0] += 600
        saver.add([{"k": k}])
        assert len(resume.read_lines(saver.path)) == (6 if k >= 5 else 0)
    saver.close()
    assert len(resume.read_lines(saver.path)) == 9
