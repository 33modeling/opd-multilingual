"""Model downloads on demand. A task downloads the models it needs the first time one is missing, instead of
setup downloading every model (about 120 GB) before any task can start.

Active only when OPDGRID_FETCH=1 (scripts/grid/run.sh sets it); tests and local paths load as before.
State lives under $HF_HUB_CACHE/.opdgrid/ on the shared volume:
  <name>.ok        {"repo", "revision"}: snapshot complete; every node loads exactly this commit
  <name>.lock/     mkdir lock of the node downloading it (owner = "<host> <pid> <node> <start>", touched every 30 s)
  <name>.progress  {"repo", "gb", "total_gb", "host", "time"} for status
A download runs in a child process. When its bytes on disk do not grow for `stall` seconds (stuck mirror, NFS file
lock that never returns) it is killed and started again, switching between hf-mirror.com and huggingface.co.
Before a download, a copy of the same commit in the shared model folder ($OPDGRID_LOCAL_MODELS) is linked into the cache
(shared_copy)."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from .lease import gone, node_id, pid_start, server_time

HOST = socket.gethostname().split(".")[0]


CHILDREN = {}


class ModelWait(RuntimeError):
    """Not a task failure: the model is being downloaded (here or on another node); the worker runs other work."""


def enabled():
    return os.environ.get("OPDGRID_FETCH") == "1"


def is_hub_id(repo):
    """'org/name' on the Hub; a local path (absolute, relative, or existing) is loaded as it is."""
    return (isinstance(repo, str) and repo.count("/") == 1 and not repo.startswith((".", "/", "~"))
            and not Path(repo).exists())


class ModelMissing(RuntimeError):
    """The Hub says the repo or revision does not exist: a real failure of the task, not a wait."""


def cache():
    return Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "hub").expanduser()


def state_dir():
    d = cache() / ".opdgrid"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _name(repo):
    return repo.replace("/", "--")


def ready(repo):
    """Pinned revision of a complete download, or None."""
    path = state_dir() / f"{_name(repo)}.ok"
    try:
        record = json.loads(path.read_text())
        if record.get("from") and not _complete(repo, record["revision"]):   # the shared copy it links to was removed
            return None
        return record["revision"]
    except (OSError, ValueError, KeyError):
        return None


def _lock_stale(lock, stale):
    try:
        owner = (lock / "owner").read_text().split()
    except OSError:
        owner = []
    if len(owner) == 4 and owner[3].isdigit() and gone({"node": owner[2], "pid": owner[1], "start": int(owner[3])}):
        return True      # an owner of older code (host and pid only) is judged by its age: host names repeat
    try:
        now = server_time(lock.parent)
    except OSError:
        now = time.time()
    try:
        age = now - max((lock / "owner").stat().st_mtime, lock.stat().st_mtime)
    except OSError:
        return True
    return age > stale


def _take(lock, stale):
    for _ in range(2):
        try:
            lock.mkdir()
            (lock / "owner").write_text(f"{HOST} {os.getpid()} {node_id()} {pid_start(os.getpid())}\n")
            return True
        except FileExistsError:
            if not _lock_stale(lock, stale):
                return False
            subprocess.run(["rm", "-rf", str(lock)], check=False)
    return False


def _size_gb(repo):
    """Bytes of the repo in the cache, each file once (snapshots link to blobs; finished files can also be real
    files in the snapshot), including partial *.incomplete downloads."""
    seen, total = set(), 0
    for root, _, files in os.walk(cache() / f"models--{_name(repo)}"):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return total / 2 ** 30


def _complete(repo, revision):
    """Every weight file the snapshot names is there and not empty (a download that ran out of disk is not ok)."""
    return _holds_weights(cache() / f"models--{_name(repo)}" / "snapshots" / revision)


FILES = ("*.json", "*.safetensors", "*.txt", "*.model", "*.jinja")
_said = set()


def _commit_of(folder):
    """The Hub commit of a model folder: a cache snapshot is named after it; `hf download --local-dir` notes it per
    file in .cache/huggingface/download/. None when unknown or not the same for every weight file and the config."""
    if folder.parent.name == "snapshots":
        return folder.name
    commits = set()
    for f in [folder / "config.json", *folder.glob("*.safetensors")]:
        try:
            commits.add((folder / ".cache/huggingface/download" / f"{f.name}.metadata").read_text().split()[0])
        except (OSError, IndexError):
            return None
    return commits.pop() if len(commits) == 1 else None


def _holds_weights(folder):
    index = folder / "model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        return bool(names) and (folder / "config.json").exists() and all((folder / n).stat().st_size > 0 for n in names)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def shared_copy(repo, revision=None, *, log=print):
    """Use a copy in $OPDGRID_LOCAL_MODELS (<name>, <org>/<name>, <org>--<name> or a Hub cache) in place of a download:
    its files are linked into the cache as the snapshot of its commit, so every task loads it as a downloaded one.
    Only a complete copy whose commit is known, and is the pinned one, is used: another commit would change results.
    Returns the commit or None; says once why a copy is not used."""
    root = os.environ.get("OPDGRID_LOCAL_MODELS")
    if not root:
        return None
    org, name = repo.split("/", 1)
    places = [Path(root) / org / name, Path(root) / f"{org}--{name}"]
    if revision:       # without a pin nothing tells whose model a folder with only the short name holds
        places.insert(0, Path(root) / name)
    for hub in (Path(root), Path(root) / "hub"):
        places += sorted((hub / f"models--{org}--{name}" / "snapshots").glob("*"))
    for folder in places:
        try:
            if not folder.is_dir():
                continue
            commit = _commit_of(folder)
            why = "a weight file is missing or empty" if not _holds_weights(folder) else \
                "its Hub commit is not recorded" if not commit else \
                f"it is commit {commit[:12]}, pinned is {revision[:12]}" if revision and commit != revision else None
            if why is None:
                snap = cache() / f"models--{_name(repo)}" / "snapshots" / commit
                snap.mkdir(parents=True, exist_ok=True)
                for f in {f for pattern in FILES for f in folder.glob(pattern)}:
                    if not (snap / f.name).exists():
                        (snap / f.name).unlink(missing_ok=True)       # a link whose target is gone
                        (snap / f.name).symlink_to(f.resolve())
                if _complete(repo, commit):
                    (state_dir() / f"{_name(repo)}.ok").write_text(
                        json.dumps({"repo": repo, "revision": commit, "from": str(folder)}) + "\n")
                    log(f"{repo}: using the copy in {folder} (revision {commit[:12]}), no download")
                    return commit
                why = "it could not be linked into the cache"
        except OSError as error:
            why = str(error)
        if folder not in _said:
            _said.add(folder)
            log(f"{repo}: the copy in {folder} is not used: {why}")
    return None


CHILD = r"""
import json, sys
from huggingface_hub import HfApi, snapshot_download
repo, revision = sys.argv[1], sys.argv[2] or None
revision = revision or HfApi().model_info(repo).sha
snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
print(json.dumps({"revision": revision}))
"""


def _total_gb(repo, revision):
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        return sum((s.size or 0) for s in info.siblings) / 2 ** 30
    except Exception:  # noqa: BLE001 - only for the progress line
        return None


def download(repo, revision=None, *, log=print, stall=600, tries=8, stale=300, tick=15., child_code=None):
    """Download `repo` under the shared lock. Returns the revision, or raises ModelWait when another node holds the
    lock (it is downloading) or every try failed."""
    done = ready(repo)
    if done:
        return done
    d = state_dir()
    lock = d / f"{_name(repo)}.lock"
    if not _take(lock, stale):
        owner = (lock / "owner").read_text().split()[0] if (lock / "owner").exists() else "?"
        raise ModelWait(f"{repo} is being downloaded on {owner}")
    stop = threading.Event()

    def beat():
        while not stop.wait(30):
            try:
                os.utime(lock / "owner")
            except OSError:
                pass
    threading.Thread(target=beat, daemon=True).start()
    try:
        done = ready(repo)
        if done:
            return done
        if child_code is None:
            done = shared_copy(repo, revision, log=log)
            if done:
                return done
        endpoints = [os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com", "https://huggingface.co"]
        endpoints = list(dict.fromkeys(endpoints))
        total = None
        for attempt in range(tries):
            endpoint = endpoints[attempt % len(endpoints)]
            env = {**os.environ, "HF_ENDPOINT": endpoint, "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_HUB_ETAG_TIMEOUT": "60",
                   "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                   "HF_XET_HIGH_PERFORMANCE": "1"}
            if total is None and child_code is None:
                os.environ["HF_ENDPOINT"] = endpoint
                total = _total_gb(repo, revision)
            log(f"download {repo} via {endpoint} (try {attempt + 1}/{tries}"
                + (f", {total:.1f} GB" if total else "") + ")")
            child = CHILDREN[repo] = subprocess.Popen([sys.executable, "-c", child_code or CHILD, repo, revision or ""], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
            out = []
            reader = threading.Thread(target=lambda: out.extend(child.stdout), daemon=True)
            reader.start()
            last_gb, last_grow, last_log = _size_gb(repo), time.time(), 0.
            while child.poll() is None:
                time.sleep(tick)
                gb = _size_gb(repo)
                now = time.time()
                if gb > last_gb + 0.01:
                    last_gb, last_grow = gb, now
                try:
                    (d / f"{_name(repo)}.progress").write_text(json.dumps(
                        {"repo": repo, "gb": round(gb, 2), "total_gb": round(total, 2) if total else None,
                         "host": HOST, "time": now}))
                except OSError:
                    pass
                if now - last_log >= 120:
                    log(f"download {repo}: {gb:.1f}" + (f"/{total:.1f}" if total else "") + " GB")
                    last_log = now
                if now - last_grow > stall:
                    log(f"download {repo} stuck for {stall // 60:.0f} min at {gb:.1f} GB; restarting")
                    try:
                        os.killpg(child.pid, 9)
                    except OSError:
                        child.kill()
                    break
            child.wait()
            reader.join(5)
            got = next((json.loads(x)["revision"] for x in reversed(out) if x.startswith("{")), None)
            if child.returncode == 0 and got and (child_code is not None or _complete(repo, got)):
                revision = got
                (d / f"{_name(repo)}.ok").write_text(json.dumps({"repo": repo, "revision": revision}) + "\n")
                (d / f"{_name(repo)}.progress").unlink(missing_ok=True)
                log(f"download {repo} complete ({_size_gb(repo):.1f} GB, revision {revision[:12]})")
                return revision
            if out:
                log(f"download {repo} failed: {''.join(out[-3:]).strip()[-400:]}")
                text = "".join(out)
                if any(k in text for k in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError")):
                    raise ModelMissing(f"{repo}@{revision or 'main'}: {''.join(out[-1:]).strip()[-300:]}")
            time.sleep(min(60, 10 * (attempt + 1)) if tick >= 1 else 0)
        raise ModelWait(f"{repo}: {tries} download tries failed; trying again later")
    finally:
        stop.set()
        child = CHILDREN.pop(repo, None)
        if child is not None and child.poll() is None:   # stopped (Ctrl-C / TERM): the download stops too
            try:
                os.killpg(child.pid, 9)
            except OSError:
                pass
        subprocess.run(["rm", "-rf", str(lock)], check=False)
        try:
            (d / f"{_name(repo)}.progress").unlink(missing_ok=True)
        except OSError:
            pass


def ensure(repo, revision=None, *, log=print):
    """Revision to load `repo` at; downloads it first when missing (OPDGRID_FETCH=1 only)."""
    if not enabled() or not is_hub_id(repo):
        return revision
    done = ready(repo)
    if done:
        if revision and done != revision:
            raise RuntimeError(f"{repo}: downloaded revision {done} differs from the pinned {revision}")
        return done
    return download(repo, revision, log=log)


def downloads():
    """Progress records of downloads in flight (for status)."""
    if not enabled() and not os.environ.get("HF_HUB_CACHE"):
        return []
    d = cache() / ".opdgrid"
    out = []
    for p in sorted(d.glob("*.progress")) if d.exists() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if not ready(rec.get("repo", "")) and time.time() - rec.get("time", 0) < 900:
            out.append(rec)
    return out


def wanted(cfg):
    """Every model of the queue as "<repo>" or "<repo>=<pinned commit>" (prefetch arguments): a prefetch without the pin
    stores the newest commit, and every task of a pinned model then fails."""
    g, pins = cfg["grid"], cfg.get("model_revisions") or {}
    names = sorted(set(g["students"]) | set(g["teachers"]) | {g["handoff_teacher"]})
    return [f"{n}={pins[n]}" if pins.get(n) else n for n in names]


if __name__ == "__main__":   # prefetch: python -m opdgrid.models <repo>[=<revision>]... (smallest first; skips what others hold)
    os.environ["OPDGRID_FETCH"] = "1"
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))   # run the cleanup (child, lock) on TERM
    pins = dict(a.partition("=")[::2] for a in sys.argv[1:])
    left = [r for r in pins if is_hub_id(r)]   # a local path is loaded as it is (no download)
    signal.signal(signal.SIGINT, lambda *a: sys.exit(130))
    log = lambda m: print(time.strftime("%H:%M:%S"), f"[{HOST}] prefetch:", m, flush=True)  # noqa: E731
    while left:
        busy = []
        for repo in left:
            try:
                got = download(repo, pins[repo] or None, log=log)
                if pins[repo] and got != pins[repo]:
                    log(f"PROBLEM {repo}: the cache holds {got}, pinned is {pins[repo]}; its tasks will fail")
            except ModelWait as e:
                busy.append(repo)
                log(str(e))
        if busy:
            time.sleep(60)
        left = [r for r in busy if not ready(r)]
    log("every model is downloaded")
