"""Check the diagrams without a browser or rebuild them with project-local Archify."""

import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKILL = ROOT / ".agents/skills/archify"
OUT = ROOT / ".archify"
UPSTREAM = "https://github.com/tt-a1i/archify.git"
PIN = "4e9bcf344738873b4ae4601aee8be5a47262ddfa"
TREE = "773b39bc84f300ccfeed319abd138aac99f6ac64"
SPECS = {p.stem: p for p in sorted((HERE / "specs").glob("*.json"))}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, timeout=120)


def install():
    if not SKILL.exists():
        SKILL.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SKILL.parent) as tmp:
            git(tmp, "init", "-q")
            git(tmp, "fetch", "-q", "--no-tags", "--depth=1", UPSTREAM, PIN)
            tree = git(tmp, "rev-parse", "FETCH_HEAD:archify").decode().strip()
            require(tree == TREE, "Unexpected Archify tree")
            git(tmp, "checkout", "-q", "FETCH_HEAD", "--", "archify")
            (Path(tmp) / "archify").rename(SKILL)
    release = json.loads((SKILL / "skill-release.json").read_text(encoding="utf-8"))
    require(release["version"] == "3.5.0", "Different local version, kept in place")
    print("Archify", release["version"], SKILL.relative_to(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check():
    manifest = load(HERE / "verified.json")
    revision = manifest["revision"]
    require(manifest["archify"] == PIN, "Archify pin mismatch")
    require(set(SPECS) == set(manifest["files"]) ==
            {p.stem for p in (HERE / "images").glob("*.svg")}, "Spec/image list mismatch")
    require({f"opd-v{i}" for i in range(3, 29)} <= set(SPECS), "Incomplete experiment list")
    tree = set(git(ROOT, "ls-tree", "-r", "--name-only", revision).decode().splitlines())
    lengths = {}
    references = links = 0
    for name, spec in SPECS.items():
        record = manifest["files"][name]
        svg = HERE / "images" / (name + ".svg")
        require(digest(spec) == record["json"] and digest(svg) == record["svg"], f"Changed pair: {name}")
        doc = load(spec)
        meta = doc["meta"]
        require(meta["repository"]["revision"] == revision and meta["output"] == name + ".html", name)
        require(meta.get("parentHref", "overview.html") == "overview.html", name)
        image = ET.parse(svg).getroot()
        require(image.tag.endswith("}svg") and "viewBox" in image.attrib, name)
        for tag in image.iter():
            require(tag.tag.rsplit("}", 1)[-1] not in {"script", "foreignObject"}, name)
            for attr, value in tag.attrib.items():
                key = attr.rsplit("}", 1)[-1].lower()
                require(not key.startswith("on"), name)
                if key == "href":
                    require(value.startswith(("#", "data:")), name)
        refs = [r for c in doc["components"] for r in c["sources"]]
        refs.extend(r for edge in doc["connections"] for r in edge["citations"])
        for r in refs:
            p = r["path"]
            require(p in tree, p)
            if "line" in r:
                if p not in lengths:
                    lengths[p] = len(git(ROOT, "show", f"{revision}:{p}").splitlines())
                require(1 <= r["line"] <= r.get("end_line", r["line"]) <= lengths[p], str(r))
        references += len(refs)
    visible = set()
    prefix = "https://github.com/33modeling/opd-multilingual/blob/" + revision + "/"
    for md in list(HERE.glob("*.md")) + [
            ROOT / p / "README.md" for p in ("", "src/opdgrid", "src/mlopd", "mathcode", "mathcode/src/mcopd")]:
        for url in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf-8")):
            if md.parent != HERE and "archify/" not in url:
                continue
            if url.startswith(prefix):
                require(url[len(prefix):].split("#")[0] in tree, url)
            elif url.startswith("https://"):
                continue
            else:
                f = (md.parent / url.split("#")[0]).resolve()
                require(f.is_relative_to(ROOT) and f.is_file(), f"{md}: {url}")
                if f.suffix == ".svg":
                    visible.add(f.stem)
            links += 1
    require(visible == set(SPECS), "Missing diagram links")
    index = (HERE / "files.md").read_text(encoding="utf-8")
    for path in tree:
        if path.endswith((".py", ".sh", "pyproject.toml")) or path.startswith(
                ("configs/", "mathcode/configs/", ".githooks/")):
            require(f"({prefix}{path})" in index, f"Missing file: {path}")
    print(f"{len(SPECS)} diagrams, {references} source references, {links} links verified")


def render(names):
    require((SKILL / "bin/archify.mjs").is_file(), "Run with --install first")
    if names == ["all"]:
        names = list(SPECS)
    require(set(names) <= set(SPECS), "Unknown diagram name")
    OUT.mkdir(exist_ok=True)
    for name in dict.fromkeys(["overview", *names]):
        spec = SPECS[name]
        print("Rendering", name, flush=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            stage = Path(tmp)
            page = name + ".html"
            svg = name + ".svg"
            review = stage / "review"
            review.mkdir()
            subprocess.run(["node", SKILL / "bin/archify.mjs", "finalize", "architecture",
                            spec, page, "--repo-root", ROOT, "--out-dir", review,
                            "--quality", "showcase", "--json"], cwd=stage, check=True,
                           stdout=subprocess.DEVNULL, timeout=150)
            result = load(next(review.glob("*summary.json")))
            require(result["ok"] and all(g == "pass" for g in result["gates"].values())
                    and result["repositoryReferences"]["status"] == "verified"
                    and digest(spec) == result["specification"]["sha256"]
                    and digest(stage / page) == result["artifact"]["sha256"], name)
            subprocess.run(["node", SKILL / "bin/export-svg.mjs", page, svg, "auto"],
                           cwd=stage, check=True, timeout=90)
            # Archify emits CSS with trailing blanks. Keep Git exports deterministic.
            (stage / svg).write_bytes(re.sub(rb"[ \t]+$", b"", (stage / svg).read_bytes(), flags=re.M))
            for filename in (page, svg):
                (stage / filename).replace(OUT / filename)
    index()


def index():
    items = []
    def order(name):
        number = re.match(r"opd-v(\d+)", name)
        return name != "overview", int(number[1]) if number else 0, name

    for name in sorted(SPECS, key=order):
        if (OUT / (name + ".html")).is_file():
            title = html.escape(load(SPECS[name])["meta"]["title"])
            items.append(f'<a href="{name}.html">{title}</a>')
    (OUT / "index.html").write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>OPD 구조도</title><style>body{font:1rem/1.5 system-ui;margin:5% auto;'
        'padding:0 16px;max-width:56rem;color:#163050}a{display:block;padding:.7rem;'
        'color:#174566;text-decoration:none;border-bottom:1px solid #dae3ec}'
        'a:hover,a:focus{background:#eff7ff}</style><h1>OPD 실험 구조도</h1>'
        + "\n".join(items) + "</html>\n", encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Fetch pinned Archify in this checkout")
    parser.add_argument("--render", nargs="+", metavar="NAME", help="Render named diagrams or all locally")
    parser.add_argument("--check", action="store_true", help="Verify tracked diagrams and links offline")
    args = parser.parse_args()
    if args.check or not (args.install or args.render):
        check()
    if args.install:
        install()
    if args.render:
        render(args.render)
