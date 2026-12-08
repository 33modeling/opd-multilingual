#!/usr/bin/env bash
# Copy each paper source (paper/, mathcode/paper/) into an Overleaf-ready folder
# (overleaf/, mathcode/overleaf/), then compile a copy in a temp dir to check it.
# Upload the folder's files to the Overleaf project; main document main.tex, compiler pdfLaTeX.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
pack() {
  local src="$1" dst="$2" name="$3"
  rm -rf "$dst"; mkdir -p "$dst"
  cp "$src"/main.tex "$src"/macros.tex "$src"/acl.sty "$src"/acl_natbib.bst "$src"/custom.bib "$dst"/
  cp -r "$src"/sections "$dst"/
  [ -f "$src/main.pdf" ] && cp "$src/main.pdf" "$dst"/
  cat > "$dst/README.md" <<R
# Overleaf upload folder

Generated from \`${src#$root/}/\` by \`scripts/build_overleaf.sh\`; do not edit here (edit the source and rerun).
Upload these files to the Overleaf project as they are (folders included).
Main document: \`main.tex\`. Compiler: pdfLaTeX. \`main.pdf\` is the local build.
R
  local tmp; tmp="$(mktemp -d)"
  (cd "$dst" && cp -r main.tex macros.tex acl.sty acl_natbib.bst custom.bib sections "$tmp"/)
  (cd "$tmp" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1) \
    || { echo "OVERLEAF CHECK FAILED: $name"; rm -rf "$tmp"; exit 1; }
  test -s "$tmp/main.pdf"; rm -rf "$tmp"
  echo "overleaf: ${dst#$root/}/ (compiles)"
}
pack "$root/paper" "$root/overleaf" opd-multilingual-acl2027-overleaf
pack "$root/mathcode/paper" "$root/mathcode/overleaf" opd-mathcode-overleaf
