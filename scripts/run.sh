#!/usr/bin/env bash
# The command of this project. Every project uses the same path and the same words:
#   bash scripts/run.sh                 start on a node (setup once, then the shared queue including v18)
#   bash scripts/run.sh status          progress
#   bash scripts/run.sh report          results as one text file
# It runs scripts/grid/run.sh with the same arguments. That file stays where the registered designs name it
# (configs/prereg-*.json record its path and hash), and `bash scripts/grid/run.sh` keeps working.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"   # "sh scripts/run.sh" works too
git -C "$(dirname "${BASH_SOURCE[0]}")" config --get core.hooksPath >/dev/null 2>&1 || git -C "$(dirname "${BASH_SOURCE[0]}")" config core.hooksPath .githooks 2>/dev/null || true   # .githooks/post-merge shows AGENTS.md
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grid/run.sh" "$@"
