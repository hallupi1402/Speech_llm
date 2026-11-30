#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
upstream_dir="$repo_dir/references/AVSRCocktail"
upstream_commit=$(git -C "$repo_dir" rev-parse HEAD:references/AVSRCocktail)

if ! git -C "$upstream_dir" cat-file -e "$upstream_commit^{commit}" 2>/dev/null; then
    echo "Run git submodule update --init references/AVSRCocktail first." >&2
    exit 1
fi

mkdir -p "$repo_dir/artifacts"
run_dir=$(mktemp -d "$repo_dir/artifacts/avsrcocktail-run.XXXXXX")
git -C "$upstream_dir" archive "$upstream_commit" | tar -x -C "$run_dir"
cp -R "$repo_dir/avsrcocktail/." "$run_dir/"
printf '%s\n' "$run_dir"
