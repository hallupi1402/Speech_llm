#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AVSR_DIR="$ROOT/references/AVSRCocktail"
TOKENIZER_DIR="$ROOT/references/viCocktail"
AVSR_REV="51107b66864c42687638a00df8dd398ec9210872"
TOKENIZER_REV="ad644a77e8e3177aa7422510302c11de5282fa26"

if [[ ! -d "$AVSR_DIR/.git" ]]; then
  git clone https://github.com/nguyenvulebinh/AVSRCocktail.git "$AVSR_DIR"
fi
git -C "$AVSR_DIR" fetch --depth 1 origin "$AVSR_REV"
git -C "$AVSR_DIR" checkout --detach "$AVSR_REV"

if [[ ! -d "$TOKENIZER_DIR/.git" ]]; then
  git clone https://github.com/nguyenvulebinh/viCocktail.git "$TOKENIZER_DIR"
fi
git -C "$TOKENIZER_DIR" fetch --depth 1 origin "$TOKENIZER_REV"
git -C "$TOKENIZER_DIR" checkout --detach "$TOKENIZER_REV"

test -f "$TOKENIZER_DIR/unigram2048.model"
test -f "$TOKENIZER_DIR/unigram2048_units.txt"
