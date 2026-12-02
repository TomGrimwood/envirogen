#!/usr/bin/env bash
# Build a drawing and render all its preview cameras (same as `uv run trenchgen build <drawing> --preview`):
#   ./preview.sh examples/sketch.png [--pt] [--cameras other.usd]
# Extra build options go in TRENCH_ARGS, e.g. TRENCH_ARGS="--preset main".
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
img=$(realpath "$1"); shift
# shellcheck disable=SC2086
exec uv run --project "$here" trenchgen build "$img" ${TRENCH_ARGS:-} --preview "$@"
