#!/usr/bin/env bash
# Launch from a Linux NVIDIA Docker host. Reuse cached image layers and public Hub downloads.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
if [[ ${1:-} == "--help" ]]; then
    echo 'Usage: bash competition/token_diet/score_model.sh --model LOCAL_DIR_OR_HUB_ID --seed INT [--revision HUB_COMMIT] [--output NEW_EXTERNAL_DIR] [--manifest PINNED_JSONL] [--limit N]'
    exit
fi
args=()
mounts=()
output=
while (($#)); do
    [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
    case "$1" in
        --output) output=$2 ;;
        --model)
            if [[ -d "$2" ]]; then
                mounts+=(--volume "$(cd "$2" && pwd -P):/input-model:ro")
                args+=(--model /input-model)
            else
                args+=("$1" "$2")
            fi ;;
        --manifest)
            [[ -f "$2" ]] || { echo "Missing manifest: $2" >&2; exit 2; }
            mounts+=(--volume "$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2"):/input-manifest.jsonl:ro")
            args+=(--manifest /input-manifest.jsonl) ;;
        --seed|--limit|--revision) args+=("$1" "$2") ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift 2
done
if [[ -z "$output" ]]; then
    output=$(mktemp -d "${TMPDIR:-/tmp}/halo-smallmath.XXXXXXXX")
else
    mkdir -p "$output"
fi
output=$(cd "$output" && pwd -P)
case "$output/" in "$root/"*) echo 'Choose an output directory outside the checkout.' >&2; exit 2 ;; esac
echo "SmallMath results: $output" >&2
# Build with an empty context. Mount the required code and a dedicated cache with no host Hub credentials.
image=$(docker build --quiet - < "$root/competition/token_diet/Dockerfile.modal")
exec docker run --rm --init --gpus 1 --shm-size=8g \
    --volume "$root/halo:/workspace/halo:ro" --volume "$root/scripts:/workspace/scripts:ro" \
    --volume "$root/competition/token_diet:/workspace/competition/token_diet:ro" \
    --volume "halo-token-diet-public-cache:/hf" --volume "$output:/output" "${mounts[@]}" \
    -e HF_HOME=/hf -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 -e PYTHONPATH=/workspace -e PYTHONUNBUFFERED=1 \
    -w /workspace "$image" python3 competition/token_diet/score_model.py "${args[@]}" --output /output
