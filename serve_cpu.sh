#!/usr/bin/env bash
# CPU settings used for the paired studies in STUDY.md and PROTOCOL.md.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./serve_cpu.sh [--dry-run]
Set QWEN_GGUF to the first model shard. Set LLAMA_SERVER to an executable
path or command name (default: llama-server on PATH).
The server listens only on 127.0.0.1:18347. Inherited LLAMA_ARG_* overrides
are ignored. --dry-run checks paths and prints the command without starting it.
EOF
}

fail() {
    printf 'serve_cpu.sh: %s\n' "$1" >&2
    exit 2
}

if (( $# )); then
    (( $# == 1 )) || fail 'Expected only --dry-run or --help'
    case $1 in
        --help|-h) usage; exit 0 ;;
        --dry-run) ;;
        *) fail 'Unknown argument. See --help' ;;
    esac
fi

model=${QWEN_GGUF-}
[[ -n $model ]] || fail 'Set QWEN_GGUF to the first model shard'
[[ -f $model && -r $model && -s $model ]] ||
    fail "QWEN_GGUF must point to a readable, nonempty file: $model"
if [[ $model == -* ]]; then
    model=./$model
fi
server=${LLAMA_SERVER:-llama-server}
if [[ $server != */* ]]; then
    server=$(type -P -- "$server") || fail 'Cannot find LLAMA_SERVER on PATH'
fi
[[ -f $server && -x $server ]] || fail "LLAMA_SERVER is not executable: $server"
type -P nice >/dev/null || fail 'Cannot find nice on PATH'

# Keep unrelated llama.cpp presets from changing the study's configuration.
for name in "${!LLAMA_ARG_@}"; do
    unset "$name"
done
export CUDA_VISIBLE_DEVICES=""
command_line=(
    nice -n 12 -- "$server" --model "$model"
    --host 127.0.0.1 --port 18347 --jinja --reasoning-format deepseek
    --ctx-size 4096 --fit off --n-gpu-layers 0 --parallel 1
    --threads 8 --threads-batch 8 --alias qwen4
)
if [[ ${1-} == --dry-run ]]; then
    printf 'CUDA_VISIBLE_DEVICES=""'
    printf ' %q' "${command_line[@]}"
    printf '\n'
    exit 0
fi
exec "${command_line[@]}"
