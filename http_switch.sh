#!/usr/bin/env bash
set -euo pipefail
: "${ROOT:?}" "${MODEL:?}"
cd "$ROOT"
port=${PORT:-19087}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CPATH="$ROOT/headers/usr/include/python3.14:$ROOT/headers/usr/include${CPATH:+:$CPATH}"
export VLLM_MAX_NUM_BAD_WORDS=512 VLLM_MAX_BAD_WORDS_TOTAL_TOKENS=16384
unset VLLM_ENABLE_V1_MULTIPROCESSING
export BAD_WORDS_BENCH_STATE="$ROOT/ab/http-switch.state"
"$ROOT/env/bin/python" ab/switch_setup.py
export PYTHONPATH="$ROOT/source-switch"
setsid "$ROOT/env/bin/python" -m vllm.entrypoints.cli.main serve "$MODEL" \
    --served-model-name qwen --host 127.0.0.1 --port "$port" --dtype bfloat16 \
    --language-model-only --max-model-len 320 --max-num-seqs 64 \
    --max-num-batched-tokens 1024 --gpu-memory-utilization 0.50 \
    --no-enable-prefix-caching --disable-uvicorn-access-log --seed 73 \
    > ab/http-switch.server.log 2>&1 &
pid=$!
stop_server() { kill -TERM -- "-$pid" 2>/dev/null || :; wait "$pid" || :; }
trap stop_server EXIT
ready=0
for _ in {1..175}; do
    if curl --noproxy '*' -fsS "http://127.0.0.1:$port/health" -o /dev/null 2>/dev/null; then ready=1; break; fi
    kill -0 "$pid" 2>/dev/null || { tail -25 ab/http-switch.server.log; exit 1; }
    sleep 2
done
[[ $ready == 1 ]]
no_proxy=127.0.0.1 "$ROOT/env/bin/python" ab/http_interleaved.py \
    "http://127.0.0.1:$port" "$BAD_WORDS_BENCH_STATE" ab/http-switch.csv
