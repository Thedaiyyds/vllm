#!/usr/bin/env bash
set -euo pipefail
# Set ROOT and MODEL to the experiment directory and local Qwen model.
: "${ROOT:?}" "${MODEL:?}"
port=${PORT:-19086}
cd "$ROOT"
file=vllm/v1/worker/gpu/sample/bad_words.py
if [ ! -d source-base ]; then
    cp -al source source-base
    cp ab/base.py "source-base/$file.original"
    mv "source-base/$file.original" "source-base/$file"
fi
cmp "source-base/$file" ab/base.py
cmp "source/$file" ab/candidate.py
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CPATH="$ROOT/headers/usr/include/python3.14:$ROOT/headers/usr/include${CPATH:+:$CPATH}"
export VLLM_MAX_NUM_BAD_WORDS=512 VLLM_MAX_BAD_WORDS_TOTAL_TOKENS=16384
unset VLLM_ENABLE_V1_MULTIPROCESSING
stop_server() {
    if [[ -n ${pid:-} ]] && kill -0 -- "-$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || :
        wait "$pid" || :
        for _ in {1..50}; do
            kill -0 -- "-$pid" 2>/dev/null || break
            sleep 0.2
        done
        kill -KILL -- "-$pid" 2>/dev/null || :
    fi
    pid=
}
trap stop_server EXIT
for arm in A1 B1 B2 A2; do
    tree=source
    [[ $arm == B* ]] || tree=source-base
    export PYTHONPATH="$ROOT/$tree"
    setsid "$ROOT/env/bin/python" -m vllm.entrypoints.cli.main serve "$MODEL" \
        --served-model-name qwen --host 127.0.0.1 --port "$port" \
        --dtype bfloat16 --language-model-only --max-model-len 320 --max-num-seqs 64 \
        --max-num-batched-tokens 1024 --gpu-memory-utilization 0.50 \
        --no-enable-prefix-caching --disable-uvicorn-access-log --seed 73 \
        > "ab/long-$arm.server.log" 2>&1 &
    pid=$!
    ready=0
    for _ in {1..175}; do
        if curl --noproxy '*' -fsS "http://127.0.0.1:$port/health" -o /dev/null 2>/dev/null; then ready=1; break; fi
        kill -0 "$pid" 2>/dev/null || { tail -40 "ab/long-$arm.server.log"; exit 1; }
        sleep 2
    done
    if [[ $ready != 1 ]]; then tail -40 "ab/long-$arm.server.log"; exit 1; fi
    no_proxy=127.0.0.1 "$ROOT/env/bin/python" ab/http_bench_long.py "http://127.0.0.1:$port" "$arm" "ab/long-$arm.csv"
    stop_server
done
