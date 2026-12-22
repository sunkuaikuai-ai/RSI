#!/usr/bin/env bash
set -euo pipefail
case "$1" in
  perf-p)
    mkdir -p -- "$OUT_DIR"
    exec vllm bench serve --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
      --model "$SERVED_MODEL_NAME" --tokenizer "$MODEL_PATH" --dataset-name random \
      --random-input-len 32768 --random-output-len 1 --random-range-ratio 0 \
      --max-concurrency 1 --num-prompts 8 --num-warmups 4 --ignore-eos --temperature 0 \
      --seed 42 --disable-tqdm --save-result --save-detailed --result-dir "$OUT_DIR" \
      --result-filename bench_result.json ;;
  perf-d)
    export MODEL="$SERVED_MODEL_NAME" TOKENIZER="$MODEL_PATH" USE_FAKE_PREFILL=1 DP_SIZE=4
    exec bash "$TOOL/performance/vllmlc.sh" ;;
  acc-pd)
    command -v evalscope >/dev/null || { echo '请先准备 EvalScope 镜像' >&2; exit 2; }
    export ACC_BATCH=32 ACC_LIMIT=None
    exec bash "$TOOL/acc/client-evalscope-gpqa.sh" true gpqa_diamond ;;
  *) exit 2 ;;
esac
