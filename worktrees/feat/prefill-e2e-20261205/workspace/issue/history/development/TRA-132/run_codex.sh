#!/usr/bin/env bash
set -uo pipefail
export PATH="/public2/home/laibao/.nvm/versions/node/v22.22.0/bin:$PATH"
LANE_DIR="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/_lanes_20261210_batch2/TRA-132"
OUT_DIR="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/TRA-132"
mkdir -p "$OUT_DIR/build" "$OUT_DIR/torch_ext"
rm -f "$OUT_DIR/codex.exit"
codex exec \
  --dangerously-bypass-approvals-and-sandbox \
  --skip-git-repo-check \
  -C "$LANE_DIR" \
  -m codex/gpt-6.2-astra \
  -c 'model_reasoning_effort="high"' \
  -c 'service_tier="fast"' \
  - < "$OUT_DIR/prompt.md" 2>&1 | tee "$OUT_DIR/codex.log"
rc=${PIPESTATUS[0]}
echo "$rc" > "$OUT_DIR/codex.exit"
echo "[DONE] lane=TRA-132 rc=$rc at $(date '+%F %T')" | tee -a "$OUT_DIR/codex.log"
exit "$rc"
