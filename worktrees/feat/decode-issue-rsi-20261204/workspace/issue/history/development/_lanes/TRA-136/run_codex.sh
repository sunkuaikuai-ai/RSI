#!/usr/bin/env bash
set -euo pipefail
export PATH="/public2/home/laibao/.nvm/versions/node/v22.22.0/bin:$PATH"
LANE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-136"
exec codex exec \
  -m "codex/gpt-6.2-astra" \
  -c 'model_reasoning_effort="high"' \
  -c 'service_tier="priority"' \
  --dangerously-bypass-approvals-and-sandbox \
  --skip-git-repo-check \
  -C "$LANE" \
  -o "$LANE/FINAL_REPORT.md" \
  - < "$LANE/PROMPT.md" > "$LANE/codex.log" 2>&1
