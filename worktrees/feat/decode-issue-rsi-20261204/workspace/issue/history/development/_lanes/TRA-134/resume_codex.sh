#!/usr/bin/env bash
set -uo pipefail
export PATH="/public2/home/laibao/.nvm/versions/node/v22.22.0/bin:$PATH"
LANE="/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-134"
SID="01a25ea5-458e-7bf1-ac04-48193f12d16f"
cd "$LANE"
rm -f "$LANE/codex.exit"
{
  echo ""
  echo "================ RESUMED AT $(date '+%F %T %z') (SID=$SID) ================"
} >> "$LANE/codex.log"
codex exec resume \
  -m "codex/gpt-6.2-astra" \
  -c 'model_reasoning_effort="high"' \
  -c 'service_tier="priority"' \
  --dangerously-bypass-approvals-and-sandbox \
  --skip-git-repo-check \
  -o "$LANE/FINAL_REPORT.md" \
  "$SID" \
  "之前进程因外部中断而停止。请接续你刚才的进度，严格遵守原 PROMPT.md 的全部隔离规则与验收门禁，继续完成代码优化、单卡 L1 对齐与 Cold-L2 HIP Graph 验证、导出干净增量补丁（git diff phase2-base + git apply --check），并在对应交付目录写出 SUMMARY.md。" \
  >> "$LANE/codex.log" 2>&1 &
CPID=$!
echo "$CPID" > "$LANE/codex.pid"
wait "$CPID"
RC=$?
echo "$RC" > "$LANE/codex.exit"
echo "================ EXITED RC=$RC AT $(date '+%F %T %z') ================" >> "$LANE/codex.log"
