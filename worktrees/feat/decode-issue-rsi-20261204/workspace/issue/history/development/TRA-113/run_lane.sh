#!/usr/bin/env bash
set -u
lane=$1
out=$2
code=0
codex -a never exec --skip-git-repo-check -C "$lane" -s workspace-write --add-dir "$out" -m codex/gpt-6.2-sol - < "$out/prompt.md" > "$out/codex.log" 2>&1 || code=$?
if (( code )) && grep -Eq 'ERROR:.*(503 Service Unavailable|model_not_found|server is currently overloaded|no available upstream|unexpected status 503)' "$out/codex.log"; then
  mv -- "$out/codex.log" "$out/codex.sol-failed.log"
  code=0
  codex -a never exec --skip-git-repo-check -C "$lane" -s workspace-write --add-dir "$out" -m group/codex-fast - < "$out/prompt.md" > "$out/codex.log" 2>&1 || code=$?
fi
printf '%s\n' "$code" > "$out/codex.exit"
exit "$code"
