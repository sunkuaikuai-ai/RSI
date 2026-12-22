#!/usr/bin/env bash
# 用法: bash init_lane.sh decode TRA-169-v2 /path/to/worktrees_rsi
# 仅初始化 IFB，不创建 Git 工作树。启动前 lane 下需有 adapter-das、vllm-hcu，
# 热更新默认使用 rsi/tools/rsibox，可通过 RSIPOD_ROOT 指定。结果写入 lane/workspace/verification/ifb。
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }
[[ ( $# == 2 || $# == 3 ) && $1 =~ ^(prefill|decode)$ && $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] ||
  die "用法: bash $0 {prefill|decode} <lane 名称> [worktrees_rsi 根目录]"
root=$(realpath -e -- "${3:-$PWD}")
feature="$root/feat/$1"
src="$feature/workspace/ifb"
dst="$feature/lanes/$2/workspace/ifb"
side=${1:0:1}
[[ -d $feature/lanes && -f $src/runtime.sh && -f $src/$side/bench_${side}.sh && -f $src/$side/serve_${side}.sh ]] ||
  die "未找到完整的 $1 IFB 和 lanes 目录，请确认 worktrees_rsi 根目录: $root"
[[ ! -e $dst && ! -L $dst ]] || die "已存在，拒绝覆盖: $dst"
[[ $(realpath -m "$dst") == "$dst" ]] || die "lane 路径包含软链接: $dst"
mkdir -p -- "${dst%/*}"
tmp=$(mktemp -d "${dst%/*}/.ifb.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

# 复制真实文件，防止 realpath 将运行路径解析回模板工作区。
mkdir "$tmp/$side"
cp -L -- "$src/runtime.sh" "$tmp/"
cp -L -- "$src/$side/bench_${side}.sh" "$src/$side/serve_${side}.sh" "$src/$side/"*.py "$tmp/$side/"
if [[ $side == p ]]; then
  assets=assets/prof_p
  lib=dpsk-v41-dp8ep8-lib
  mkdir -p "$tmp/$assets"
  cp -L -- "$src/$assets/"*.json "$tmp/$assets/"
  target=$(realpath -e "$src/$assets/$lib")
  ln -s -- "$target" "$tmp/$assets/$lib"
fi
chmod --reference="$src" "$tmp"
mv -nT -- "$tmp" "$dst"
[[ ! -e $tmp ]] || die "已存在，拒绝覆盖: $dst"
trap - EXIT
printf 'IFB 已独立初始化: %s\n' "$dst"
