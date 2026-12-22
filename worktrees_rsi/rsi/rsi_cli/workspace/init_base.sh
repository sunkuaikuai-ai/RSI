#!/usr/bin/env bash
# 用法: bash init_base.sh /path/to/worktrees_rsi
# 在 base/workspace/ifb 生成同时包含 P、D 的 IFB。不创建 Git 工作树，不起服。
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 1 ]] || die "用法: bash $0 <worktrees_rsi 根目录>"
root=$(realpath -e -- "$1")
base="$root/base"
p_src="$root/feat/prefill/workspace/ifb"
d_src="$root/feat/decode/workspace/ifb"
dst="$base/workspace/ifb"

[[ -d $base && ! -e $dst && ! -L $dst ]] || die "目标已存在或 base 缺失: $dst"
[[ -f $p_src/runtime.sh && -f $d_src/runtime.sh ]] || die "缺少 feat 阶段 IFB 模板"
[[ $(realpath -m "$dst") == "$dst" ]] || die "base IFB 路径包含软链接: $dst"

mkdir -p -- "$base/workspace"
tmp=$(mktemp -d "$base/workspace/.ifb.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

cp -L -- "$p_src/runtime.sh" "$tmp/"
mkdir "$tmp/p" "$tmp/d"
cp -L -- "$p_src/p/"*.sh "$p_src/p/"*.py "$tmp/p/"
cp -L -- "$d_src/d/"*.sh "$d_src/d/"*.py "$tmp/d/"
assets=assets/prof_p
lib=dpsk-v41-dp8ep8-lib
mkdir -p "$tmp/$assets"
cp -L -- "$p_src/$assets/"*.json "$tmp/$assets/"
ln -s -- "$(realpath -e "$p_src/$assets/$lib")" "$tmp/$assets/$lib"
chmod --reference="$p_src" "$tmp"

mv -nT -- "$tmp" "$dst"
[[ ! -e $tmp ]] || die "目标在复制期间已被其他任务创建"
trap - EXIT
printf 'Base IFB 已初始化: %s\n' "$dst"
