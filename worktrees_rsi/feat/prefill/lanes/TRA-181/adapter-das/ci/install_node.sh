#!/bin/sh
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Put a pinned node into the image for the ui export round-trip tests in the
# HCU lanes (tests/adapter/test_paged_mqa_aiter_dispatch.py). nodejs.org is
# reached through the intranet egress, which is erratic: the same 30 MiB
# tarball took 28 s in run 47282873292 and ran past the 5 min step cap in
# 47281360878 and 47285763114 (2026-12-04), before any test started. The
# mirrors are no way out: from inside a container aliyun served 21 KB/s and
# the intranet PyPI mirror took 10 min for its node wheel. So the tarball is
# kept on the shared volume the lanes already use (ci_public), fetched from
# nodejs.org only once, and a dropped fetch resumes instead of restarting.
#
# Usage:  bash ci/install_node.sh
# Leaves /opt/node-v<version>-linux-x64 and the /usr/local/bin/node symlink.
#         The lanes symlink instead of writing $GITHUB_PATH: this self-hosted
#         container runner does not apply the PATH file (46640406283).
#         INSTALL_NODE_CACHE_DIR (default /ci_public/adapter-das/cache/node)
#         overrides the cache directory; empty disables the cache.
#         INSTALL_NODE_URL overrides the tarball URL (tests only).
set -e

version=24.18.0
dir="node-v${version}-linux-x64"
tarball="${dir}.tar.xz"
url="${INSTALL_NODE_URL:-https://nodejs.org/dist/v${version}/${tarball}}"
# What nodejs.org publishes in SHASUMS256.txt for this tarball.
sha256=55aa7153f9d88f28d765fcdad5ae6945b5c0f98a36881703817e4c450fa76742
cache_dir="${INSTALL_NODE_CACHE_DIR-/ci_public/adapter-das/cache/node}"
cached="${cache_dir}/${tarball}"

check() { echo "${sha256}  $1" | sha256sum -c - >/dev/null 2>&1; }

if [ ! -x "/opt/${dir}/bin/node" ]; then
    work="$(mktemp -d)"
    if [ -n "${cache_dir}" ] && [ -f "${cached}" ] && check "${cached}"; then
        cp "${cached}" "${work}/"
        echo "install_node: ${tarball} from ${cached}"
    else
        started="$(date +%s)"
        # -c: a dropped connection resumes from the bytes already on disk
        (cd "${work}" && wget --progress=dot:giga -c --tries=10 --timeout=30 --waitretry=5 "${url}")
        check "${work}/${tarball}" || { echo "::error::${tarball} from ${url} does not match SHA-256 ${sha256}"; exit 1; }
        echo "install_node: ${tarball} from ${url} in $(( $(date +%s) - started ))s"
        if [ -n "${cache_dir}" ]; then
            # The cache only saves the next run the download: a volume that is
            # missing or read-only must not fail this step.
            if mkdir -p "${cache_dir}" 2>/dev/null \
                && cp "${work}/${tarball}" "${cache_dir}/.${tarball}.$$" 2>/dev/null \
                && mv -f "${cache_dir}/.${tarball}.$$" "${cached}" 2>/dev/null; then
                echo "install_node: cached at ${cached}"
            else
                rm -f "${cache_dir}/.${tarball}.$$"
                echo "::warning::install_node: could not cache ${tarball} in ${cache_dir}"
            fi
        fi
    fi
    tar -xf "${work}/${tarball}" -C /opt
    rm -rf "${work}"
fi
ln -sfn "/opt/${dir}/bin/node" /usr/local/bin/node
node --version
