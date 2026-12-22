set -euo pipefail
site=$(python3 -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
adapter=hcu_adapter/kernels/pcp_fork.py
plugin=hcu_vllm_das/v41_pcp_layer_split.py
echo "d4176eccec92486f3f490b58dc6fe2b49d9aa31aa9d83204ebe97435bdb43245  $site/$adapter" | sha256sum -c -
echo "11d7105ff31afab2ecd5177ba1eaea004bed77674653ff28f18460af95c519bd  $site/$plugin" | sha256sum -c -
overlay=$(mktemp -d /tmp/tra137.XXXXXXXX)
cp -a "$site/hcu_adapter" "$site/hcu_vllm_das" "$overlay/"
cp /tra137/adapter-das/"$adapter" "$overlay/$adapter"
cp /tra137/vllm-hcu/adapter_extension/src/"$plugin" "$overlay/$plugin"
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
sha256sum "$overlay/$adapter" "$overlay/$plugin"
