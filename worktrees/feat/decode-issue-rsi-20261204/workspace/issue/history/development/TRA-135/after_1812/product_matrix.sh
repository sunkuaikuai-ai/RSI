#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd -P)
out=$(mktemp -d "$d/product.XXXXXXXX"); echo "$out"
for world in 1 2; do
 for v in base checkpoint candidate; do bash "$d/product_case.sh" "$out/${v}_$world" "$world" "$v"; done
done
for v in candidate checkpoint base; do bash "$d/product_case.sh" "$out/${v}_2_repeat" 2 "$v"; done
for v in base candidate; do bash "$d/product_case.sh" "$out/${v}_160" 1 "$v" --m 24 48 --layers 160; done
