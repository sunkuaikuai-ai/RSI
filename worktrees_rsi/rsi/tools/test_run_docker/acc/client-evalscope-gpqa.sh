#!/usr/bin/env bash
set -euo pipefail

# 如需评测多模态数据集（MMMU、MathVista），请额外安装：
# pip install 'evalscope[vlmeval]' -U

# 用法: bash evalscope_more_client.sh [enable_thinking] [datasets]

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'

位置参数:
  $1  enable_thinking  true|false，默认见脚本配置区域
  $2  datasets         逗号分隔，默认见脚本配置区域
  $3+ 预留扩展参数（当前版本忽略）

示例:
  bash evalscope_more_client.sh true aa_lcr,gpqa_diamond,mmmu,math_vista
EOF
    exit 0
fi

if ((BASH_VERSINFO[0] < 4)); then
    echo "错误: 需要 Bash 4+（当前: ${BASH_VERSION}），请用 bash4+/linux 环境运行" >&2
    exit 1
fi

# ==================== 配置区域（按需修改）====================



model_path="${MODEL_PATH:?}"
ip=127.0.0.1
port=30010
batch="${ACC_BATCH:-16}"
# 默认 limit: None/空=全部；int=前N条；float=前N%
limit="${ACC_LIMIT:-None}"

base_data_path="${ACC_DATA_PATH:?}"

# 命令行未传参时的默认值
default_enable_thinking=true
# 注意：evalscope 中 ll-acr 对应的数据集 ID 通常为 aa_lcr（Artificial Analysis Long Context Reasoning）
# 如果确认是其他 ID，请替换 aa_lcr 为正确名称
#default_datasets_csv="math_vista"
default_datasets_csv="humaneval,mmmu,gpqa_diamond,math_vista"

# 与 datasets 一一对应的自定义路径；空则走 base_data_path 匹配
custom_paths=()

# 按数据集覆盖 limit（只写差异值，语义同 limit）
declare -A dataset_limits=(
    # [gpqa_diamond]=100
)

# 扁平扩展配置: key=value,key2=value2
declare -A dataset_configs=(
    # [humaneval]="review_timeout=30"
)

# 嵌套 JSON，原样并入 --dataset-args
declare -A dataset_configs_json=(
    # 对多模态数据集可设置图片压缩等参数
    [mmmu]='{"max_image_bytes": 5242880}'
    [math_vista]='{"max_image_bytes": 5242880}'
)

# 默认 generation_config 模板；__ENABLE_THINKING__ 由命令行 $1 / 默认值自动替换
#generation_config_template='{"timeout":120000,"max_tokens":15384,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"enable_thinking":__ENABLE_THINKING__}}}'

#原本"max_tokens":262144
generation_config_template='{"timeout":600000,"max_tokens":524288,"temperature":0.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":__ENABLE_THINKING__}}}'

# 按数据集覆盖 generation_config（只写差异字段）
declare -A dataset_generation_configs=(
#    [gpqa_diamond]='{"max_tokens": 8192}'
#    [aa_lcr]='{"max_tokens": 8192}'
)

# ==================== 工具函数（一般无需改动）====================

die() {
    echo "错误: $*" >&2
    exit 1
}

info() {
    echo "[INFO] $*" >&2
}

warn() {
    echo "[WARNING] $*" >&2
}

trim_space() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

json_escape_string() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    printf '%s' "$s"
}

require_json() {
    local label="$1"
    local payload="$2"
    if ! python3 -c 'import json,sys; json.loads(sys.argv[1])' "$payload" 2>/dev/null; then
        die "${label} 不是合法 JSON: ${payload}"
    fi
}

normalize_name() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | sed 's/[_-]//g'
}

find_dataset_dir() {
    local search_path="$1"
    local dataset_name="$2"
    local dataset_normalized dirname dirname_normalized dir
    dataset_normalized=$(normalize_name "$dataset_name")

    for dir in "${search_path}"/*/; do
        [[ -d "$dir" ]] || continue
        dirname=$(basename "$dir")
        dirname_normalized=$(normalize_name "$dirname")
        if [[ "$dirname_normalized" == "$dataset_normalized" ]]; then
            printf '%s' "$dir"
            return 0
        fi
    done
    return 1
}

# 优先级: custom_paths > 模糊匹配 > base_data_path/name
get_dataset_path() {
    local dataset_name="$1"
    local index="$2"
    local custom_path="${custom_paths[$index]:-}"

    if [[ -n "$custom_path" ]]; then
        if [[ -d "$custom_path" ]]; then
            info "数据集 '${dataset_name}' 使用自定义路径: ${custom_path}"
            printf '%s' "$custom_path"
            return 0
        fi
        echo "[ERROR] 自定义路径不存在: ${custom_path}" >&2
        return 1
    fi

    local matched_path
    if matched_path=$(find_dataset_dir "$base_data_path" "$dataset_name"); then
        info "数据集 '${dataset_name}' 模糊匹配成功: ${matched_path}"
        printf '%s' "$matched_path"
        return 0
    fi

    local default_path="${base_data_path}/${dataset_name}"
    warn "数据集 '${dataset_name}' 未找到匹配，使用默认路径: ${default_path}"
    printf '%s' "$default_path"
    return 0
}

merge_generation_config() {
    local base="$1"
    local override="$2"
    local merged
    if ! merged=$(python3 -c '
import json, sys

def deep_merge(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base

base = json.loads(sys.argv[1])
override = json.loads(sys.argv[2])
print(json.dumps(deep_merge(base, override), ensure_ascii=False, separators=(",", ":")))
' "$base" "$override" 2>/dev/null); then
        echo "[ERROR] generation_config 合并失败" >&2
        echo "  base: $base" >&2
        echo "  override: $override" >&2
        return 1
    fi
    printf '%s' "$merged"
}

get_generation_config() {
    local override="${dataset_generation_configs[$1]:-}"
    if [[ -z "$override" ]]; then
        printf '%s' "$generation_config"
        return 0
    fi
    merge_generation_config "$generation_config" "$override"
}

get_dataset_limit() {
    local override="${dataset_limits[$1]:-}"
    if [[ -n "$override" ]]; then
        printf '%s' "$override"
        return 0
    fi
    printf '%s' "${limit:-None}"
}

build_limit_args() {
    local lim="$1"
    limit_args=()
    case "${lim:-}" in
        ''|None|NONE|none) ;;
        *) limit_args=(--limit "$lim") ;;
    esac
}

validate_limit_value() {
    local label="$1"
    local value="$2"
    case "${value:-}" in
        ''|None|NONE|none) ;;
        *)
            [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "${label} 非法 limit '${value}'（仅支持 None/空、整数或小数）"
            ;;
    esac
}

parse_config_to_json() {
    local config_str="$1"
    local json_result="{" first=true
    local pair key value formatted_value

    IFS=',' read -ra config_pairs <<< "$config_str"
    for pair in "${config_pairs[@]}"; do
        [[ -z "$pair" ]] && continue
        key=$(trim_space "${pair%%=*}")
        value=$(trim_space "${pair#*=}")
        [[ -z "$key" ]] && { echo "[ERROR] dataset_configs 存在空 key: $pair" >&2; return 1; }
        [[ "$key" =~ ^[A-Za-z0-9_]+$ ]] || {
            echo "[ERROR] dataset_configs 非法 key '${key}'（仅允许字母/数字/_）" >&2
            return 1
        }

        if [[ "$value" =~ ^(true|false)$ ]]; then
            formatted_value="$value"
        elif [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            formatted_value="$value"
        else
            formatted_value="\"$(json_escape_string "$value")\""
        fi

        if [[ "$first" == true ]]; then
            json_result="${json_result}\"${key}\": ${formatted_value}"
            first=false
        else
            json_result="${json_result}, \"${key}\": ${formatted_value}"
        fi
    done
    printf '%s' "${json_result}}"
}

strip_json_object_braces() {
    local s
    s=$(trim_space "$1")
    if [[ -z "$s" || "${s:0:1}" != "{" ]]; then
        printf '%s' "$s"
        return 0
    fi

    local i c depth=0 in_str=0 escape=0 end=-1
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        if ((escape)); then
            escape=0
            continue
        fi
        if ((in_str)); then
            if [[ "$c" == "\\" ]]; then
                escape=1
            elif [[ "$c" == '"' ]]; then
                in_str=0
            fi
            continue
        fi
        case "$c" in
            '"') in_str=1 ;;
            '{') depth=$((depth + 1)) ;;
            '}')
                depth=$((depth - 1))
                if ((depth == 0)); then
                    end=$i
                    break
                fi
                ;;
        esac
    done

    if ((end < 0)); then
        printf '%s' "$s"
        return 0
    fi
    local trailing
    trailing=$(trim_space "${s:end+1}")
    if [[ -n "$trailing" ]]; then
        printf '%s' "$s"
        return 0
    fi
    trim_space "${s:1:end-1}"
}

compact_json_fragment() {
    local s="$1"
    local result="" i c in_str=0 escape=0
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        if ((escape)); then
            result+="$c"
            escape=0
            continue
        fi
        if ((in_str)); then
            result+="$c"
            if [[ "$c" == "\\" ]]; then
                escape=1
            elif [[ "$c" == '"' ]]; then
                in_str=0
            fi
            continue
        fi
        if [[ "$c" == '"' ]]; then
            in_str=1
            result+="$c"
            continue
        fi
        [[ "$c" =~ [[:space:]] ]] && continue
        result+="$c"
    done
    printf '%s' "$result"
}

merge_json_field_fragments() {
    local merged="" sep="" part
    for part in "$@"; do
        part=$(trim_space "$part")
        [[ -z "$part" ]] && continue
        part=$(compact_json_fragment "$part")
        [[ -z "$part" ]] && continue
        merged+="${sep}${part}"
        sep=","
    done
    printf '%s' "$merged"
}

build_dataset_arg_entry() {
    local dataset="$1"
    local local_path="$2"
    local config="${3:-}"
    local config_json="${4:-}"
    local escaped_path escaped_dataset extras=()

    escaped_path=$(json_escape_string "$local_path")
    escaped_dataset=$(json_escape_string "$dataset")

    if [[ -n "$config" ]]; then
        local inner
        inner=$(strip_json_object_braces "$(parse_config_to_json "$config")")
        [[ -n "$inner" ]] && extras+=("$inner")
    fi
    if [[ -n "$config_json" ]]; then
        local inner_json
        inner_json=$(strip_json_object_braces "$config_json")
        [[ -n "$inner_json" ]] && extras+=("$inner_json")
    fi

    if [[ ${#extras[@]} -gt 0 ]]; then
        printf '"%s": {"dataset_id": "%s",%s}' \
            "$escaped_dataset" "$escaped_path" "$(merge_json_field_fragments "${extras[@]}")"
        return 0
    fi
    printf '"%s": {"dataset_id": "%s"}' "$escaped_dataset" "$escaped_path"
}

parse_datasets_csv() {
    local csv="$1"
    local raw ds
    local -A seen=()
    local -a raw_list=()

    datasets=()
    IFS=',' read -ra raw_list <<< "$csv"
    for raw in "${raw_list[@]}"; do
        ds=$(trim_space "$raw")
        [[ -z "$ds" ]] && continue
        [[ "$ds" =~ ^[A-Za-z0-9._-]+$ ]] || die "非法数据集名 '${ds}'（仅允许字母/数字/._-）"
        [[ -z "${seen[$ds]:-}" ]] || die "数据集重复: ${ds}"
        seen["$ds"]=1
        datasets+=("$ds")
    done
    [[ ${#datasets[@]} -gt 0 ]] || die "datasets 解析结果为空，原始入参: ${csv}"
}

# ==================== 参数解析 ====================

enable_thinking="${default_enable_thinking}"
datasets_csv="${default_datasets_csv}"

if [[ $# -ge 1 ]]; then
    case "$1" in
        '') ;;
        true|TRUE|True|false|FALSE|False)
            enable_thinking=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
            ;;
        *)
            echo "错误: \$1 enable_thinking 只能是 true 或 false，当前值: $1" >&2
            exit 1
            ;;
    esac
fi

[[ $# -ge 2 && -n "${2:-}" ]] && datasets_csv="$2"
[[ $# -ge 3 ]] && warn "\$3 及之后为预留参数，当前版本忽略: ${*:3}"

datasets=()
parse_datasets_csv "$datasets_csv"

# 注入 enable_thinking
generation_config="${generation_config_template//__ENABLE_THINKING__/${enable_thinking}}"

# ==================== 初始化 ====================

model_id="${SERVED_MODEL_NAME:-$model_path}"
[[ -n "${SERVED_MODEL_NAME:-}" || -e "$model_path" ]] || die "模型路径 ${model_path} 不存在"
model="${model_id%/}"
model="${model##*/}"
api_url="${BASE_URL:-http://${ip}:${port}}"
api_url="${api_url%/}"
if [[ "$api_url" != */v1 ]]; then api_url="${api_url}/v1"; fi

bwtype=$(hostname | sed 's/[0-9].*//' | tr -cd 'A-Za-z')
current_time=$(date +"%Y%m%d_%H%M%S")
logpath="${ACC_OUT_DIR:-./${bwtype}_${model}/${current_time}}"
if [[ -n "${ACC_RUN_PROFILE:-}" ]]; then
    logpath="${ACC_OUT_DIR:-./${bwtype}_${model}}/${ACC_RUN_PROFILE}/${RUN_ID:-$current_time}"
fi
mkdir -p "${logpath}"
log_filename="${logpath}/eval_${current_time}_${port}.log"

info "enable_thinking=${enable_thinking}, datasets=${datasets[*]}"
require_json "generation_config" "$generation_config"
validate_limit_value "默认 limit" "${limit:-None}"

local_ds=
for local_ds in "${!dataset_generation_configs[@]}"; do
    require_json "dataset_generation_configs[${local_ds}]" "${dataset_generation_configs[$local_ds]}"
done
for local_ds in "${!dataset_limits[@]}"; do
    validate_limit_value "dataset_limits[${local_ds}]" "${dataset_limits[$local_ds]}"
done
for local_ds in "${!dataset_configs_json[@]}"; do
    require_json "dataset_configs_json[${local_ds}]" "${dataset_configs_json[$local_ds]}"
done
unset local_ds

# ==================== 主逻辑 ====================

declare -A dataset_arg_map
declare -A dataset_gen_map
declare -A dataset_limit_map

for i in "${!datasets[@]}"; do
    dataset="${datasets[$i]}"

    if ! local_path=$(get_dataset_path "$dataset" "$i"); then
        die "数据集 '${dataset}' 路径解析失败"
    fi
    local_path="${local_path%/}"
    [[ -d "$local_path" ]] || die "数据集 '${dataset}' 路径不存在: ${local_path}"

    dataset_arg_map["$dataset"]="$(build_dataset_arg_entry \
        "$dataset" "$local_path" \
        "${dataset_configs[$dataset]:-}" \
        "${dataset_configs_json[$dataset]:-}")"
    dataset_gen_map["$dataset"]="$(get_generation_config "$dataset")"
    dataset_limit_map["$dataset"]="$(get_dataset_limit "$dataset")"
    require_json "数据集 '${dataset}' 合并后的 generation_config" "${dataset_gen_map[$dataset]}"
done

declare -A run_group_to_datasets
for dataset in "${datasets[@]}"; do
    run_group_key="${dataset_gen_map[$dataset]}"$'\037'"${dataset_limit_map[$dataset]}"
    run_group_to_datasets["$run_group_key"]+="${dataset} "
done

default_limit_value="${limit:-None}"
default_run_group_key="${generation_config}"$'\037'"${default_limit_value}"
run_group_keys=()
[[ -n "${run_group_to_datasets[$default_run_group_key]:-}" ]] && run_group_keys+=("$default_run_group_key")
for run_group_key in "${!run_group_to_datasets[@]}"; do
    [[ "$run_group_key" == "$default_run_group_key" ]] && continue
    run_group_keys+=("$run_group_key")
done

if ! command -v evalscope >/dev/null; then
    die "需要在验证镜像预装 evalscope"
fi

echo "运行基准测试，日志保存到: ${log_filename}"
for run_group_key in "${run_group_keys[@]}"; do
    cfg="${run_group_key%%$'\037'*}"
    group_limit="${run_group_key#*$'\037'}"
    build_limit_args "$group_limit"

    read -ra group_datasets <<< "${run_group_to_datasets[$run_group_key]}"
    _gd=()
    for d in "${group_datasets[@]}"; do
        [[ -n "$d" ]] && _gd+=("$d")
    done
    group_datasets=("${_gd[@]}")
    unset _gd
    [[ ${#group_datasets[@]} -gt 0 ]] || die "评测分组数据集为空"

    entries=()
    for d in "${group_datasets[@]}"; do
        [[ -n "${dataset_arg_map[$d]:-}" ]] || die "找不到数据集 '${d}' 的 dataset-args"
        entries+=("${dataset_arg_map[$d]}")
    done
    datasets_args="{$(IFS=,; printf '%s' "${entries[*]}")}"

    info "评测数据集: ${group_datasets[*]}"
    info "limit: ${group_limit}"
    info "generation-config: ${cfg}"
    info "dataset-args: ${datasets_args}"
    require_json "dataset-args" "$datasets_args"

    set +e
    evalscope eval \
        --model "${model_id}" \
        --api-url "${api_url}" \
        --api-key "${RSI_LOCAL_API_KEY:-EMPTY}" \
        --eval-type openai_api \
        --eval-batch-size "$batch" \
        "${limit_args[@]}" \
        --datasets "${group_datasets[@]}" \
        --dataset-args "${datasets_args}" \
        --generation-config "${cfg}" \
        --stream \
        --seed 42 \
        --work-dir "${logpath}" \
        2>&1 | tee -a "${log_filename}"
    _pipe_status=("${PIPESTATUS[@]}")
    set -e

    if [[ "${_pipe_status[0]}" -ne 0 ]]; then
        echo "错误: evalscope 评测失败 (exit=${_pipe_status[0]})，数据集: ${group_datasets[*]}" >&2
        exit "${_pipe_status[0]}"
    fi
    if [[ "${_pipe_status[1]}" -ne 0 ]]; then
        echo "错误: 写日志失败 (tee exit=${_pipe_status[1]})" >&2
        exit "${_pipe_status[1]}"
    fi
done
unset _pipe_status

[[ -f "${log_filename}" ]] || die "日志文件 ${log_filename} 未创建"
echo "基准测试完成"

    