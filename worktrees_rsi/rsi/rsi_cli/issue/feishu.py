"""Single-table write plans, always previewed against a read-only snapshot first."""
from datetime import datetime
import hashlib
import json
from zoneinfo import ZoneInfo

from . import recall

ISSUES, EVENTS = recall.TABLES
FIELDS = {
    ISSUES: [*recall.TABLES[ISSUES], '已归档', '负责人', '优先级', '项目', '代码产物'],
    EVENTS: [*recall.TABLES[EVENTS], '来源事件 ID', '动态类型', '上级评论 ID', '记录人', '工单编号'],
}
STATES = ['Backlog', 'Todo', 'In Progress', 'Done', 'Canceled']


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def call(table, cmd, *args):
    raw = recall.run('lark-cli', 'base', cmd, '--as', 'user', '--base-token',
                     recall.BASE, '--table-id', table, *args)
    response = json.loads(raw)
    if response.get('ok') is not True:
        raise ValueError('飞书返回结果异常，请先核实写入状态再重试')
    return response['data']


def schema(table):
    fields = {f['name']: f for f in call(table, '+field-list')['fields']}
    if set(FIELDS[table]) - fields.keys():
        raise ValueError('飞书表结构变化，请核对字段')
    if table == EVENTS and fields['关联工单'].get('link_table') != ISSUES:
        raise ValueError('关联工单指向错误')
    if table == ISSUES and not set(STATES) <= {o['name'] for o in fields['状态']['options']}:
        raise ValueError('工单状态不匹配')
    return fields


def write(table, fields, versions, apply, record_id=None):
    definitions = schema(table)
    for k, v in fields.items():
        f = definitions[k]
        if f['type'] not in ('select', 'text', 'link', 'datetime'):
            raise ValueError('禁止修改该字段：' + k)
        if f['type'] == 'select' and set(v) - {o['name'] for o in f['options']}:
            raise ValueError('无效选项：' + k)
    plan = dict(table=table, record=record_id, fields=fields, versions=versions)
    key = digest(plan)
    if not apply:
        return dict(dry_run=True, plan=plan, preview_key=key)
    if key != apply:
        raise ValueError('预览不匹配或数据已变更，请重新预览')
    args = ['--record-id', record_id] if record_id else []
    payload = dict(fields)
    if table == EVENTS:
        payload['发生时间'] = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    result = call(table, '+record-upsert', *args, '--json', encode(payload))
    return dict(written=True, result=result, issue=fields.get('工单编号'),
                event=fields.get('来源事件 ID'))
