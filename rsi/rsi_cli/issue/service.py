"""Business rules. The CLI records decisions; it never runs validations on hardware."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

from . import feishu as db, recall, templates

TRANSITIONS = {
    'Backlog': {'Todo', 'Canceled'},
    'Todo': {'Backlog', 'In Progress', 'Canceled'},
    'In Progress': {'Todo', 'Done', 'Canceled'},
    'Done': {'Todo'}, 'Canceled': {'Todo'},
}


def required(value, hint):
    if not value or not value.strip():
        raise ValueError(hint)
    return value.strip()


def read(path):
    return Path(path).read_text(encoding='utf-8')


def report(path):
    data = json.loads(read(path))
    if not isinstance(data, dict) or data.get('result') not in ('progress','pass','fail','blocked','review'):
        raise ValueError('报告 result: progress/pass/fail/blocked/review')
    keys = ['summary']
    if data['result'] in ('pass', 'fail', 'review'):
        keys.extend(['baseline', 'candidate', 'run_id', 'evidence'])
    for k in keys:
        if not isinstance(data.get(k), str) or not data[k].strip():
            raise ValueError('报告缺少非空文本字段：' + k)
    return data


def normalized(a, title, stage=None):
    kind, title_stage, _, goal = templates.split_title(title)
    terms = a.term or goal.split()
    if not terms or not all(recall.norm(t) for t in terms):
        raise ValueError('请指定非空 --term')
    stage = a.stage or stage
    if kind == 'Performance' and title_stage in ('Prefill', 'Decode'):
        if stage and stage != title_stage.lower():
            raise ValueError('检索阶段与工单标题不一致')
        stage = title_stage.lower()
    if a.repo and not stage:
        raise ValueError('搜索仓库时请明确 --stage prefill 或 decode')
    return SimpleNamespace(stage=stage, term=terms, repo=a.repo or [], title=title,
                           problem_key=a.problem_key or recall.title_key(title), replay=None,
                           public_topic=a.public_topic, parent=getattr(a, 'parent', None))


def locate(rows, ident):
    hits = [r for r in rows if r['工单编号'] == ident]
    if len(hits) != 1:
        raise ValueError('工单编号不存在或不唯一：' + ident)
    return hits[0]


def check_parent(rows, ident, parent):
    seen = {ident}
    while parent:
        if parent in seen:
            raise ValueError('父子关系形成循环')
        seen.add(parent)
        parent = locate(rows, parent)['父工单']


def history(ticket, events):
    linked = [e for e in events if any(link['id'] == ticket['record_id']
                                      for link in e['关联工单'] or [])]
    return sorted(linked, key=lambda e: (e['发生时间'] or '', e['record_id']))


def new_issue(a, rows, rev):
    if not re.fullmatch(r'TRA-[1-9][0-9]*', a.id):
        raise ValueError('请指定 --id TRA-序号')
    fields = templates.validate(read(a.file), a.type)
    key = recall.title_key(fields['标题'])
    if any(r['工单编号'] == a.id or recall.title_key(r['标题']) == key for r in rows):
        raise ValueError('工单编号或标题已存在，请先查看历史工单')
    check_parent(rows, a.id, a.parent)
    if a.parent:
        fields['父工单'] = a.parent
    fields.update(工单编号=a.id, 状态=['Backlog'], 项目=recall.PROJECT.name)
    search = recall.collect(normalized(a, fields['标题']))
    if not search['complete'] or search['revisions'][0] != rev:
        raise ValueError('Recall 不完整或版本已变，请重试')
    hits = [i['id'] for i in search['issues']]
    if hits and not (a.reason or '').strip():
        raise ValueError('请复核并以 --reason 说明增量：' + ', '.join(hits))
    if a.reason and a.reason.strip():
        fields['正文'] += '\n\n历史复用判断：' + a.reason.strip()
    result = db.write(db.ISSUES, fields, [rev, db.digest(search)], a.apply)
    result['recall'] = search
    return result


def append(a, ticket, events, versions):
    kind = a.action
    reply = None
    if kind == 'report':
        data = report(a.file)
        text = db.encode(data)
        summary = data['result'] + ': ' + data['summary']
    elif kind == 'link':
        text = db.encode(dict(relation=a.relation, target=a.target, remove=a.remove))
        summary = text
    else:
        text = summary = required(a.body, '正文不能为空')
    if kind == 'answer':
        questions = [e for e in events if e['record_id'] == a.question and
                     (e['动态摘要'] or '').startswith('[ask] ')]
        if not questions:
            raise ValueError('问题必须属于该工单，使用 history 中的问题 record_id')
        reply = a.question
        if any(e['上级评论 ID'] == reply and (e['动态摘要'] or '').startswith('[answer] ') for e in events):
            raise ValueError('该问题已回答')
    actor = required(a.actor, '请用 --actor 标明实际记录人或 Agent 名称')
    fields = {'工单编号': a.id, '关联工单': [{'id': ticket['record_id']}], '动态类型': ['评论'],
              '动态摘要': f'[{kind}] {summary[:100]}', '正文': text, '记录人': actor}
    if reply:
        fields['上级评论 ID'] = reply
    event_id = 'rsi:' + db.digest([fields, a.request_id])
    if any(e['来源事件 ID'] == event_id for e in events):
        return dict(duplicate=True, event=event_id)
    fields['来源事件 ID'] = event_id
    return db.write(db.EVENTS, fields, versions, a.apply)


def execute(a):
    op = a.action
    if op == 'template':
        if a.list:
            return templates.TYPES
        return templates.render(a.type, stage=a.stage, category=a.category)
    if op == 'validate' and a.file:
        fields = templates.validate(read(a.file), a.type)
        return {'结构校验': '通过', '标题': fields['标题']}
    if op == 'recall':
        response = recall.collect(normalized(a, a.query))
        if not response['complete']:
            raise ValueError('检索未完成：' + str(response['errors']))
        return recall.decide(response)
    if op == 'check':
        for table in db.FIELDS:
            db.schema(table)
        return {'飞书只读连接及字段': '正常', '状态': db.STATES, '模板': list(templates.TYPES)}
    rows, rev = recall.feishu(db.ISSUES, db.FIELDS[db.ISSUES])
    if op == 'list':
        keys = ('工单编号', '标题', '状态', '负责人', '父工单')
        return [{k: r[k] for k in keys} for r in rows
                if (not a.status or a.status in (r['状态'] or []))
                and (not a.owner or r['负责人'] == a.owner)
                and (not a.parent or r['父工单'] == a.parent)
                and (not a.query or a.query.casefold() in (r['标题'] or '').casefold())
                and (a.all or not r['已归档'])]
    if op == 'create':
        return new_issue(a, rows, rev)
    ticket = locate(rows, required(a.id, '请提供工单编号或 --file'))
    if op == 'show':
        return ticket
    if op == 'validate':
        templates.validate(ticket['标题'] + '\n' + (ticket['正文'] or ''), a.type, legacy=True)
        result = {'结构校验': '通过', '工单编号': a.id}
        kind, _, category, _ = templates.split_title(ticket['标题'])
        if kind == 'Performance' and not category:
            result['提示'] = '历史双层标题，未指定优化大类；仅检查结构，不代表验收通过'
        return result
    if op == 'status' and not a.set:
        return ticket['状态']
    if ticket['已归档'] and op != 'history':
        raise ValueError('已归档工单只读')
    fields = {}
    versions = [rev, db.digest(ticket)]
    if op == 'link':
        if a.target == a.id:
            raise ValueError('禁止自关联')
        locate(rows, a.target)
    if op == 'update':
        if a.file:
            fields.update(templates.validate(read(a.file)))
        if a.priority:
            fields['优先级'] = [a.priority]
        if a.artifact:
            fields['代码产物'] = a.artifact
        if not fields:
            raise ValueError('没有指定更新内容')
    elif op == 'status':
        state = (ticket['状态'] or [''])[0]
        if a.set not in TRANSITIONS.get(state, set()):
            raise ValueError(f'不允许从 {state} 转到 {a.set}')
        if a.set == 'Done':
            raise ValueError('V1 不代替独立评审：请评审通过后在飞书关单')
        fields['状态'] = [a.set]
    elif op == 'assign':
        fields['负责人'] = required(a.to, '负责人不能为空')
    elif op == 'link' and a.relation == 'parent':
        if a.remove and ticket['父工单'] != a.target:
            raise ValueError('父工单不匹配')
        if not a.remove:
            check_parent(rows, a.id, a.target)
        fields['父工单'] = None if a.remove else a.target
    else:
        events, evrev = recall.feishu(db.EVENTS, db.FIELDS[db.EVENTS])
        linked = history(ticket, events)
        if op == 'history':
            return linked
        return append(a, ticket, linked, [rev, evrev, db.digest(linked)])
    if all(ticket[k] == v for k, v in fields.items()):
        return {'unchanged': True}
    return db.write(db.ISSUES, fields, versions, a.apply, ticket['record_id'])
