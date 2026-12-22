"""Offline rendering and structure checks; no checkout or Feishu access."""
from pathlib import Path
import re
import yaml

DIR = Path(__file__).with_name('templates')
TYPES = yaml.safe_load((DIR / 'types.yaml').read_text())
BASE = (DIR / 'issue.md').read_text()
HEADINGS = re.findall(r'^## (.+)$', BASE, re.M)
STAGES = TYPES['Performance']['stages']
CATEGORIES = TYPES['Performance']['categories']
TITLE = re.compile(r'^\[([^][\n]+)\]\[([^][\n]+)\](.*)$')
TAG = re.compile(r'^\[([^][\n]+)\](.*)$')


def render(kind=None, *, stage=None, category=None):
    spec = TYPES.get(kind, {})
    prefix = f'[{kind or "<类型>"}][<阶段或模块>]'
    base = BASE
    if kind == 'Performance':
        if stage is not None and stage not in STAGES:
            raise ValueError('推理阶段可选：' + '、'.join(STAGES))
        if category is not None and category not in CATEGORIES:
            raise ValueError('优化大类可选：' + '、'.join(CATEGORIES))
        prefix = f'[Performance][{stage or "<推理阶段>"}][{category or "<优化大类>"}]'
        choices = f'阶段：{"、".join(STAGES)}；大类单选：{"、".join(CATEGORIES)}'
        base = base.replace('\n\n## 1.', f'\n\n<!-- {choices} -->\n\n## 1.')
        # Performance already has dedicated acceptance fields for these two rows.
        base = re.sub(r'^- \[ \] \*\*(性能|正确性与精度)（按需）.*\n', '', base, flags=re.M)
    elif stage or category:
        raise ValueError('只有 Performance 模板支持 --stage 和 --category')
    required = '\n'.join(f'- {key}：<待填写>' for key in spec.get('required', []))
    hint = spec.get('criteria', '按类型补充具体、可验证的验收条件。')
    return (base.replace('{{prefix}}', prefix)
            .replace('{{criteria}}', '<!-- ' + hint + ' -->')
            .replace('{{required}}', required))


def split_title(title):
    """Parse both generations; do not guess a missing category on historical tickets."""
    m = TITLE.fullmatch(title or '')
    if not m:
        return None, None, None, title or ''
    kind, stage, rest = m.groups()
    tag = TAG.fullmatch(rest.strip()) if kind == 'Performance' else None
    return kind, stage, tag[1] if tag else None, (tag[2] if tag else rest).strip()


def identity_title(title):
    """Category is metadata, not a new issue or a new problem key."""
    kind, stage, category, goal = split_title(title)
    return f'[{kind}][{stage}] {goal}' if category in CATEGORIES else title


def validate(text, expected=None, *, legacy=False):
    title, _, body = text.strip().partition('\n')
    title = title.removeprefix('# ').strip()
    kind, stage, category, goal = split_title(title)
    if kind not in TYPES or not stage.strip() or not goal or '<' in title:
        raise ValueError('标题应为 [类型][阶段或模块] 目标，类型见 issue template --list')
    if expected and expected != kind:
        raise ValueError('标题与 --type 不一致')
    if kind == 'Performance':
        if stage not in STAGES:
            raise ValueError('推理阶段可选：' + '、'.join(STAGES))
        if category not in CATEGORIES and not (legacy and category is None):
            raise ValueError('Performance 第三层必须是：' + '、'.join(CATEGORIES))
        if goal.startswith('['):
            raise ValueError('Performance 只允许三层标签，后面直接写目标')
    content = re.sub(r'<!--.*?-->', '', body, flags=re.S)
    parts = re.split(r'^## (.+)$', content, flags=re.M)
    if parts[1::2] != HEADINGS:
        raise ValueError('请保留模板六个二级标题及顺序')
    placeholders = set(re.findall(r'<[^<>\n]+>', BASE)) | {'<待填写>'}
    sections = parts[2::2]
    for heading, section in zip(HEADINGS, sections):
        if not section.strip() or any(p in section for p in placeholders):
            raise ValueError(f'{heading}：请填写内容或删去不适用的占位行')
    acceptance = sections[4]
    if legacy and kind == 'Performance' and not category:
        # Original six-section tickets used a checklist, not individual metric rows.
        checks = set(re.findall(r'^- \[[ xX]\] \*\*([^*]+)\*\*[：:][ \t]*\S', acceptance, re.M))
        if {'主目标', '回归与门控', '性能', '正确性与精度', '交付'} <= checks:
            return {'标题': title, '正文': content.strip()}
    for label in TYPES[kind]['required']:
        match = re.search(rf'^- {re.escape(label)}[：:]([^\n]*)$', acceptance, re.M)
        if not match or not match[1].strip() or match[1].strip() in ('待补', '待评审'):
            raise ValueError('验收标准缺少：' + label)
    return {'标题': title, '正文': content.strip()}
