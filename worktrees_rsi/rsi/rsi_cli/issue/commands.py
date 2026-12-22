from contextlib import contextmanager
import fcntl
from pathlib import Path

from . import feishu, recall, service as issue, templates


def search(p):
    p.add_argument('--term', action='append', help='检索关键词，可重复')
    p.add_argument('--problem-key')
    p.add_argument('--stage', choices=['prefill', 'decode'])
    p.add_argument('--repo', action='append', choices=recall.REPOS, help='指定才搜索本地源码')
    p.add_argument('--public-topic', choices=sorted(recall.TOPICS), help='显式查询公共社区')


def register(groups):
    cmds = groups.add_parser('issue', help='工单、检索、内置模板').add_subparsers(dest='action', required=True)
    for scope in (cmds, groups):
        scope.add_parser('check', help='检查飞书连接及表结构').set_defaults(action='check')
        p = scope.add_parser('recall', help='检索工单、历史 Lane、指定仓库及社区')
        p.set_defaults(action='recall')
        p.add_argument('query')
        search(p)

    def command(name, help_text, ident=True, write=False, event=False):
        p = cmds.add_parser(name, help=help_text, description=help_text)
        if ident:
            p.add_argument('id', metavar='TRA-N')
        if write or event:
            opts = p.add_mutually_exclusive_group()
            opts.add_argument('--dry-run', action='store_true', help='仅预览（默认）')
            opts.add_argument('--apply', metavar='PREVIEW_KEY', help='核对预览后提交')
        if event:
            p.add_argument('--actor', required=name != 'link', help='记录人或 Agent')
            p.add_argument('--request-id', help='区分有意重复的同内容事件')
        return p

    p = command('template', '输出内置 Markdown 模板', False)
    p.add_argument('type', nargs='?', choices=templates.TYPES)
    p.add_argument('--list', action='store_true')
    p.add_argument('--stage', choices=templates.STAGES,
                   type=lambda s: next((v for v in templates.STAGES if v.casefold() == s.casefold()), s))
    p.add_argument('--category', choices=templates.CATEGORIES, help='Performance 优化大类（单选）')
    p = command('validate', '只检查六节和类型必填项，不代表验收通过', False)
    p.add_argument('id', nargs='?')
    p.add_argument('--file')
    p.add_argument('--type', choices=templates.TYPES)
    p = command('list', '查询工单，默认隐藏归档', False)
    p.add_argument('--query')
    p.add_argument('--status', choices=feishu.STATES)
    p.add_argument('--owner')
    p.add_argument('--parent')
    p.add_argument('--all', action='store_true')
    command('show', '工单详情')
    command('history', '已关联的工单动态')
    p = command('create', '创建工单；未指定文件则只返回模板', False, True)
    p.add_argument('--id', help='明确指定 TRA-序号，不猜测下一号')
    p.add_argument('--type', choices=templates.TYPES)
    p.add_argument('--file', help='填好的 Markdown 文件')
    p.add_argument('--parent')
    p.add_argument('--reason', help='发现相似工单时说明差异及复用理由')
    search(p)
    p = command('update', '替换完整标题与正文，或修改属性', write=True)
    p.add_argument('--file')
    p.add_argument('--priority')
    p.add_argument('--artifact')
    p = command('status', '查看或流转状态；Done 由人工评审后在飞书设置', write=True)
    p.add_argument('--set', choices=feishu.STATES)
    command('assign', '记录负责人，不启动 Agent', write=True).add_argument('--to', required=True)
    p = command('link', '父子关系写主表，其他关系追加动态', event=True)
    p.add_argument('target')
    p.add_argument('--relation', choices=['parent', 'depends', 'related', 'duplicate'], required=True)
    p.add_argument('--remove', action='store_true')
    for name, label in [('comment','追加评论'), ('ask','记录待决问题'), ('answer','回复已有问题')]:
        p = command(name, label, event=True)
        p.add_argument('--body', required=True)
        if name == 'answer':
            p.add_argument('--question', required=True, help='问题动态的 record_id')
    command('report', '追加 JSON 报告，不代替独立验收', event=True).add_argument('--file', required=True)

@contextmanager
def locked_apply(key):
    if not key:
        yield
        return
    folder = Path.home() / '.cache' / 'rsi-issue'
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (folder / 'write.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def run(a):
    if a.action == 'create' and not a.file:
        if a.apply or a.id:
            raise ValueError('建单请同时提供 --file 和 --id')
        result = templates.render(a.type)
    else:
        if a.action == 'create' and not a.id:
            raise ValueError('请指定 --id TRA-序号')
        if a.action == 'validate' and bool(a.id) == bool(a.file):
            raise ValueError('请指定工单号或 --file，二选一')
        with locked_apply(getattr(a, 'apply', None)):
            result = issue.execute(a)
    return result
