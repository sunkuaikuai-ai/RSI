"""Read-only pre-ticket search for 1202. No model calls, ticket writes or GPU work."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from .templates import identity_title
import re
import subprocess
import sys
import tempfile
import unicodedata

from ..paths import PROJECT, ROOT, stage_repo

OLD = (
    PROJECT
    / "worktrees/feat/decode-issue-rsi-20261204/workspace/issue/development/_lanes"
)
BASE = "OlBtbkQJPabRiMsTaPtcIbHxnTe"
TABLES = {
    "tbl21dCCMxpKOOSh": ["工单编号", "标题", "父工单", "状态", "正文"],
    "tblOxlikoi7bjZLm": ["关联工单", "动态摘要", "正文", "发生时间"],
}
REPOS = [
    "adapter-das",
    "vllm-hcu",
    "rsibox",
    "kernels/lightop",
    "kernels/DeepEP",
    "kernels/deepgemm",
    "kernels/flashmla",
]
# Never forward user text or internal ticket IDs to public search.
TOPICS = {
    "topk": "topk prefill",
    "kv": "KV cache",
    "moe": "moe",
    "scheduler": "scheduler",
    "engram": "engram",
    "quant": "quantization",
    "graph": "graph capture",
}


def run(*args, cwd=None, grep=False):
    p = subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=50
    )
    if p.returncode and not (grep and p.returncode == 1 and not p.stderr):
        raise RuntimeError(f"{args[0]}: exit {p.returncode}")
    return p.stdout


def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s or "").casefold())


def title_key(title):
    return norm(identity_title(title))


def feishu(table, fields=None):
    fields = fields or TABLES[table]
    cli = ["lark-cli", "base"]
    opts = ["--as", "user", "--base-token", BASE, "--table-id", table]
    schema = json.loads(run(*cli, "+field-list", *opts))["data"]["fields"]
    if not set(fields) <= {f["name"] for f in schema}:
        raise ValueError("Feishu schema changed")
    with tempfile.TemporaryDirectory() as tmp:
        flags = [opt for name in fields for opt in ("--field-id", name)]
        meta = json.loads(
            run(
                *cli,
                "+record-list",
                *opts,
                *flags,
                "--format",
                "ndjson",
                "--output",
                "./rows.ndjson",
                cwd=tmp,
            )
        )
        meta = meta.get("data", meta)
        rows = [
            json.loads(line)
            for line in (Path(tmp) / "rows.ndjson").read_text().splitlines()
        ]
        if (
            meta["has_more"]
            or meta["records_count"] != len(rows)
            or meta.get("ignored_fields")
        ):
            raise ValueError("Incomplete Feishu snapshot")
        return rows, meta["rev"]


def match_issues(a, issues, events):
    by_id = {i["工单编号"]: i for i in issues}
    if not issues or len(by_id) != len(issues) or not all(by_id):
        raise ValueError("Missing or ambiguous issue number")
    if a.replay and a.replay not in by_id:
        raise ValueError("Replay ticket missing")
    parents = {a.parent, by_id.get(a.replay, {}).get("父工单")} - {None, ""}
    if not parents <= by_id.keys() or a.replay in parents:
        raise ValueError("Parent missing or self-referencing")
    activity = defaultdict(list)
    record_ids = {i["record_id"] for i in issues}
    for e in events:
        if not e["关联工单"]:
            raise ValueError("Unlinked activity: verify history coverage")
        for link in e["关联工单"]:
            if link["id"] not in record_ids:
                raise ValueError("Missing linked issue: verify history coverage")
            activity[link["id"]].append(e)
    matches = []
    for key, i in by_id.items():
        if key == a.replay:
            continue
        notes = activity[i["record_id"]]
        reasons = []
        if key in parents:
            reasons.append("parent")
        if title_key(i["标题"]) == title_key(a.title):
            reasons.append("same_title")
        if re.search(
            r"(?i)\bproblem_key\s*[:=]\s*" + re.escape(a.problem_key) + r"(?![\w.-])",
            i["正文"] or "",
        ):
            reasons.append("problem_key")
        haystack = norm(
            " ".join(
                [i["标题"] or "", i["正文"] or ""]
                + [(e["动态摘要"] or "") + " " + (e["正文"] or "") for e in notes]
            )
        )
        if all(norm(term) in norm(i["标题"]) for term in a.term):
            reasons.append("title_terms")
        elif all(norm(term) in haystack for term in a.term):
            reasons.append("terms")
        if reasons:
            matches.append(
                dict(
                    id=key,
                    title=i["标题"],
                    status=i["状态"],
                    reasons=reasons,
                    events=len(notes),
                    last=max((e["发生时间"] or "" for e in notes), default=None),
                )
            )
    priority = ["same_title", "parent", "problem_key", "title_terms", "terms"]
    return sorted(
        matches, key=lambda i: (min(map(priority.index, i["reasons"])), i["id"])
    )


def local_repo(a, name):
    path = stage_repo(ROOT, a.stage, name)

    def git(*args, **kwargs):
        return run(
            "git", "--no-optional-locks", "-C", str(path), *args, **kwargs
        ).strip()

    if Path(git("rev-parse", "--show-toplevel")) != path.resolve():
        raise ValueError("Not an independent checkout")
    sha = git("rev-parse", "HEAD")
    patterns = [opt for term in a.term for opt in ("-e", term)]
    files = git(
        "grep",
        "-IlFi",
        *patterns,
        sha,
        "--",
        "*.py",
        "*.cu",
        "*.cuh",
        "*.cpp",
        "*.hip",
        "*.h",
        "*.hpp",
        grep=True,
    )
    files = [p.partition(":")[2] for p in files.splitlines()]
    files.sort(key=lambda p: (-sum(norm(t) in norm(p) for t in a.term), len(p), p))
    logs = git(
        "log",
        sha,
        "-n",
        "5",
        "--format=%h %s",
        "--fixed-strings",
        "-i",
        *["--grep=" + term for term in a.term],
    ).splitlines()
    dirty = bool(git("status", "--porcelain", "-uall"))
    return dict(
        head=sha,
        dirty_excluded=dirty,
        files_count=len(files),
        files=files[:8],
        commits=logs,
    )


def lanes(a):
    hits = []
    for base in [OLD, ROOT / "feat/prefill/lanes", ROOT / "feat/decode/lanes"]:
        if not base.exists() and base == OLD:
            raise ValueError("Legacy archive missing")
        for lane in sorted(base.iterdir()):
            if not lane.is_dir() or lane.is_symlink():
                continue
            paths = [
                lane / n
                for n in (
                    "RESULT.md",
                    "workspace/RESULT.md",
                    "workspace/ISSUE.md",
                    "manifest.json",
                    "ready.sha256",
                )
            ]
            sources = {
                p: p.read_bytes() for p in paths if p.is_file() and not p.is_symlink()
            }
            words = norm(
                lane.name + " " + b" ".join(sources.values()).decode(errors="replace")
            )
            if a.replay and re.match(re.escape(a.replay) + r"($|[-_])", lane.name):
                continue
            hits.append(
                dict(
                    path=str(lane.relative_to(PROJECT)),
                    terms=all(norm(t) in words for t in a.term),
                    refs={
                        str(p.relative_to(lane)): hashlib.sha256(b).hexdigest()
                        for p, b in sources.items()
                    },
                )
            )
    return hits


def public(repo, topic):
    data = json.loads(
        run(
            "gh",
            "api",
            "-X",
            "GET",
            "search/issues",
            "-f",
            "per_page=5",
            "-f",
            f"q=repo:{repo} in:title {TOPICS[topic]}",
        )
    )
    if data.get("incomplete_results"):
        raise ValueError("GitHub incomplete")
    return dict(
        total=data["total_count"],
        examples=[
            {
                "title": x["title"],
                "url": x["html_url"],
                "merged": bool(x.get("pull_request", {}).get("merged_at")),
            }
            for x in data["items"]
        ],
    )


def collect(a):
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {table: pool.submit(feishu, table) for table in TABLES}
        jobs["lanes"] = pool.submit(lanes, a)
        for name in sorted(set(a.repo)):
            jobs[name] = pool.submit(local_repo, a, name)
        if a.public_topic:
            for repo in ["vllm-project/vllm", "sgl-project/sglang"]:
                jobs[repo] = pool.submit(public, repo, a.public_topic)
        data, errors = {}, {}
        for source, job in jobs.items():
            try:
                data[source] = job.result()
            except (
                OSError,
                subprocess.TimeoutExpired,
                ValueError,
                KeyError,
                RuntimeError,
                TypeError,
            ) as e:
                errors[source] = type(e).__name__
        if errors:
            return {"action": "retry_recall", "complete": False, "errors": errors}
    (issues, rev), (events, evrev) = [data.pop(k) for k in TABLES]
    matches = match_issues(a, issues, events)
    ids = {i["id"] for i in matches}

    def relevant(lane):
        name = Path(lane["path"]).name
        return lane["terms"] or any(
            re.match(re.escape(i) + r"($|[-_])", name) for i in ids
        )

    data["lanes"] = [row for row in data["lanes"] if relevant(row)]
    return dict(
        complete=True,
        policy="preflight/1",
        title=a.title,
        problem_key=a.problem_key,
        stage=a.stage,
        terms=a.term,
        replay=a.replay,
        public_topic=a.public_topic,
        counts=[len(issues), len(events)],
        revisions=[rev, evrev],
        issues=matches,
        sources=data,
    )


def decide(report, choice=None, key=None, source=None, reason=None):
    if not report["complete"]:
        return report
    current = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    ids = {i["id"] for i in report["issues"]}
    sources = report["sources"]
    refs = ids | {lane["path"] for lane in sources["lanes"]}
    for name, group in sources.items():
        if name == "lanes":
            continue
        if group.get("files") or group.get("commits"):
            refs.add(name)
        refs.update(x["url"] for x in group.get("examples", []))
    if not choice:
        return dict(
            report, key=current, action="review_reuse" if refs else "review_gap"
        )
    if current != key or not (reason or "").strip():
        return dict(report, key=current, action="refresh_decision")
    if report["replay"]:
        return dict(report, key=current, action="replay_only")
    if (choice == "duplicate" and source not in ids) or (
        choice in ("reuse", "extend") and source not in refs
    ):
        return dict(report, key=current, action="check_source")
    action = {
        "duplicate": "link_existing",
        "reuse": "draft_verification",
        "extend": "draft_delta",
        "explore": "draft_exploration",
    }[choice]
    return dict(
        report,
        key=current,
        action=action,
        decision=choice,
        source=source,
        reason=reason,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--title", required=True)
    p.add_argument("--stage", required=True, choices=["prefill", "decode"])
    p.add_argument("--problem-key", required=True)
    p.add_argument("--term", action="append", required=True)
    p.add_argument("--repo", action="append", choices=REPOS, required=True)
    p.add_argument("--parent")
    p.add_argument(
        "--replay", help="Exclude this ticket and search its parent (audit only)"
    )
    p.add_argument("--public-topic", choices=sorted(TOPICS))
    p.add_argument("--decision", choices=["duplicate", "reuse", "extend", "explore"])
    p.add_argument("--key")
    p.add_argument("--source")
    p.add_argument("--reason")
    a = p.parse_args()
    if not all(norm(x) for x in [a.title, a.problem_key, *a.term]):
        p.error("Empty search key")
    try:
        report = decide(collect(a), a.decision, a.key, a.source, a.reason)
    except (KeyError, ValueError, TypeError) as e:
        report = dict(action="retry_recall", complete=False, error=str(e))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return (
        0
        if report["action"]
        in ("link_existing", "draft_verification", "draft_delta", "draft_exploration")
        else 2
    )


if __name__ == "__main__":
    sys.exit(main())
