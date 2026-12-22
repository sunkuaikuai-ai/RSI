import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rsi_cli.issue import recall


class RecallTest(unittest.TestCase):
    def setUp(self):
        self.a = SimpleNamespace(
            parent=None,
            replay=None,
            title="TopK 优化",
            term=["indexer", "topk"],
            problem_key="prefill.indexer.wide_topk",
        )
        self.old = {
            "工单编号": "TRA-169",
            "record_id": "r1",
            "标题": "Indexer",
            "状态": ["Done"],
            "正文": "",
            "父工单": None,
        }
        self.current = dict(
            self.old,
            工单编号="TRA-177",
            record_id="r2",
            标题="top-k 优化",
            父工单="TRA-169",
        )
        self.report = dict(
            complete=True,
            replay=None,
            issues=[{"id": "TRA-169"}],
            sources={"lanes": []},
        )

    def test_find_history_from_comment_without_parent(self):
        event = {
            "关联工单": [{"id": "r1"}],
            "动态摘要": "old",
            "正文": "Top-K",
            "发生时间": "2026-12-16",
        }
        found = recall.match_issues(self.a, [self.old, self.current], [event])
        self.assertEqual(
            [(i["id"], i["reasons"]) for i in found],
            [("TRA-177", ["same_title"]), ("TRA-169", ["terms"])],
        )

    def test_parent_replay(self):
        self.a.replay = "TRA-177"
        self.assertEqual(
            [
                x["id"]
                for x in recall.match_issues(self.a, [self.old, self.current], [])
            ],
            ["TRA-169"],
        )
        with self.assertRaises(ValueError):
            recall.match_issues(self.a, [self.current], [])
        self.report["replay"] = "TRA-177"
        self.assertEqual(self.resolve("extend")["action"], "replay_only")

    def test_exact_key(self):
        self.a.term = ["different vocabulary"]
        self.old["正文"] = "problem_key=prefill.indexer.wide_topk"
        self.assertEqual(
            recall.match_issues(self.a, [self.old], [])[0]["reasons"], ["problem_key"]
        )
        self.old["正文"] += "_other"
        self.assertEqual(recall.match_issues(self.a, [self.old], []), [])

    def resolve(self, choice, source="TRA-169"):
        return recall.decide(
            self.report, choice, recall.decide(self.report)["key"], source, "reviewed"
        )

    def test_routes(self):
        self.assertEqual(recall.decide(self.report)["action"], "review_reuse")
        for choice, action in [
            ("duplicate", "link_existing"),
            ("extend", "draft_delta"),
            ("reuse", "draft_verification"),
            ("explore", "draft_exploration"),
        ]:
            self.assertEqual(self.resolve(choice)["action"], action)
        self.assertEqual(self.resolve("duplicate", "TRA-999")["action"], "check_source")
        self.assertEqual(self.resolve("reuse", "unverified")["action"], "check_source")

    def test_stale(self):
        key = recall.decide(self.report)["key"]
        self.report["revisions"] = [77, 33]
        self.assertEqual(
            recall.decide(self.report, "extend", key, "TRA-169", "reviewed")["action"],
            "refresh_decision",
        )

    def test_incomplete_source(self):
        with (
            patch.object(recall, "feishu", side_effect=RuntimeError("offline")),
            patch.object(recall, "lanes", return_value=[]),
        ):
            report = recall.collect(SimpleNamespace(repo=[], public_topic=None))
        self.assertEqual(recall.decide(report, "explore")["action"], "retry_recall")

    def test_no_hits_requires_review(self):
        self.report["issues"] = []
        self.assertEqual(recall.decide(self.report)["action"], "review_gap")
        self.assertEqual(
            recall.decide(self.report, "explore")["action"], "refresh_decision"
        )

    def test_unrelated_public_text_never_forwarded(self):
        with patch.object(
            recall, "run", return_value='{"total_count":0,"items":[]}'
        ) as call:
            recall.public("sgl-project/sglang", "topk")
        self.assertEqual(
            call.call_args.args[-1], "q=repo:sgl-project/sglang in:title topk prefill"
        )
