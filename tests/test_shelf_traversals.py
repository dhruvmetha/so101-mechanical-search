import unittest, random
import numpy as np
from shelf_search.search import tree
from shelf_search.actions import Action
from shelf_search.actions import Edge
from shelf_search.proposals.registry import Config
from types import SimpleNamespace

searches = ["bfs", "dfs", "beam", "uct"]


class Model:
    root = ""
    seed = 2311
    meta = {"slot": 11}

    def __init__(self, arcs):
        self.arcs = arcs
        self.replays = []
        self.events = []
        self.current = None

    def reset(self):
        self.current = self.root

    def restore(self, s):
        self.current = s

    def node(self, s):
        assert self.current == s

        def attempt(a, measure):
            assert self.current == s
            i = sum(1 for k, _ in self.events if k == s)
            self.events.append((s, i))
            dest = self.arcs[s][i]
            self.current = "poison"
            return Edge(
                int(dest != "refuse"),
                dest,
                (s, i),
                None if dest in ("goal", "fail", "refuse") else dest,
                0 if dest != "b" else 0.1,
                dest == "goal",
                dict(steps=int(dest != "refuse"), stroke_complete=False),
            )

        return SimpleNamespace(metrics={}, attempt=attempt, proposals=lambda: s)

    def generate(self, s, cfg, left):
        py = random.Random(cfg.seed)
        npy = np.random.RandomState(cfg.seed)
        for j, k in enumerate(self.arcs.get(s, [])):
            assert self.current == s and left() > 0
            assert random.random() == py.random() and np.random.random() == npy.random()
            self.current = "poison"
            answer = yield s, Action(str(j), (0, 0), (1, 1)), False
            assert answer["target"] == str(j) and answer["stage"] == k
            assert self.current == s

    def replay(self, plan, path):
        assert self.current == self.root
        self.replays.append(plan)
        return dict(ok=False, flags=["test"])


class Tests(unittest.TestCase):
    def run_case(self, a, s, cap=32, h=3, width=3):
        p = Model(a)
        r, plan = tree.solve(
            p,
            Config("beam", 1, budget=cap, depth=h, width=width, traversal=s),
            True,
            p.generate,
        )
        assert r["calls"] == sum(e[2] for e in r["attempts"]) <= cap
        assert len(p.events) == len(r["attempts"])
        return r, plan, p.events

    def test_order_feedback_rng_sibling(self):
        arcs = {
            "": ["a", "b", "refuse", "fail", "fail", "goal"],
            "a": ["c", "fail"],
            "b": ["refuse", "fail"],
            "c": ["fail"],
        }
        for s in searches:
            r, plan, events = self.run_case(arcs, s)
            assert not plan and r["calls"] == 8
            for k, v in arcs.items():
                assert [i for state, i in events if state == k] == list(
                    range(5 if not k else len(v))
                )

    def test_empty_exhaustion_and_cap(self):
        for s in searches:
            for n in [0, 1, 200]:
                r, plan, e = self.run_case({"": ["refuse"] * n}, s)
                assert not plan and len(e) == n and not r["calls"]
            for cap in [1, 2, 4, 8, 16, 32]:
                r, plan, e = self.run_case(
                    {"": ["refuse", "a"], "a": ["fail"] * 40}, s, cap, h=2
                )
                assert len(e) == cap + 1 and r["calls"] == cap and not plan

    def test_depth_and_replay_failure(self):
        arcs = {"": ["a", "goal"], "a": ["b"], "b": ["goal"]}
        for s in searches:
            r, plan, e = self.run_case(arcs, s)
            assert len(plan) == (3 if s == "dfs" else 1)
            assert (
                self.run_case({"": ["a"], "a": ["b"], "b": ["goal"]}, s, h=2)[1] is None
            )

    def test_beam_vs_bfs(self):
        arcs = {"": ["b", "a"], "a": ["goal"], "b": ["fail"]}
        assert self.run_case(arcs, "beam", width=1)[2] == [("", 0), ("", 1), ("a", 0)]
        assert self.run_case(arcs, "bfs")[2][-2:] == [("b", 0), ("a", 0)]

    def test_uct(self):
        arcs = {"": ["b", "a", "refuse", "fail"], "a": ["fail"] * 5, "b": ["fail"] * 5}
        r, _, e = self.run_case(arcs, "uct", cap=7)
        assert [s for s, _ in e[4:]] == ["a", "b", "a", "b"]
        root, b, a = r["nodes"]
        assert (root["visits"], a["visits"], b["visits"]) == (8, 3, 3)
        assert abs(b["value"] - 1 / 12) < 1e-9 and a["value"] == 0.5
        assert len(r["choices"]) == 4
        arcs[""] = ["c", "a"]
        arcs["c"] = ["fail"] * 5
        assert self.run_case(arcs, "uct", cap=3)[2][-1][0] == "c"

    def test_batch(self):
        for name in ("cem_batch", "permuted_batch"):
            for s in searches:
                for h in (1, 2, 3):
                    p = Model(
                        {
                            "": ["a"] + ["refuse"] * 7 + ["fail"] * 56,
                            "a": ["goal", "goal"] + ["fail"] * 6,
                        }
                    )
                    real = p.node

                    def node(state):
                        b = real(state)
                        b.proposals = lambda: SimpleNamespace(
                            floor=(0, 1, 0, 1),
                            metrics=b.metrics,
                            sample=lambda *args: Action("", (0, 0), (1, 1)),
                        )
                        return b

                    p.node = node
                    cfg = Config(name, 1, depth=h, traversal=s)
                    r, plan = tree.solve(p, cfg, True)
                    if h == 1:
                        assert len(p.events) == 32 and r["calls"] == 25 and not plan
                    else:
                        assert (
                            len(p.events) == 16
                            and r["calls"] == 9
                            and plan == (("", 0), ("a", 0))
                        )
                    p.events.clear()
                    p.arcs = {"": ["a"] + ["fail"] * 63, "a": ["fail"] * 64}
                    r, plan = tree.solve(p, cfg, False)
                    assert r["calls"] == 32 and not plan and len(p.events) == 32
                    p.events.clear()
                    p.arcs = {"": ["refuse"] * 64}
                    r, plan = tree.solve(p, cfg, False)
                    assert not r["calls"] and len(p.events) == 64 and not plan
