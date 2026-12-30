"""Check native planners against the shared shelf transition contract."""

import math
import random
import unittest
from unittest.mock import patch
import shelf_search as envs
from shelf_search.planners import im4m
from shelf_search.planners import phim
from shelf_search.planners import native
from shelf_search.envs import transitions
from shelf_search.planners.phim import Node, Push, reward
from shelf_search.actions import Edge


class Toy:
    root = ""
    seed = 2311

    def __init__(self, arcs, depth=3, budget=32):
        self.arcs, self.depth, self.left = arcs, depth, budget
        self.report = {"proposal_s": 0}
        self.events = []
        self.rounds = []

    def remaining(self):
        return self.left

    def proposals(self, state):
        return [Push(k, 1, k) for k in self.arcs.get(state, [])]

    def branch(self, state):
        return state

    def counts(self, state, r, edge=None):
        return (0, 0) if edge and edge.goal else (4 - len(state), 1)

    def evaluate(self, jobs):
        edges = []
        self.rounds.append(len(jobs))
        for s, a, d, n in jobs:
            self.events.append((s, a.step))
            nxt = self.arcs[s][a.step]
            cost = int(nxt != "entry")
            self.left -= cost
            assert self.left >= 0
            edges.append(
                Edge(
                    cost,
                    "attempt",
                    a.step,
                    None if nxt in ("entry", "win", "red") else nxt,
                    goal=nxt == "win",
                    info={},
                )
            )
        return edges


def reference(game):
    """Small serial implementation with explicit paths and exhausted subtrees."""
    rng = random.Random(game.seed)
    todo = {s: list(choices) for s, choices in game.arcs.items()}
    total, visits = {}, {}

    def available(s):
        return s in todo and (
            todo[s] or any(available(t) for t in game.arcs[s].values())
        )

    while game.left and available(""):
        s = ""
        path = [s]
        while not todo[s]:
            choices = [t for t in visits if t in game.arcs[s].values() and available(t)]
            scores = [
                total[t] / visits[t] + 2 * math.sqrt(math.log(visits[s]) / visits[t])
                for t in choices
            ]
            best = [t for t, b in zip(choices, scores) if b == max(scores)]
            s = best[0] if len(best) == 1 else rng.choice(best)
            path.append(s)
        k = rng.choice(todo[s])
        todo[s].remove(k)
        (e,) = game.evaluate([(s, Push(k, 1, k), 0, 0)])
        value = 0 if e.successor is None else len(e.successor) - len(s)
        for t in path + [e.successor]:
            visits[t] = visits.get(t, 0) + 1
            total[t] = total.get(t, 0) + value
    return game.events


class Trees(unittest.TestCase):
    def test_reward(self):
        self.assertEqual(reward((4, 1), (3, 3)), 3)
        self.assertEqual(reward((4, 1), (3, 3), literal=True), -1)
        self.assertEqual(reward((2, 1), (2, 2)), 0)
        self.assertEqual(reward((1, 1), (2, 2)), -1)

    def test_width_one_reference(self):
        arcs = {
            "": {"a": "a", "b": "bb", "c": "c"},
            "a": {"d": "add", "e": "entry"},
            "bb": {"f": "bbf", "g": "red"},
            "c": {"h": "ch", "i": "ci"},
            "bbf": {"j": "red"},
        }
        for seed in range(30):
            g, h = Toy(arcs), Toy(arcs)
            g.seed = h.seed = seed
            phim.search(g, 1)
            self.assertEqual(g.events, reference(h))
            self.assertEqual(g.report["tree"][0], (10, 9))

    def test_immediate_backup(self):
        g = Toy({"": {"a": "a"}, "a": {"b": "abc"}, "abc": {"c": "win"}})
        self.assertEqual(phim.search(g), ("a", "b", "c"))
        self.assertEqual(g.report["tree"], [(3, 4), (3, 4), (2, 3), (1, 1)])

    def test_reserve(self):
        n = Node("r", actions=[1, 1])
        rng = random.Random(0)
        pairs = [n.reserve(None, rng) for _ in range(2)]
        self.assertEqual(n.pending, 2)
        self.assertNotEqual(*pairs)
        self.assertIsNone(n.reserve(None, rng))
        self.assertFalse(n.dead)
        for v, i in pairs:
            v.release(i)
        self.assertFalse(n.pending)
        child = Node("s", parent=n, visits=2, total=5, pending=1)
        n.visits = 5
        n.pending = 1
        self.assertAlmostEqual(n.score(child), 2.5 + 2 * math.sqrt(math.log(6) / 3))

    def test_exception_rolls_back(self):
        root = Node("")
        g = Toy({"": {"x": "x", "y": "y"}})
        with (
            patch.object(phim, "Node", return_value=root),
            patch.object(g, "evaluate", side_effect=RuntimeError),
        ):
            with self.assertRaises(RuntimeError):
                phim.search(g, 4)
        self.assertFalse(root.pending or root.reserved or root.children)

    def test_terminal_wave(self):
        g = Toy({"": {"x": "win", "y": "win", "z": "red"}}, budget=2)
        plan = phim.search(g, 4)
        self.assertEqual(plan, (g.events[0][1],))
        self.assertEqual(g.rounds, [2])
        self.assertEqual(g.left, 0)

    def test_no_fabricated_edges(self):
        for d in (1, 2, 3):
            g = Toy({"": {"a": "a"}, "a": {"b": "ab"}, "ab": {"c": "win"}}, depth=d)
            plan = phim.search(g, 4)
            self.assertEqual(bool(plan), d == 3)
            self.assertEqual(g.rounds, [1] * d)
        g = Toy({"": {"x": "entry", "y": "entry"}})
        self.assertIsNone(phim.search(g))
        self.assertEqual((g.left, len(g.events)), (32, 2))

    def test_interleaved(self):
        g = Toy(
            {
                "": {"a": "a", "b": "b", "wrong": "red", "retry": "win"},
                "a": {"x": "red"},
                "b": {"y": "red"},
            }
        )

        def gen(s, v, r):
            names = (
                (["retry"] if v.invalid else ["a", "b", "wrong"])
                if not s
                else list(g.arcs[s])
                if not v.invalid
                else []
            )
            return [((k, (0, 0)), Push(k, None, k)) for k in names]

        self.assertEqual(im4m.search(g, gen), ("retry",))
        self.assertEqual(
            g.events,
            [
                ("", "a"),
                ("", "b"),
                ("", "wrong"),
                ("a", "x"),
                ("b", "y"),
                ("", "retry"),
            ],
        )
        self.assertEqual(g.report["expansions"][-1]["invalid"], [("wrong", (0, 0))])

    def test_setup_and_repeat(self):
        def gen(s, v, r):
            return [
                ((k, (0, 0)), Push(k, None, k))
                for k in g.arcs[s]
                if (k, (0, 0)) not in v.invalid
            ]

        for depth in (1, 2, 3):
            g = Toy({"": {"a": "a"}, "a": {"x": "ax"}, "ax": {"b": "win"}}, depth=depth)
            self.assertEqual(bool(im4m.search(g, gen)), depth == 3)
        g = Toy({"": {"a": "a"}, "a": {"x": "entry"}})
        self.assertIsNone(im4m.search(g, gen))
        self.assertEqual(g.left, 31)
        self.assertEqual(g.report["expansions"][-1]["invalid"], [("a", (0, 0))])

    def test_late_goal_still_charged(self):
        from types import SimpleNamespace
        from shelf_search.actions import Action

        now = [0.0]
        p = envs.Shelf(
            SimpleNamespace(
                meta={"robot": "test"},
                root=0,
                restore=lambda state: None,
                node=lambda _: SimpleNamespace(metrics={}),
            ),
            "fixture",
            2311,
        )
        a = Push(Action("a", (0.0, 0.0), (0.0, 1.0)), 1, "left")

        def late(*args):
            now[0] += 2
            return Edge(
                1,
                "goal",
                command="late",
                goal=True,
                info=dict(steps=100, terminal_counts=(0, 0)),
            )

        with (
            patch.object(native, "clock", lambda: now[0]),
            patch.object(transitions, "attempt", late),
            patch.object(transitions, "proposals", return_value=[a]),
            patch.object(transitions, "counts", return_value=(1, 1)),
            patch.object(
                p, "replay", side_effect=AssertionError("late success replayed")
            ),
        ):
            result = envs.run(p, "phim", timeout=1)
        self.assertTrue(result["timeout"])
        self.assertEqual(
            (result["depth"], result["calls"], result["replays"]), (0, 1, 0)
        )

    def test_refusal_memo_and_charged_repeats(self):
        from types import SimpleNamespace
        from shelf_search.actions import Action
        from unittest.mock import Mock

        s = object()
        problem = SimpleNamespace(root=s, seed=2311)
        ex = Mock()
        game = native.Game(problem, ex, 5, 3, None)

        def fake(pairs):
            return [
                Edge(
                    int(pairs[0][0] != s),
                    "miss",
                    info=dict(steps=10 if pairs[0][0] != s else 0),
                )
            ], {}

        ex.run.side_effect = fake
        action = Push(Action("a", (0.0, 0.0), (0.0, 1.0)), None, "a")
        first = game.evaluate([(s, action, 1, 0)])[0]
        first.info["wrong"] = 1
        repeat = game.evaluate([(s, action, 1, 0)])[0]
        self.assertNotIn("wrong", repeat.info)
        child = object()
        for _ in range(2):
            game.evaluate([(child, action, 2, 1)])
        self.assertEqual(ex.run.call_count, 3)
        self.assertEqual(
            (game.report["cache_hits"], game.report["calls"], game.report["physical"]),
            (1, 2, 2),
        )

    def test_different_parent_wave_and_tie(self):
        arcs = {
            "": {"a": "a", "b": "b"},
            "a": {"x": "red", "y": "red"},
            "b": {"x": "red", "y": "red"},
        }
        g = Toy(arcs)
        phim.search(g, 2)
        self.assertEqual(g.rounds, [2, 2, 2])
        self.assertEqual({s for s, k in g.events[2:4]}, {"a", "b"})
        g2 = Toy(arcs)
        phim.search(g2, 2)
        self.assertEqual(g.events, g2.events)
        self.assertEqual(g.report, g2.report)

    def test_no_progress_invalid_goals(self):
        g = Toy({"": {"one": "entry"}})
        same = lambda s, v, r: [(("obj", (0, 0)), Push("one", None, "obj"))]
        self.assertIsNone(im4m.search(g, same))
        self.assertEqual((len(g.events), g.left), (2, 32))

    def test_fork_after_cuda(self):
        import sys

        with patch.dict(sys.modules, {"warp42.device": object()}):
            with self.assertRaisesRegex(RuntimeError, "fresh CPU"):
                transitions.Executor(object(), "parallel", 2)

    def test_deadline_during_proposals(self):
        g = Toy({"": {"a": "win", "b": "win"}})

        def late(s):
            g.left = 0
            return [Push(k, 1, k) for k in g.arcs[s]]

        g.proposals = late
        self.assertIsNone(phim.search(g, 2))
        self.assertFalse(g.events)

    def test_empty_after_reservation(self):
        # A temporarily unavailable promising child cannot hide a live sibling.
        root = Node("r", visits=5, actions=["a", "b"])
        a = Node("a", parent=root, visits=2, total=200, actions=[1])
        b = Node("b", parent=root, visits=2, total=0, actions=[2])
        root.children = {0: a, 1: b}
        rng = random.Random(1)
        self.assertEqual(root.reserve(None, rng), (a, 0))
        self.assertEqual(root.reserve(None, rng), (b, 0))
        self.assertIsNone(root.reserve(None, rng))
        a.release(0)
        b.release(0)
        self.assertFalse(root.pending or root.dead or a.dead or b.dead)

    def test_rollback_when_proposal_raises(self):
        root = Node("r", visits=5, actions=["a", "b"])
        a = Node("a", parent=root, visits=2, total=200, actions=[1])
        b = Node("b", parent=root, visits=2, total=0)
        root.children = {0: a, 1: b}
        g = Toy({})
        with (
            patch.object(phim, "Node", return_value=root),
            patch.object(g, "proposals", side_effect=LookupError("unavailable")),
        ):
            with self.assertRaises(LookupError):
                phim.search(g, 2)
        self.assertFalse(a.pending or root.pending or a.reserved)
