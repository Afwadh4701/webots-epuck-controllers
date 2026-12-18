"""Offline tests for controller logic. Webots physics and rendering are outside this suite."""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ER = ROOT / "evolutionary-control/controllers"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, controller=MagicMock()):
        spec.loader.exec_module(module)
    return module


sys.path[:0] = [str(ER / "epuck_starter"), str(ER / "supervisorGA_starter")]
line = load("line", next(ROOT.glob("line-following/controllers/*/*.py")))
light = load("light", next(ROOT.glob("light-following/controllers/e-*/*.py")))
lamp = load("lamp", next(ROOT.glob("light-following/controllers/supervisor*/*.py")))
robot = load("robot", ER / "epuck_starter/epuck_starter.py")
supervisor = load("supervisor", ER / "supervisorGA_starter/supervisorGA_starter.py")
analysis = load("analysis", ROOT / "analysis/results.py")


class Queue:
    def __init__(self):
        self.items = []

    def send(self, payload):
        self.items.append(payload.decode("utf-8"))

    def getString(self):
        return self.items[0]

    def nextPacket(self):
        self.items.pop(0)

    def getQueueLength(self):
        return len(self.items)


class RepoChecks(unittest.TestCase):
    def test_local_world_references(self):
        worlds = list(ROOT.glob("*/worlds/*.wbt"))
        self.assertEqual(len(worlds), 3)
        for world in worlds:
            text = world.read_text()
            names = re.findall(r'controller "([^"]+)"', text)
            self.assertTrue(names)
            for name in names:
                path = world.parents[1] / "controllers" / name / (name + ".py")
                self.assertTrue(path.is_file(), str(path))
            for asset in re.findall(r'"([^"]+\.(?:png|jpg))"', text):
                self.assertTrue((world.parent / asset).is_file(), asset)
            defs = re.findall(r'\bDEF (\w+) ', text)
            self.assertEqual(len(defs), len(set(defs)))

    def test_log_counts(self):
        expected = {"line": [1229, 60, 486, 100], "light-long": [50054, 3657, 3920, 3920],
                    "light-short": [25340, 1522, 2320, 2320]}
        for name, counts in expected.items():
            time, modes = analysis.recording(name)
            self.assertEqual(np.bincount(modes).tolist(), counts)
            self.assertAlmostEqual(time[-1], len(modes) * 0.032, delta=0.0051)

    def test_line_reacquisition(self):
        segments = list(analysis.segments(*analysis.recording("line")))
        returns = [b[0] for a, b in zip(segments, segments[1:]) if a[2] == 2 and b[2] == 0]
        np.testing.assert_allclose(returns, [22.048, 48.320])


class BehaviourTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        self.context.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for module in [line, light]:
            path = Path(self.temp.name) / "controllers/sample/controller.py"
            self.context.enter_context(patch.object(module, "__file__", str(path)))
        self.line = line.Controller(MagicMock())
        self.light = light.Controller(MagicMock())
        self.addCleanup(self.light.log_file.close)
        self.light.ps = [MagicMock() for _ in range(8)]
        for sensor in self.light.ps:
            sensor.getValue.return_value = 0.0

    def test_detour_and_return(self):
        c = self.line
        c.inputs = [.9, .1, .9]
        c.sense_compute_and_actuate([.13] + [0] * 7)
        self.assertEqual(c.state, "OBSTACLE_TURN")
        for _ in range(30):
            c.sense_compute_and_actuate([0] * 8)
        self.assertEqual(c.state, "WALL_FOLLOWING")
        for _ in range(20):
            c.sense_compute_and_actuate([0] * 8)
        self.assertEqual(c.state, "LINE_FOLLOWING")
        self.assertEqual(c.velocity_left, c.velocity_right)

    def test_lost_line(self):
        c = self.line
        c.inputs = [.9] * 3
        for _ in range(11):
            c.sense_compute_and_actuate([0] * 8)
        self.assertEqual(c.state, "SEARCH_LINE")
        c.inputs[1] = .1
        c.sense_compute_and_actuate([0] * 8)
        self.assertEqual(c.state, "LINE_FOLLOWING")

    def test_phototaxis(self):
        self.assertEqual(self.light.compute_light_direction([.4] * 8), 0)
        self.assertEqual(self.light.compute_light_direction([1] * 4 + [0] * 4), -1)
        self.assertEqual(self.light.compute_light_direction([0] * 4 + [1] * 4), 1)
        self.assertIsNone(self.light.obstacle_avoidance())

    def test_blocked_recovery(self):
        c = self.light
        for i in (0, 7):
            c.ps[i].getValue.return_value = 81
        self.assertEqual(c.obstacle_avoidance(), (-3.14, -3.14))
        for i in (0, 7):
            c.ps[i].getValue.return_value = 0
        for _ in range(40):
            speeds = c.obstacle_avoidance()
        self.assertEqual(speeds, (-3.14, 3.14))
        for _ in range(40):
            self.assertEqual(c.obstacle_avoidance(), (.8 * 6.28,) * 2)
        self.assertIsNone(c.obstacle_avoidance())

    def test_lamp_changes_corner(self):
        s = lamp.SupervisorLight()
        s.supervisor.step.side_effect = [0] * 1251 + [-1]
        s.run_demo()
        self.assertIn(s.prev_index, [1, 2, 3])

    def test_new_logs_do_not_overwrite_recordings(self):
        self.line.log_data = [[0] * 7]
        self.line.save_data()
        self.assertEqual(len(list((Path(self.temp.name) / "runs").glob("*.csv"))), 2)


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.c = robot.Controller(MagicMock())
        self.w = np.load(supervisor.DEMO, allow_pickle=False)

    def test_checkpoint_and_forward_pass(self):
        digest = hashlib.sha256(supervisor.DEMO.read_bytes()).hexdigest()
        self.assertEqual(digest, "40a7c9f4f4ab8aeeb68e8882cad969b1eb62fd84212524f9e6c01abef698851a")
        self.c.set_genome(self.w)
        mats = self.c.network.weights
        self.assertEqual([x.shape for x in mats], [(12, 6), (6, 4), (4, 2)])
        np.testing.assert_array_equal(np.concatenate([x.ravel() for x in mats]), self.w)
        inputs = np.linspace(0, 1, 11)
        output = self.c.network.propagate_forward(inputs)
        expected = np.append(inputs, 1)
        for matrix in mats:
            expected = np.tanh(expected @ matrix)
        np.testing.assert_allclose(output, expected)

    def test_malformed_genome(self):
        for bad in [self.w[:-1], np.full(104, np.nan), self.w.reshape(13, 8)]:
            with self.assertRaises(ValueError):
                self.c.set_genome(bad)

    def test_cubic_penalty(self):
        self.assertEqual(analysis.score(), 1.5)
        self.assertEqual(analysis.score(gap=.5), .1875)
        self.assertEqual(analysis.score(gap=1), 0)

    def test_proximity_direction_and_latch(self):
        self.assertEqual(analysis.score(proximity=.3), 1)
        self.assertEqual(analysis.score(proximity=.31), 0)
        self.assertEqual(analysis.score(proximity=.55, sensor=2), 1)
        self.assertEqual(analysis.score(proximity=.551, sensor=2), -1)
        self.assertEqual(robot.step_reward([0, 1] + [0] * 9, .5, .5, True), (0, True))

    def test_mock_replay_and_repeat(self):
        s = supervisor.SupervisorGA()
        c = self.c
        s.emitter = c.receiver = Queue()
        s.receiver = c.emitter = Queue()
        c.inputs = [0, 1] + [0] * 9
        s.time_experiment = .096

        def exchange(_):
            c.handle_receiver()
            if c.trial is not None:
                c.sense_compute_and_actuate()
                c.calculate_fitness()
            c.handle_emitter()
            return 0

        s.supervisor.step.side_effect = exchange
        first = s.run_demo()
        self.assertEqual(len(c.fitness_values), 3)
        s.receiver.send(b"fitness: 1 9999")
        self.assertEqual(s.run_demo(), first)
        self.assertEqual(c.trial, "2")
        self.assertEqual(len(c.fitness_values), 3)
        self.assertEqual(s.num_weights, 104)

    def test_tournament_and_elites(self):
        ga = supervisor.ga
        random.seed(44)
        np.random.seed(44)
        pop = [(np.ones(104) * (i / 30), i) for i in range(30)]
        self.assertEqual(ga.getAverageGenotype(pop), 14.5)
        with patch.object(ga.random, "sample", return_value=pop[5:10]) as sample:
            self.assertEqual(ga.selectParent(pop)[1], 9)
            sample.assert_called_once_with(pop, 5)
        children = np.asarray(ga.population_reproduce(pop, 8))
        self.assertEqual(children.shape, (30, 104))
        self.assertTrue((abs(children) <= 1).all())
        np.testing.assert_array_equal(children[:8], [g[0] for g in pop[::-1][:8]])

    def test_isolated_generation_outputs(self):
        s = supervisor.SupervisorGA()
        s.num_weights = 104
        s.num_generations = 2
        s.num_population = 6
        s.num_elite = 2
        s.evaluate_genotype = lambda genome: float(np.mean(genome))
        with tempfile.TemporaryDirectory() as tmp, patch.object(supervisor, "RUNS", Path(tmp)):
            with contextlib.redirect_stdout(io.StringIO()):
                s.run_optimization()
            files = list(Path(tmp).glob("*/*.npy"))
            self.assertEqual(len(files), 2)
            self.assertEqual(np.load(files[0], allow_pickle=False).shape, (104,))
            self.assertEqual(len(next(Path(tmp).glob("*/fitness.csv")).read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
