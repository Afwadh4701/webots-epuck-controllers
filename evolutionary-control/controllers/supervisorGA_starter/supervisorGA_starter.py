"""Webots supervisor for checkpoint playback and evolutionary search."""
from datetime import datetime, timezone
from pathlib import Path

from controller import Supervisor
import numpy as np

import ga

HERE = Path(__file__).resolve().parent
DEMO = HERE / "Best.npy"
RUNS = HERE.parents[1] / "runs"


class SupervisorGA:
    def __init__(self):
        self.time_step = 32
        self.time_experiment = 150
        self.num_generations = 100
        self.num_population = 30
        self.num_elite = 8

        self.supervisor = Supervisor()
        self.robot_node = self.supervisor.getFromDef("Controller")
        if self.robot_node is None:
            raise RuntimeError("The world needs DEF Controller for the e-puck")
        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")
        self.emitter = self.supervisor.getDevice("emitter")
        self.receiver = self.supervisor.getDevice("receiver")
        self.receiver.enable(self.time_step)
        self.num_weights = 0
        self.trial = 0
        self.received_fitness = None

        self.display = self.supervisor.getDevice("display")
        self.display.setColor(0xFFFFFF)
        self.display.drawText("Fitness (Best - Red)", 0, 0)
        self.display.drawText("Fitness (Average - Green)", 0, 10)

    def handle_receiver(self):
        while self.receiver.getQueueLength() > 0:
            label, payload = self.receiver.getString().split(": ", 1)
            self.receiver.nextPacket()
            if label == "weights":
                self.num_weights = int(payload)
            elif label == "fitness":
                trial, value = payload.split()
                if int(trial) == self.trial:
                    self.received_fitness = float(value)

    def step(self):
        if self.supervisor.step(self.time_step) == -1:
            raise SystemExit(0)
        self.handle_receiver()

    def wait_for_weights(self):
        for _ in range(100):
            if self.num_weights:
                return
            self.step()
        if not self.num_weights:
            raise RuntimeError("No weight count received. Check the robot controller and channels.")

    def evaluate_genotype(self, genotype):
        if genotype.shape != (self.num_weights,) or not np.isfinite(genotype).all():
            raise ValueError(f"Expected a vector of {self.num_weights} finite weights")
        self.trial += 1
        self.received_fitness = None
        self.trans_field.setSFVec3f([0.47, 0.16, 0])
        self.rot_field.setSFRotation([0, 0, 1, 1.57])
        self.robot_node.resetPhysics()
        # A trial ID makes repeated evaluations of the same genome unambiguous.
        weights = " ".join(format(v, ".17g") for v in genotype)
        packet = f"{self.trial}|{weights}".encode("utf-8")
        for _ in range(round(1000 * self.time_experiment / self.time_step)):
            if self.received_fitness is None:
                self.emitter.send(packet)
            self.step()
        if self.received_fitness is None:
            raise RuntimeError(f"No fitness received for trial {self.trial}")
        print(f"Trial {self.trial}   fitness {self.received_fitness:.5f}")
        return self.received_fitness

    def run_demo(self):
        self.wait_for_weights()
        return self.evaluate_genotype(np.load(DEMO, allow_pickle=False))

    def run_optimization(self):
        self.wait_for_weights()
        output = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output.mkdir(parents=True)
        print(f"Saving each generation to {output}")
        population = np.random.uniform(-1, 1, (self.num_population, self.num_weights))
        previous = None
        with (output / "fitness.csv").open("x", encoding="utf-8", buffering=1) as log:
            log.write("generation,best,mean\n")
            for generation in range(self.num_generations):
                scored = [(g, self.evaluate_genotype(g)) for g in population]
                best, score = ga.getBestGenotype(scored)
                mean = ga.getAverageGenotype(scored)
                np.save(output / f"generation-{generation + 1:03d}.npy", best, allow_pickle=False)
                log.write(f"{generation + 1},{score},{mean}\n")
                if previous is not None:
                    self.plot_fitness(generation, previous, (score, mean))
                previous = (score, mean)
                if generation + 1 < self.num_generations:
                    population = ga.population_reproduce(scored, self.num_elite)

    def plot_fitness(self, generation, previous, current):
        step = self.display.getWidth() / self.num_generations
        height = self.display.getHeight()
        for colour, a, b in zip((0xFF0000, 0x00FF00), previous, current):
            self.display.setColor(colour)
            self.display.drawLine(int((generation - 1) * step), height - int(a * 100),
                                  int(generation * step), height - int(b * 100))


if __name__ == "__main__":
    model = SupervisorGA()
    keyboard = model.supervisor.getKeyboard()
    keyboard.enable(50)
    prompt = "R = replay the supplied checkpoint. S = start a full search."
    print(prompt)
    while True:
        model.step()
        key = keyboard.getKey() & 0xFFFF
        if key in (ord("R"), ord("r")):
            model.run_demo()
            print(prompt)
        elif key in (ord("S"), ord("s")):
            model.run_optimization()
            print(prompt)
