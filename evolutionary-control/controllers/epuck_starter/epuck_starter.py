from controller import Robot
import numpy as np
import mlp as ntw
from fitness import step_reward

class Controller:
    def __init__(self, robot):
        # Robot Parameters
        # Please, do not change these parameters
        self.robot = robot
        self.time_step = 32 # ms

        self.number_input_layer = 11 #8 proximity + 3 ground sensors
        self.number_hidden_layer = [6, 4]
        self.number_output_layer = 2

        # Create a list with the number of neurons per layer
        self.number_neuros_per_layer = []
        self.number_neuros_per_layer.append(self.number_input_layer)
        self.number_neuros_per_layer.extend(self.number_hidden_layer)
        self.number_neuros_per_layer.append(self.number_output_layer)

        # Initialize the network
        self.network = ntw.MLP(self.number_neuros_per_layer)
        self.inputs = []

        # Calculate the number of weights of your MLP
        self.number_weights = 0
        for n in range(1,len(self.number_neuros_per_layer)):
            if(n == 1):
                # Input + bias
                self.number_weights += (self.number_neuros_per_layer[n-1]+1)*self.number_neuros_per_layer[n]
            else:
                self.number_weights += self.number_neuros_per_layer[n-1]*self.number_neuros_per_layer[n]

        # Enable Motors
        self.left_motor = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
        self.velocity_left = 0
        self.velocity_right = 0

        # Enable Proximity Sensors
        self.proximity_sensors = []
        for i in range(8):
            sensor_name = 'ps' + str(i)
            self.proximity_sensors.append(self.robot.getDevice(sensor_name))
            self.proximity_sensors[i].enable(self.time_step)
        self.is_crashed = False

        # Enable Ground Sensors
        self.left_ir = self.robot.getDevice('gs0')
        self.left_ir.enable(self.time_step)
        self.center_ir = self.robot.getDevice('gs1')
        self.center_ir.enable(self.time_step)
        self.right_ir = self.robot.getDevice('gs2')
        self.right_ir.enable(self.time_step)

        # Enable Emitter and Receiver (to communicate with the Supervisor)
        self.emitter = self.robot.getDevice("emitter")
        self.receiver = self.robot.getDevice("receiver")
        self.receiver.enable(self.time_step)
        self.trial = None
        self.fitness_values = []
        self.fitness = 0.0

    def set_genome(self, weights):
        """Unpack one flat checkpoint, including the bias in the first layer."""
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (self.number_weights,) or not np.isfinite(weights).all():
            raise ValueError(f"Expected {self.number_weights} finite weights")
        start = 0
        for layer in self.network.weights:
            end = start + layer.size
            layer[:] = weights[start:end].reshape(layer.shape)
            start = end
        self.fitness_values = []
        self.fitness = 0.0
        self.is_crashed = False

    def sense_compute_and_actuate(self):
        # MLP Propagation
        output = self.network.propagate_forward(self.inputs)
        self.velocity_left = output[0]
        self.velocity_right = output[1]

        # Set motor velocities
        self.left_motor.setVelocity(self.velocity_left * 3)
        self.right_motor.setVelocity(self.velocity_right * 3)

    def calculate_fitness(self):
        reward, self.is_crashed = step_reward(
            self.inputs, self.velocity_left, self.velocity_right, self.is_crashed
        )
        self.fitness_values.append(reward)
        self.fitness = np.mean(self.fitness_values)

    def handle_emitter(self):
        self.emitter.send(f"weights: {self.number_weights}".encode("utf-8"))
        if self.trial is not None:
            self.emitter.send(f"fitness: {self.trial} {self.fitness}".encode("utf-8"))

    def handle_receiver(self):
        while self.receiver.getQueueLength() > 0:
            packet = self.receiver.getString()
            self.receiver.nextPacket()
            trial, payload = packet.split("|", 1)
            # Elites can have identical weights in consecutive trials.
            if trial != self.trial:
                self.set_genome([float(x) for x in payload.split()])
                self.trial = trial

    def run_robot(self):
        while self.robot.step(self.time_step) != -1:
            self.handle_receiver()
            if self.trial is None:
                self.handle_emitter()
                continue
            # Ground inputs increase on dark surfaces. Proximity rises near obstacles.
            ground = [self.left_ir, self.center_ir, self.right_ir]
            self.inputs = [
                1.0 - (min(1000, max(200, sensor.getValue())) - 200) / 800
                for sensor in ground
            ]
            self.inputs.extend(
                min(2000, max(0, sensor.getValue())) / 2000
                for sensor in self.proximity_sensors
            )
            self.sense_compute_and_actuate()
            self.calculate_fitness()
            self.handle_emitter()


if __name__ == "__main__":
    Controller(Robot()).run_robot()
