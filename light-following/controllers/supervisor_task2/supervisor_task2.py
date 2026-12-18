from controller import Supervisor
import sys
import random

class SupervisorLight:
    def __init__(self):
        # Simulation Parameters
        self.time_step = 32  # ms
        self.time_light = 40 # seconds

        # Used to avoid selecting the same corner twice in a row
        self.prev_index = -1

        # Supervisor setup
        self.supervisor = Supervisor()

        # Get robot node
        self.robot_node = self.supervisor.getFromDef("Controller")
        if self.robot_node is None:
            sys.stderr.write("No DEF Controller node found in the world file\n")
            sys.exit(1)

        self.trans_field = self.robot_node.getField("translation")
        self.rot_field   = self.robot_node.getField("rotation")

        # Get spotlight
        self.light_node = self.supervisor.getFromDef("Light")
        if self.light_node is None:
            sys.stderr.write("No DEF Light node found\n")
            sys.exit(1)

        self.location_field  = self.light_node.getField("location")
        self.direction_field = self.light_node.getField("direction")

        # Corner definitions
        self.corners = [
            ([1.2, 1, 0.2],   [-0.7, -0.7, -0.5]),   # Top-Left
            ([-1.2, 1, 0.2],  [0.7, -0.7, -0.5]),    # Top-Right
            ([-1.2, -1, 0.2], [0.7, 0.7, -0.5]),     # Bottom-Right
            ([1.2, -1, 0.2],  [-0.7, 0.7, -0.5])     # Bottom-Left
        ]

    def run_seconds(self, seconds):

        stop = int((seconds * 1000) / self.time_step)
        iterations = 0

        while self.supervisor.step(self.time_step) != -1:

            if iterations == stop:
                iterations = 0

                # ---- RANDOM NEW LIGHT POSITION ----
                valid_choices = [i for i in range(4) if i != self.prev_index]
                new_index = random.choice(valid_choices)

                pos, direction = self.corners[new_index]

                self.location_field.setSFVec3f(pos)
                self.direction_field.setSFVec3f(direction)

                # Save last used corner
                self.prev_index = new_index

            iterations += 1

    def run_demo(self):
        # Set initial light position
        pos, direction = self.corners[0]  # Top-Left
        self.location_field.setSFVec3f(pos)
        self.direction_field.setSFVec3f(direction)

        self.prev_index = 0  # so next random choice excludes this corner

        self.run_seconds(self.time_light)


if __name__ == "__main__":
    model = SupervisorLight()
    model.run_demo()
