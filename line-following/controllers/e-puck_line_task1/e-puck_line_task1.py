from datetime import datetime, timezone
from pathlib import Path

from controller import Robot
import numpy as np

class Controller:
    def __init__(self, robot):
        # Robot
        self.robot = robot
        self.time_step = 32
        self.max_speed = 6.28

        # Motors
        self.left_motor = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # Proximity sensors (ps0-ps7)
        self.proximity_sensors = []
        for i in range(8):
            name = 'ps' + str(i)
            sensor = self.robot.getDevice(name)
            sensor.enable(self.time_step)
            self.proximity_sensors.append(sensor)

        # Ground sensors (gs0,1,2)
        self.left_ir = self.robot.getDevice('gs0')
        self.center_ir = self.robot.getDevice('gs1')
        self.right_ir = self.robot.getDevice('gs2')
        self.left_ir.enable(self.time_step)
        self.center_ir.enable(self.time_step)
        self.right_ir.enable(self.time_step)

        self.state = "LINE_FOLLOWING"

        # Params
        self.obstacle_threshold = 0.12   # front ps0/ps7 normalized
        self.wall_target = 0.2           # target side proximity
        self.kp_wall = 4.0
        self.wall_speed = 3.0

        # Timers / counters
        self.align_counter = 0           # for OBSTACLE_TURN duration
        self.blind_counter = 0           # ignore line for a short while after an obstacle trigger
        self.lost_line_counter = 0       # how many steps we’ve been off the line

        # Thresholds for line detection
        self.line_dark_th = 0.40         # "dark enough" = line present
        self.line_white_th = 0.65        # "bright enough" = no line

        print("Controller initialised.")

    def clip(self, v):
        return max(min(v, self.max_speed), -self.max_speed)

    def save_data(self):
        header = "Time,GS_Center,Front_Dist,Side_Dist,Vel_L,Vel_R,State_ID"
        folder = Path(__file__).resolve().parents[2] / "runs"
        folder.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = folder / f"robot-{stamp}.csv"
        np.savetxt(path, self.log_data, delimiter=",", header=header, comments='')
        print(f"Recording saved to {path}")


    def sense_compute_and_actuate(self, ps_values):
        # Ground sensors (normalized 0..1)
        gs_left = self.inputs[0]
        gs_center = self.inputs[1]
        gs_right = self.inputs[2]

        # Line presence
        min_gs = min(gs_left, gs_center, gs_right)
        line_present = (min_gs < self.line_dark_th)
        no_line = (min_gs > self.line_white_th)

        # Strong line under center: good lock
        center_strong = (gs_center < self.line_dark_th)

        front_obstacle = (ps_values[0] > self.obstacle_threshold) or (ps_values[7] > self.obstacle_threshold)

        side_dist = max(ps_values[1], ps_values[2])

        # --------- STATE TRANSITIONS ---------

        if self.state == "LINE_FOLLOWING":
            # Hit obstacle → go to obstacle turn
            if front_obstacle:
                self.state = "OBSTACLE_TURN"
                self.align_counter = 30          # how long to turn
                self.blind_counter = 50          # ignore line for a bit
                self.lost_line_counter = 0
                print(">>> LINE_FOLLOWING -> OBSTACLE_TURN")

            # Lost line for several steps → SEARCH_LINE
            elif no_line:
                self.lost_line_counter += 1
                if self.lost_line_counter > 10:   # ~10 * 32ms ≈ 0.32s
                    self.state = "SEARCH_LINE"
                    print(">>> LINE LOST -> SEARCH_LINE")
            else:
                # still on/near line, reset lost counter
                self.lost_line_counter = 0

        elif self.state == "OBSTACLE_TURN":
            # After some turning steps, go to wall follow
            if self.align_counter <= 0:
                self.state = "WALL_FOLLOWING"
                print(">>> OBSTACLE_TURN -> WALL_FOLLOWING")

        elif self.state == "WALL_FOLLOWING":
            # After blind period, if we see line again → try line following
            if self.blind_counter <= 0 and line_present:
                self.state = "LINE_FOLLOWING"
                self.lost_line_counter = 0
                print(">>> WALL_FOLLOWING -> LINE_FOLLOWING (line seen again)")

        elif self.state == "SEARCH_LINE":
            # While rotating, if a strong line appears under center → lock onto line
            if center_strong:
                self.state = "LINE_FOLLOWING"
                self.lost_line_counter = 0
                print(">>> SEARCH_LINE -> LINE_FOLLOWING (center sees line)")

        # Decrement timers
        if self.align_counter > 0:
            self.align_counter -= 1
        if self.blind_counter > 0:
            self.blind_counter -= 1

        if self.state == "OBSTACLE_TURN":
            # Turn on the spot (left turn)
            self.velocity_left = -2.0
            self.velocity_right = 2.0

        elif self.state == "WALL_FOLLOWING":
            # Simple wall-follow: keep obstacle on right side
            if side_dist < 0.05:
                # tight corner → pivot
                self.velocity_left = 2.5
                self.velocity_right = 0.5
            else:
                error = self.wall_target - side_dist
                steer = self.kp_wall * error
                steer = np.clip(steer, -2.5, 2.5)
                self.velocity_left = self.wall_speed + steer
                self.velocity_right = self.wall_speed - steer

        elif self.state == "SEARCH_LINE":
            # Rotate in place (constant direction) until line is seen again
            self.velocity_left = -3.0
            self.velocity_right = 3.0

        elif self.state == "LINE_FOLLOWING":
            # Standard 3-IR line following:
            # smallest (darkest) value tells where the line is.
            if gs_left < gs_center and gs_left < gs_right:
                # line more on left → veer left
                self.velocity_left = self.max_speed * 0.6
                self.velocity_right = self.max_speed * 1.0
            elif gs_center < gs_left and gs_center < gs_right:
                # line under center → go straight
                self.velocity_left = self.max_speed * 1.0
                self.velocity_right = self.max_speed * 1.0
            elif gs_right < gs_left and gs_right < gs_center:
                # line more on right → veer right
                self.velocity_left = self.max_speed * 1.0
                self.velocity_right = self.max_speed * 0.6
            else:
                # no clear winner → slow straight
                self.velocity_left = self.max_speed * 0.8
                self.velocity_right = self.max_speed * 0.8

        else:
            # Fallback (shouldn't happen)
            self.velocity_left = 0.0
            self.velocity_right = 0.0

        # Clip & send velocities
        self.velocity_left = self.clip(self.velocity_left)
        self.velocity_right = self.clip(self.velocity_right)
        self.left_motor.setVelocity(self.velocity_left)
        self.right_motor.setVelocity(self.velocity_right)

    # ---------------- Main loop ----------------
    def run_robot(self):
        # Data Logging Setup
        self.log_data = []
        step_counter = 0

        while self.robot.step(self.time_step) != -1:
            self.inputs = []

            # Ground sensors normalised [0,1]
            left = self.left_ir.getValue()
            center = self.center_ir.getValue()
            right = self.right_ir.getValue()
            self.inputs.append(np.clip(left / 1000.0, 0.0, 1.0))
            self.inputs.append(np.clip(center / 1000.0, 0.0, 1.0))
            self.inputs.append(np.clip(right / 1000.0, 0.0, 1.0))

            # Proximity sensors normalised [0,1]
            ps_values = []
            for i in range(8):
                val = self.proximity_sensors[i].getValue()
                norm = np.clip(val / 1000.0, 0.0, 1.0)
                ps_values.append(norm)


            # --- RUN CONTROLLER LOGIC ---
            self.sense_compute_and_actuate(ps_values)

            # --- DATA LOGGING ---

            # 1. Define side_dist HERE so the logger can see it
            side_dist = max(ps_values[1], ps_values[2])

            # 2. Map state to integer for plotting
            state_map = {"LINE_FOLLOWING": 0, "OBSTACLE_TURN": 1, "WALL_FOLLOWING": 2, "SEARCH_LINE": 3}
            state_val = state_map.get(self.state, 0)

            # 3. Create the row
            row = [
                self.robot.getTime(),            # Time
                self.inputs[1],                  # Center Ground Sensor
                max(ps_values[0], ps_values[7]), # Front proximity
                side_dist,                       # Side proximity
                self.velocity_left,              # Left Motor
                self.velocity_right,             # Right Motor
                state_val                        # State ID
            ]
            self.log_data.append(row)

            # --- SAVE SIMULATION ---
            step_counter += 1
            if step_counter >= 1875: # Approx 60 seconds (60 / 0.032)
                print("Stopping simulation and saving data...")
                self.save_data()
                break # Exit the loop safely


if __name__ == "__main__":
    my_robot = Robot()
    controller = Controller(my_robot)
    controller.run_robot()
