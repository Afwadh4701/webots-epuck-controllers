from datetime import datetime, timezone
from pathlib import Path

from controller import Robot

class Controller:
    def __init__(self, robot):
        # --- ROBOT ---
        self.robot = robot
        self.time_step = 32
        self.max_speed = 6.28

        self.left_motor = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        self.light_sensors = []
        self.MAX_LIGHT_VALUE = 4300.0
        for i in range(8):
            sensor_name = f'ls{i}'
            self.light_sensors.append(self.robot.getDevice(sensor_name))
            self.light_sensors[i].enable(self.time_step)

        self.ps = []
        for i in range(8):
            ps_name = f'ps{i}'
            sensor = robot.getDevice(ps_name)
            sensor.enable(self.time_step)
            self.ps.append(sensor)

        self.rotation_threshold = 0.05
        self.OBSTACLE_THRESHOLD = 80

        folder = Path(__file__).resolve().parents[2] / "runs"
        folder.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = folder / f"robot-{stamp}.csv"
        self.log_file = path.open("x", encoding="utf-8", buffering=1)
        print(f"Logging to {path}")
        self.log_file.write("Time,Mode_ID,Max_Dist_Sensor,Avg_Light_Sensor,Left_Vel,Right_Vel\n")

        self.recover_counter = 0
        self.cooldown_counter = 0

    def read_light_sensors(self):
        values = []
        for sensor in self.light_sensors:
            data = sensor.getValue()
            clipped_data = min(max(data, 0), self.MAX_LIGHT_VALUE)
            normalized_data = clipped_data / self.MAX_LIGHT_VALUE
            values.append(normalized_data)
        return values

    def compute_light_direction(self, light_values):
        left_avg = sum(light_values[0:4]) / 4
        right_avg = sum(light_values[4:8]) / 4
        diff = left_avg - right_avg

        if abs(diff) < self.rotation_threshold:
            return 0
        elif diff > 0:
            return -1
        else:
            return 1

    def detect_obstacles(self):
        ps_values = [ps.getValue() for ps in self.ps]

        front_left = ps_values[0] > self.OBSTACLE_THRESHOLD or ps_values[1] > self.OBSTACLE_THRESHOLD
        front_right = ps_values[6] > self.OBSTACLE_THRESHOLD or ps_values[7] > self.OBSTACLE_THRESHOLD
        front_blocked = front_left and front_right

        left_side = ps_values[2] > self.OBSTACLE_THRESHOLD or ps_values[3] > self.OBSTACLE_THRESHOLD
        right_side = ps_values[4] > self.OBSTACLE_THRESHOLD or ps_values[5] > self.OBSTACLE_THRESHOLD

        return front_blocked, front_left, front_right, left_side, right_side

    def obstacle_avoidance(self):
        if self.recover_counter > 0:
            self.recover_counter -= 1

            if self.recover_counter > 25:
                return -0.5 * self.max_speed, -0.5 * self.max_speed

            else:
                return -0.5 * self.max_speed, 0.5 * self.max_speed

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return 0.8 * self.max_speed, 0.8 * self.max_speed

        front_blocked, fl, fr, ls, rs = self.detect_obstacles()

        if front_blocked:
            self.recover_counter = 40  # 1.3 seconds of Back-up + Spin
            self.cooldown_counter = 40 # 1.3 seconds of Blind Driving AFTER recovery
            return -0.5 * self.max_speed, -0.5 * self.max_speed

        # Standard glancing avoidance (turns away from side walls)
        if fl: return 0.5 * self.max_speed, -0.5 * self.max_speed
        if fr: return -0.5 * self.max_speed, 0.5 * self.max_speed
        if ls: return 0.5 * self.max_speed, -0.5 * self.max_speed
        if rs: return -0.5 * self.max_speed, 0.5 * self.max_speed

        return None

    def move_light_following(self, direction):
        if direction == 0:
            left_speed = 0.8 * self.max_speed
            right_speed = 0.8 * self.max_speed
        elif direction == -1:
            left_speed = -0.5 * self.max_speed
            right_speed = 0.5 * self.max_speed
        else:
            left_speed = 0.5 * self.max_speed
            right_speed = -0.5 * self.max_speed
        return left_speed, right_speed

    def run(self):
        start_time = self.robot.getTime()
        while self.robot.step(self.time_step) != -1:
            # Check for obstacles / recovery / cooldown
            avoidance = self.obstacle_avoidance()

            if avoidance is not None:
                left_speed, right_speed = avoidance
            else:
                light_values = self.read_light_sensors()
                direction = self.compute_light_direction(light_values)
                left_speed, right_speed = self.move_light_following(direction)

            current_time = self.robot.getTime() - start_time
            if self.recover_counter > 0:
                mode_id = 2 # Recovering
            elif self.cooldown_counter > 0:
                mode_id = 3 # Cooldown
            elif avoidance is not None:
                mode_id = 1 # Avoiding
            else:
                mode_id = 0 # Following Light

            max_ps = max([s.getValue() for s in self.ps])
            avg_ls = 1.0 - (sum(self.read_light_sensors()) / 8)

            # LOGGING
            self.log_file.write(f"{current_time:.2f},{mode_id},{max_ps:.2f},{avg_ls:.2f},{left_speed:.2f},{right_speed:.2f}\n")

            self.left_motor.setVelocity(left_speed)
            self.right_motor.setVelocity(right_speed)

if __name__ == "__main__":
    robot = Robot()
    controller = Controller(robot)
    try:
        controller.run()
    finally:
        controller.log_file.close()
