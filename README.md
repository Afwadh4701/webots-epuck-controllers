# Teaching an e-puck to steer around obstacles

**[Explore the controller behaviour](https://afwadh4701.github.io/#project/webots)**

**Intelligent Robotics · Heriot-Watt University Dubai · Team project**  
Python · Webots · NumPy · Behaviour-based robotics · Evolutionary robotics

When a box blocks the line, how does the robot find it again? We tested a controller with explicit turn and wall-following rules, a light-seeking controller and a neural controller that learns from sensor readings and a reward.

**My contribution — Afwadh Vezhapilly Basheer.** I worked on the evolutionary controller’s fitness functions and expanded its sensory inputs. Our team collaborated on the code and shared the poster design, video presentation and final documentation. [Team contributions and source notes](docs/notes.md)

## What the robot senses

Three ground sensors track the line. Eight proximity sensors surround the robot. The evolutionary controller maps these **11 inputs** through two hidden layers of 6 and 4 units to separate left and right wheel commands. A genetic algorithm searches over the network’s 104 weights.

The fitness function rewards forward travel on the line and encourages the robot to keep moving alongside an obstacle. To discourage spinning, it scales these rewards by the cube of the remaining straightness. With the same average wheel output, a difference of 0.5 between the two outputs leaves just **12.5%** of the straight-line reward.

![Single-step reward curves for wheel asymmetry and obstacle direction](docs/fitness.png)

The curves use controlled example inputs. The [fitness function](evolutionary-control/controllers/epuck_starter/fitness.py) and [analysis script](analysis/results.py) reproduce them without Webots.

## What happened in simulation

- **Line following.** During one 60-second recording the robot switched from following the wall back to tracking the line twice, at 22.048 s and 48.320 s.
- **Light following.** The robot used light-following mode for 81.32% of samples in the longer recording and 80.44% in the shorter one. Other modes covered avoidance, recovery and cooldown.
- **Evolutionary control.** The team presentation showed a learned preference for turning left. This worked for some obstacle positions but led to a collision at another. A useful follow-up would be to test the same weights on mirrored and rearranged tracks.

![Four controller states over the 60-second line-following recording](docs/line-states.png)

These tasks used different environments. The recordings describe controller behaviour and do not establish a head-to-head success rate. [See the measurements and limitations](docs/notes.md#recordings).

[View all three original experiment plots](docs/original/README.md) for line tracking, light following and wheel control. The captions correct the original time and distance labels.

## Read the log alongside the controller

In [line.csv](data/line.csv), follow the `State_ID` column from 2 to 0. Those transitions mark the two returns from wall following to line tracking. The [recording notes](docs/notes.md#recordings) explain the units and the limits of the proximity readings.

For my work on evolutionary control, start with [step_reward](evolutionary-control/controllers/epuck_starter/fitness.py). The function uses the centre ground reading, nearby obstacles and the difference between the two wheel outputs. It belongs to the evolutionary experiment, separate from the line log.

## Reproduce the figures

Run these commands from the repository root in a Python environment. The offline checks used Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis/results.py
```

The tests use Python stand-ins for Webots devices. The analysis reads the three original CSV files in [data](data) and regenerates both charts under [docs](docs). No Webots installation is needed for this step.

## Open the simulations

Configure Webots to use a Python interpreter with NumPy installed. Keep the three project folders intact so Webots can locate their controllers and textures. Each world uses external Webots PROTO files, which may need to be downloaded on first use.

| Project | World file | What to try |
| --- | --- | --- |
| Line following | [cwtask1.wbt](line-following/worlds/cwtask1.wbt) | Start simulation and watch for the turn, wall-follow and return. The controller writes a CSV after 1,875 steps. |
| Light following | [task2.wbt](light-following/worlds/task2.wbt) | Watch the spotlight move between corners roughly every 40 simulated seconds. The controller logs until stopped. |
| Evolutionary control | [Track.wbt](evolutionary-control/worlds/Track.wbt) | Start simulation, focus the 3D view and press **R** to evaluate the saved weights. Reset the simulation after the score appears. |

**S starts a full evolutionary search.** The configuration requests 100 generations of 30 individuals at 150 simulated seconds each, about 125 hours of simulated time. New logs and checkpoints go to each project’s ignored `runs/` directory. The supplied playback weights stay unchanged.

## What has been tested

All 16 offline tests passed. The recordings and replay weights come from the original team project. The current controllers include [maintenance changes](docs/notes.md#maintenance-changes) that still need an end-to-end Webots run. [Simulation checklist](docs/notes.md#simulator-checks-still-needed)
