# Team, evidence and reproduction notes

## Contributions

The four of us collaborated on implementation. The project poster records these areas of focus.

| Contributor | Main area |
| --- | --- |
| Afwadh Vezhapilly Basheer | Task 3 fitness functions and sensory expansion |
| Fidhin Jisam | Task 1 finite-state controller for line following and obstacle avoidance |
| Shravan Sankaranarayanan | Task 2 subsumption architecture and Braitenberg vehicle behaviour |
| Hugo Tenthorey | Task 3 neuroevolution framework and genetic algorithm |

All four contributed equally to the poster design, video presentation and final documentation. The code includes starter files. The original BSD notice for Nicolas P. Rougier’s multilayer perceptron remains in [mlp.py](../evolutionary-control/controllers/epuck_starter/mlp.py). The team agreed to share this project. The presentation and assessment documents are excluded. Existing third-party notices remain in their respective files.

## Recordings

All three files are byte-for-byte copies. The timestamp unit is seconds. The controller interval is 32 ms. Times in the two light-following logs were rounded to two decimal places at recording time. Percentages use the number of rows in each state divided by the total rows, excluding headers.

| File | Source in the submitted folder | Rows | Last timestamp |
| --- | --- | ---: | ---: |
| [line.csv](../data/line.csv) | `Task1/robot_data.csv` | 1,875 | 60.000 s |
| [light-long.csv](../data/light-long.csv) | `Task2/robot_data.csv` | 61,551 | 1,969.63 s |
| [light-short.csv](../data/light-short.csv) | `Task2/controllers/e-puck_light_task2/robot_data.csv` | 31,502 | 1,008.06 s |

The second copy of the line log was identical. The two light logs begin with the same 1,840 samples and then diverge. Their independence is unknown, so their statistics stay separate.

### Line following

| State ID | Behaviour | Samples | Share |
| ---: | --- | ---: | ---: |
| 0 | Follow line | 1,229 | 65.55% |
| 1 | Turn around obstacle | 60 | 3.20% |
| 2 | Follow wall | 486 | 25.92% |
| 3 | Search for line | 100 | 5.33% |

The first turn started at 12.256 s. Wall following began at 13.216 s, and line following resumed at 22.048 s. The second sequence began at 40.640 s, entered wall following at 41.600 s and returned to line following at 48.320 s. Three short line searches also occurred. The return times indicate controller state changes. Ground truth about collisions would require a separate contact measure.

`Front_Dist` and `Side_Dist` are normalised proximity readings with no distance unit. `GS_Center` is the normalised centre ground reading. `Vel_L` and `Vel_R` are wheel commands in rad/s.

### Light following

| Mode ID | Behaviour | Longer recording | Shorter recording |
| ---: | --- | ---: | ---: |
| 0 | Light following | 50,054 (81.32%) | 25,340 (80.44%) |
| 1 | Avoidance | 3,657 (5.94%) | 1,522 (4.83%) |
| 2 | Recovery | 3,920 (6.37%) | 2,320 (7.36%) |
| 3 | Cooldown | 3,920 (6.37%) | 2,320 (7.36%) |

The chart at 04:48 in the team presentation shows 81.3% cruising, consistent with the longer recording. A mode share measures how often the controller selected a behaviour. It does not measure the percentage of targets reached. The controller decrements counters before assigning the logged mode, so one sample at a transition can be labelled with the next mode. The original labels are preserved.

`Max_Dist_Sensor` is the maximum raw proximity value. `Avg_Light_Sensor` stores one minus the mean normalised light reading. During cooldown the robot drives forward for 40 steps without checking for a new obstacle. This design was used in simulation and would need review before hardware use.

### Evolutionary control

The [robot controller](../evolutionary-control/controllers/epuck_starter/epuck_starter.py) scales ground readings from 200–1,000 and inverts them so a dark line gives a stronger input. It clips and scales all eight proximity readings using 2,000 as the upper bound. The network has a bias on the input layer only. It uses 12 × 6 + 6 × 4 + 4 × 2 = 104 weights, tanh activations and a motor scale of 3 rad/s.

The [reward calculation](../evolutionary-control/controllers/epuck_starter/fitness.py) uses the mean of the two unscaled outputs and a straightness factor of `max(0, 1 - abs(left - right)) ** 3`. The first matching condition applies.

| Condition | Step reward |
| --- | --- |
| Earlier proximity penalty in this trial | 0 |
| Any proximity above 0.55 | −1, then zero for the rest of the trial |
| Any front reading above 0.30 | 0 |
| Centre ground input above 0.10 and all proximity below 0.20 | 3 × mean output × centre input × straightness |
| Any proximity above 0.15 | 2 × mean output × straightness |
| Otherwise | 0 |

The proximity penalty is a proxy for contact. It does not stop the motors. Trial fitness is the running mean of step rewards. The presentation shows the network at 06:00, discusses spinning at 07:12 and describes a left-turn bias and a collision at 09:36. A plausible follow-up experiment would alternate left and right obstacle placements and measure completion and contacts across repeated trials with fixed weights.

The [bundled checkpoint](../evolutionary-control/controllers/supervisorGA_starter/Best.npy) comes from `SpeedWorld/controllers/supervisorGA_starter/Best.npy`, the original replay location. Three other weight files contain different values. The submission contains no score history ranking these four files. The selected checkpoint is the replay default and its generation is unknown.

The supplied logs do not establish five separate collision-free trials or a comparative success percentage. A comparison would need repeated runs on a common course with the same start poses, termination rules and contact measurements.

## Maintenance changes

This package separates the original recordings from subsequent engineering work. The measurements above come from the submitted files. The figures and tests were added after the original experiments.

- Renamed the project folders from `Task1`, `Task2` and `SpeedWorld` while retaining matching world, texture and controller names. Gave the light supervisor a separate DEF name so the e-puck is the sole `Controller` node.
- Kept the behaviour-based steering rules. New recordings use timestamped paths and cannot overwrite the supplied data. The light logger closes on exit. Removed continuous per-step console output from the line controller.
- Extracted the step reward for offline analysis. The old angled-sensor condition was unreachable because those sensors are already in the front group. In a comparison with the original function, all 10,000 seeded random cases and 240 threshold cases matched for reward and penalty state.
- Removed the per-step attempt to save three differently shaped matrices as one NumPy array. It raised a `ValueError` with NumPy 2.3.5. A new search writes a flat checkpoint per generation and a CSV of best and mean fitness in a separate run folder.
- Updated both ends of the evolutionary controller protocol together. A trial identifier resets fitness even when two genomes are identical. The supervisor steps the simulation during startup, checks for missing responses and ignores stale trial scores. Keep this robot controller and supervisor together.
- Corrected the population mean to include the final individual. Tournament selection now samples five candidates across the full population. Per-gene mutation uses 30% probability. These changes affect future searches, so a new search is a separate experiment.
- Removed editor metadata, caches, preview images, the duplicate CSV, unused textures, a sensor dump of unclear origin, alternate weights and superseded plotting utilities from this copy. The original archives retain those files and the full video.

## Simulator checks still needed

All world headers identify Webots R2023b. The line world references R2025a PROTOs. The other two reference R2023b PROTOs. Those links were left as supplied. Local texture paths and controller names were checked offline. Webots itself has not been run on this revision.

1. Open each world in Webots and confirm its external PROTOs, devices and textures load.
2. Check that the line follower outputs 1,875 rows and that the spotlight moves after roughly 40 simulated seconds.
3. In the track world, press **R** and confirm a fitness value appears after roughly 150 simulated seconds. Reset the world before repeating. The robot can keep moving after the score appears.
4. For a training check, use a separate copy with a reduced population, elite count and duration. Confirm trial resets, fitness messages and new output files before any long search.
