# Original Webots figures

These three plots came from our team submission. The captions below explain two labelling issues in the original figures. For the recorded values, see the [line log](../../data/line.csv), the [long light-following log](../../data/light-long.csv) and the [recording notes](../notes.md#recordings).

## Returning to the line

The middle panel shows a **normalised proximity reading**. The metre label and the 0.2 m reference line do not establish a physical wall distance. The top panel shows the transitions from following the line to turning, following the wall and searching for the line.

![Line-following state transitions and two sensor traces during a 60-second run](robot_performance_poster.png)

## Switching between behaviours

The time axis is in **seconds** in both light-following figures. Their original millisecond labels are incorrect. The long recording ends at 1,969.63 seconds.

![Controller switching between light following, avoidance, recovery and cooldown](figure_1_arbitration.png)

## Sensor readings and wheel commands

The first panel shows maximum proximity. The second shows one minus the mean normalised light reading. The last panel shows the wheel commands in radians per second.

![Proximity, transformed light readings and wheel commands during the same long recording](figure_2_sensor_motor.png)

[Back to the controllers](../../README.md)
