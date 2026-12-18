"""Single-step fitness from the team's e-puck experiment, without Webots imports."""


def step_reward(inputs, left, right, crashed=False):
    """Return (reward, latched proximity penalty) for the current control step.

    inputs = [gs0, gs1, gs2, ps0, ..., ps7], all normalised to [0, 1].
    left and right are network outputs before scaling to motor speeds.
    """
    if crashed:
        return 0.0, True

    closest = max(inputs[3:])
    if closest > 0.55:
        return -1.0, True

    front = max(inputs[3], inputs[4], inputs[9], inputs[10])
    centre = inputs[1]
    mean_speed = (left + right) / 2.0
    straightness = max(0.0, 1.0 - abs(left - right)) ** 3

    if front > 0.30:
        reward = 0.0
    elif centre > 0.10 and closest < 0.20:
        reward = mean_speed * centre * straightness * 3.0
    elif closest > 0.15:
        reward = mean_speed * straightness * 2.0
    else:
        reward = 0.0
    return reward, False
