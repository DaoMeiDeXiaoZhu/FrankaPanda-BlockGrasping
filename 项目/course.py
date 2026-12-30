"""Reset the Panda scene immediately after mj_resetData, before actuator setup."""

import numpy as np


LOW = np.array([0., -.128136, 0., -2.52663, 0., 2.398494, np.pi / 4])
HIGH = np.array([0., -.7, 0., -2.25, 0., 1.55, .785])
FIRST = np.array([0., .113598, 0., -2.568615, 0., 2.682214, np.pi / 4])

# X/Y min and max, metres. Level 3A adds colours without moving the red target.
CENTRE = np.array([[.355, -.12], [.545, .12]])
TABLE = np.array([[.095, -.463], [.69, .463]])
RED_BOUNDS = {2: CENTRE, 3: CENTRE, 7: TABLE, 8: TABLE, 9: TABLE}
for _level in (4, 5, 6):
    RED_BOUNDS[_level] = CENTRE + ((_level - 3) / 4) * (TABLE - CENTRE)


def _rotation(angle):
    c, t = np.cos(angle), np.sin(angle)
    return np.array([[c, -t], [t, c]])


def _reachable(p):
    return .095 <= p[0] and abs(p[1]) < .464 and .237 < np.linalg.norm(p) < .68


def _arm(e):
    if e.level == 1:
        return FIRST
    if e.level <= 7:
        return LOW
    if e.level == 8:
        f = float(e.height_fraction)
        if not 0 <= f <= 1:
            raise ValueError("height_fraction must be between zero and one")
        return (1 - f) * LOW + f * HIGH
    return HIGH


def _colour_cubes(rng, poses, b, R, avoid_bin):
    pts = [poses[1, :2]]
    for i in (0, 2, 3, 4):
        for _ in range(500):
            p = rng.uniform(*TABLE)
            if not _reachable(p) or any(np.linalg.norm(p - other) < .075 for other in pts):
                continue
            if avoid_bin and max(abs(R.T @ (p - b))) < .138:
                continue
            poses[i, :3] = [*p, .02]
            pts.append(p)
            break
        else:
            raise RuntimeError("No valid distractor pose")


def reset_scene(e):
    """Populate the arm and the five cubes plus bin without stepping physics."""
    level, rng, q = e.level, e.rng, e.d.qpos
    if level not in range(1, 13):
        raise ValueError(f"Unknown curriculum level {level}")
    q[:7] = _arm(e)
    q[7:9] = .04
    e.yaw, e.open, e.lock = 0., 1., 0
    e.both = e.guided = e.cleared = e.hit = False
    e.touched = 0
    e.near = level == 12 and rng.random() < .45
    angles = rng.uniform(-np.pi, np.pi, 6)
    if level == 1:
        angles[1] = 0.
    if level <= 10:
        angles[5] = 0.
    e.angles = angles
    poses = q[9:].reshape(6, 7)
    poses[:, 3] = np.cos(angles / 2)
    poses[:, 4:6] = 0.
    poses[:, 6] = np.sin(angles / 2)

    # Consume the original random draws even for fixed/parked bodies so paired
    # evaluation seeds reproduce the old resets, including red position and yaw.
    R = _rotation(angles[5])
    margin = .10 * np.abs(R[0]).sum() + .012
    close_red = None
    for _ in range(500):
        b = rng.uniform([.10, -.5 + margin], [.9 - margin, .5 - margin])
        if level <= 10:
            b = np.array([.45, .29])
        if not .26 < np.linalg.norm(b) < .67:
            continue
        if e.near:
            side = rng.integers(4)
            tangent = rng.uniform(-.065, .065)
            extent = .02 * np.abs(_rotation(angles[1] - angles[5])[0]).sum()
            normal = .10 + extent + rng.uniform(.003, .022)
            close_red = b + R @ _rotation(side * np.pi / 2) @ np.array([normal, tangent])
            if not _reachable(close_red):
                continue
        break
    else:
        raise RuntimeError("No valid bin pose")
    poses[5, :3] = [*b, .0003]

    # Keep level 2 and 3A paired, but remove the old exclusion zone around the
    # absent bin throughout 3B–3G. For 3E–3G only the arm pose changes.
    avoid_bin = level <= 3 or level >= 10
    for _ in range(500):
        p = close_red if e.near else rng.uniform(*TABLE)
        if level == 1:
            p = np.array([.45, rng.uniform(-.04, .04)])
        elif 2 <= level <= 6:
            p = rng.uniform(*RED_BOUNDS[level])
        if not _reachable(p):
            continue
        if avoid_bin and not e.near and max(abs(R.T @ (p - b))) < .185:
            continue
        poses[1, :3] = [*p, .02]
        break
    else:
        raise RuntimeError("No valid red cube pose")

    _colour_cubes(rng, poses, b, R, avoid_bin)
    if level == 3:
        # An independent stream allows colours anywhere on the table without
        # changing the next red target or yaw relative to a level 2 replay.
        colours = np.random.default_rng(rng.bit_generator.jumped())
        _colour_cubes(colours, poses, b, R, False)

    colour = level >= 3
    e.active = np.array([colour, True, colour, colour, colour, level >= 10])
    for k in np.flatnonzero(~e.active):
        poses[k, :3] = [1.7, .28 * (k - 2), -.739 if k < 5 else -.7598]
