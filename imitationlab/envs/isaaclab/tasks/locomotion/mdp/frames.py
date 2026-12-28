"""Heading alignment and angular errors for tracked bodies."""

import warp as wp


@wp.func
def heading(r: wp.mat33) -> wp.mat33:
    x = r[0, 0]
    y = r[1, 0]
    norm = wp.sqrt(x * x + y * y + 1.0e-9)
    c = x / norm
    s = y / norm
    return wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)


@wp.func
def rotation_error_sq(a: wp.mat33, b: wp.mat33) -> wp.float32:
    cosine = (wp.ddot(a, b) - 1.0) / 2.0
    angle = wp.acos(wp.clamp(cosine, -1.0 + 1.0e-6, 1.0 - 1.0e-6))
    return angle * angle
