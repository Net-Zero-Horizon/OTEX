# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""
Counter-flow heat exchangers with a working fluid that changes temperature.

A pure fluid boils and condenses at one temperature. An ammonia-water
mixture boils over a temperature range (its glide) and condenses over
another; in a counter-flow exchanger that range can follow the seawater,
which is the point of using a mixture.

The working fluid is described by its temperature ``T_wf`` at the points
``q``, fractions of the duty from the working fluid's cold end (``q = 0``)
to its hot end (``q = 1``); between points its temperature is linear in
the duty. The seawater temperature is linear in the duty everywhere:

* evaporator: the warm seawater enters at the hot end,
  ``T_sw(q) = T_in - dT (1 - q)``;
* condenser: the cold seawater enters at the cold end,
  ``T_sw(q) = T_in + dT q``.

The area is the sum over the segments between the points of
``dQ / (U LMTD)``, exact for these straight segments. An isothermal working
fluid is the two-point profile ``q = (0, 1)`` at one temperature, for which
this is the usual log-mean temperature difference.

The off-design solvers keep the profile and the area and find the duty
(:func:`duty_for_area`) or the seawater flow (:func:`flow_for_area`) that
fit, with the heat-transfer coefficient following the seawater flow as
``U = U_nom (m / m_nom) ** 0.65``.
"""

import numpy as np

# Exponent of the seawater flow in the heat-transfer coefficient off-design.
U_FLOW_EXPONENT = 0.65
# Largest seawater flow the flow solver considers, relative to the design flow.
_MAX_FLOW_RATIO = 50.0
# Elements solved at once, to bound the memory of (elements x points) arrays.
_CHUNK = 20000


class Profile:
    """Working-fluid temperature profiles for every element of an array.

    ``q`` and ``T`` hold the fractions of the duty and the temperatures,
    with the points along the last axis. Either one profile per element
    (``q.shape[:-1]`` is the shape of the elements), or a table of profiles
    and ``rows``, the row of the table of each element (-1: no profile).
    """

    def __init__(self, q, T, rows=None):
        self.q = np.asarray(q, dtype=float)
        self.T = np.asarray(T, dtype=float)
        self.rows = None if rows is None else np.asarray(rows)
        self.shape = self.T.shape[:-1] if rows is None else self.rows.shape
        # Temperature of every element when the fluid is isothermal (pure
        # fluids): the solvers then use the closed epsilon-NTU forms.
        self.uniform_T = None

    @classmethod
    def isothermal(cls, T):
        """A working fluid at one temperature ``T`` (array of the elements)."""
        T = np.asarray(T, dtype=float)
        profile = cls(np.broadcast_to(np.array([0.0, 1.0]), T.shape + (2,)),
                      np.stack([T, T], axis=-1))
        profile.uniform_T = T
        return profile

    def subset(self, flat):
        """The profiles of the elements ``flat`` (indices of the flattened array), as a 1-D set."""
        if self.rows is None:
            q, T = self.take(flat)
            subset = Profile(q, T)
            if self.uniform_T is not None:
                subset.uniform_T = self.uniform_T.ravel()[flat]
            return subset
        return Profile(self.q, self.T, self.rows.ravel()[flat])

    def take(self, flat):
        """Fractions and temperatures of the elements ``flat`` (indices of the flattened array)."""
        if self.rows is None:
            n_points = self.T.shape[-1]
            q = np.broadcast_to(self.q, self.T.shape).reshape(-1, n_points)
            return q[flat], self.T.reshape(-1, n_points)[flat]
        rows = self.rows.ravel()[flat]
        valid = (rows >= 0)[:, None]
        safe = np.where(rows >= 0, rows, 0)
        return (np.where(valid, self.q[safe], np.nan),
                np.where(valid, self.T[safe], np.nan))


def _approaches(q, T_wf, T_sw_in, dT_sw, side):
    """Seawater-to-working-fluid temperature difference at every point."""
    T_sw_in = np.asarray(T_sw_in, dtype=float)[..., None]
    dT_sw = np.asarray(dT_sw, dtype=float)[..., None]
    if side == 'evap':
        return T_sw_in - dT_sw * (1.0 - q) - T_wf
    if side == 'cond':
        return T_wf - (T_sw_in + dT_sw * q)
    raise ValueError("side must be 'evap' or 'cond'")


def minimum_approach(q, T_wf, T_sw_in, dT_sw, side):
    """Smallest temperature difference between seawater and working fluid (the pinch)."""
    return np.min(_approaches(q, T_wf, T_sw_in, dT_sw, side), axis=-1)


def _area_per_duty(span, room, dq, dT_sw):
    """Sum over the segments of dq / LMTD [1/K]; infinite where the streams touch or cross.

    The temperature difference at each point is ``room - dT_sw * span``
    (see :func:`_seawater_room`); ``dq`` are the segment lengths.
    Zero-length segments add nothing, whatever their temperatures.
    """
    d = room - np.asarray(dT_sw, dtype=float)[..., None] * span
    d0, d1 = d[..., :-1], d[..., 1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        # 1 / LMTD = ln(d0 / d1) / (d0 - d1), with log1p for nearly equal ends
        x = (d0 - d1) / d1
        inverse = np.where(x != 0.0, np.log1p(x) / (d0 - d1), 1.0 / d1)
        total = np.sum(np.where(dq > 0.0, dq * inverse, 0.0), axis=-1)
    return np.where(np.any(d <= 0.0, axis=-1), np.inf, total)


def area(q, T_wf, Q, T_sw_in, dT_sw, U, side):
    """Heat-transfer area [m2] for duty ``Q`` [kW] and seawater temperature change ``dT_sw``.

    ``q`` and ``T_wf`` have a trailing axis of points; the other arguments
    broadcast against the leading axes. Infinite where the streams touch or
    cross, NaN where an input is NaN.
    """
    q = np.asarray(q, dtype=float)
    span, room = _seawater_room(q, np.asarray(T_wf, dtype=float), T_sw_in, side)
    per_duty = _area_per_duty(span, room, np.diff(q, axis=-1), dT_sw)
    with np.errstate(invalid='ignore'):
        result = np.asarray(Q, dtype=float) * per_duty / np.asarray(U, dtype=float)
    return np.where(np.isinf(per_duty), np.inf, result)


def _illinois(fun, lo, hi, f_lo, f_hi, rtol, max_iter=100, ftol=None):
    """Root of ``fun(x, idx)`` in [lo, hi] for every element (Illinois false position).

    ``fun`` receives the current points and the indices of the elements
    they belong to. An element is done when its bracket is narrower than
    ``rtol`` relative to the point, or when ``|fun|`` is at most its
    ``ftol``. Elements whose end values do not bracket a root return NaN.
    """
    ftol = np.zeros(np.shape(lo)) if ftol is None else np.asarray(ftol, dtype=float)
    a, b, fa, fb = (np.array(v, dtype=float) for v in (lo, hi, f_lo, f_hi))
    root = np.full(a.shape, np.nan)
    root[fa == 0.0] = a[fa == 0.0]
    root[(fb == 0.0) & (fa != 0.0)] = b[(fb == 0.0) & (fa != 0.0)]
    active = np.isfinite(fa) & np.isfinite(fb) & (fa * fb < 0.0)
    kept_twice = np.zeros(a.shape, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        ai, bi, fai, fbi = a[idx], b[idx], fa[idx], fb[idx]
        c = bi - fbi * (bi - ai) / (fbi - fai)
        outside = ~np.isfinite(c) | (c <= np.minimum(ai, bi)) | (c >= np.maximum(ai, bi))
        c = np.where(outside, 0.5 * (ai + bi), c)
        fc = fun(c, idx)
        same_side = np.sign(fc) == np.sign(fbi)
        # Illinois: halve the end that is kept a second time in a row.
        a[idx] = np.where(same_side, ai, bi)
        fa[idx] = np.where(same_side, np.where(kept_twice[idx], 0.5 * fai, fai), fbi)
        kept_twice[idx] = same_side
        b[idx], fb[idx] = c, fc
        done = ((np.abs(b[idx] - a[idx]) <= rtol * np.maximum(np.abs(c), 1e-300))
                | (np.abs(fc) <= ftol[idx]))
        root[idx[done]] = c[done]
        active[idx[done]] = False
    left = np.flatnonzero(active)
    root[left] = b[left]
    return root


def _flatten(shape, *values):
    return [np.broadcast_to(np.asarray(v, dtype=float), shape).ravel() for v in values]


def duty_for_area(profile, A, T_sw_in, m_sw, cp, U, side):
    """Duty [kW] an exchanger of area ``A`` [m2] transfers with seawater flow ``m_sw`` [kg/s].

    The working-fluid ``profile`` (a :class:`Profile`) keeps its shape; the
    duty sets how far the seawater temperature changes along it. NaN where
    no positive duty fits: the working fluid is not colder (evaporator) or
    warmer (condenser) than the seawater inlet.
    """
    shape = np.broadcast_shapes(profile.shape, np.shape(A), np.shape(T_sw_in), np.shape(m_sw),
                                np.shape(U))
    if profile.shape != shape:
        raise ValueError(f"profile shape {profile.shape} does not match the elements {shape}")
    A, T_sw_in, m_sw, U = _flatten(shape, A, T_sw_in, m_sw, U)
    if profile.uniform_T is not None:
        return _duty_isothermal(profile.uniform_T.ravel(), A, T_sw_in, m_sw, cp, U,
                                side).reshape(shape)
    out = np.full(A.size, np.nan)
    for start in range(0, A.size, _CHUNK):
        flat = np.arange(start, min(start + _CHUNK, A.size))
        q, T_wf = profile.take(flat)
        out[flat] = _duty_chunk(q, T_wf, A[flat], T_sw_in[flat], m_sw[flat], cp, U[flat], side)
    return out.reshape(shape)


def _inlet_difference(T_wf, T_sw_in, side):
    return T_sw_in - T_wf if side == 'evap' else T_wf - T_sw_in


def _duty_isothermal(T_wf, A, T_sw_in, m_sw, cp, U, side):
    """Closed form of :func:`duty_for_area` for an isothermal working fluid."""
    dT_in = _inlet_difference(T_wf, T_sw_in, side)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        Q = m_sw * cp * dT_in * -np.expm1(-U * A / (m_sw * cp))
    return np.where((dT_in > 0.0) & (A >= 0.0), Q, np.nan)


def _flow_isothermal(T_wf, A, Q, T_sw_in, cp, U_nom, m_nom, side, exponent):
    """:func:`flow_for_area` for an isothermal working fluid: one equation per element,
    ``Q = m cp dT_in (1 - exp(-U(m) A / (m cp)))``, increasing in ``m``."""
    dT_in = _inlet_difference(T_wf, T_sw_in, side)

    def residual(m, idx):
        U = U_nom[idx] * (m / m_nom[idx]) ** exponent
        return m * cp * dT_in[idx] * -np.expm1(-U * A[idx] / (m * cp)) - Q[idx]

    everyone = np.arange(A.size)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lo = Q / (cp * dT_in) * (1.0 + 1e-9)   # all of the inlet difference used
        hi = np.maximum(_MAX_FLOW_RATIO * m_nom, 2.0 * lo)
        ok = (dT_in > 0.0) & (Q > 0.0)
        lo, hi = np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)
        m = _illinois(residual, lo, hi, residual(lo, everyone), residual(hi, everyone), rtol=1e-12)
    return np.where(Q > 0.0, m, np.where(Q == 0.0, 0.0, np.nan))


def _seawater_room(q, T_wf, T_sw_in, side):
    """Where the seawater temperature change counts, and the temperature room at each point.

    The temperature difference at a point is ``room - dT_sw * span``.
    """
    T_sw_in = np.asarray(T_sw_in, dtype=float)[..., None]
    if side == 'evap':
        return 1.0 - q, T_sw_in - T_wf
    if side == 'cond':
        return q, T_wf - T_sw_in
    raise ValueError("side must be 'evap' or 'cond'")


def _duty_chunk(q, T_wf, A, T_sw_in, m_sw, cp, U, side):
    span, room = _seawater_room(q, T_wf, T_sw_in, side)
    dq = np.diff(q, axis=1)
    C = m_sw * cp
    with np.errstate(divide='ignore', invalid='ignore'):
        # The streams touch at the largest duty: there the seawater has
        # changed temperature by room / span at the tightest point.
        inlet_ok = np.all(np.where(span <= 0.0, room > 0.0, True), axis=1)
        Q_max = np.min(np.where(span > 0.0, C[:, None] * room / span, np.inf), axis=1)
    Q_max = np.where(inlet_ok & (Q_max > 0.0) & np.isfinite(Q_max), Q_max, np.nan)

    # Solved for z = -ln(1 - Q / Q_max): the area grows about linearly
    # with z (exactly so for an isothermal fluid, z being the NTU), so a
    # few steps suffice.
    def residual(z, idx):
        Q = -np.expm1(-z) * Q_max[idx]
        per_duty = _area_per_duty(span[idx], room[idx], dq[idx], Q / C[idx])
        return np.minimum(Q * per_duty / U[idx], 1e300) - A[idx]

    everyone = np.arange(A.size)
    z_top = -np.log(1e-12)
    f_top = residual(np.full(A.size, z_top), everyone)
    # An exchanger so large that even the touching duty needs less area
    # transfers that duty.
    saturated = np.isfinite(Q_max) & (f_top <= 0.0)
    # Areas to 1e-11: the duty then holds to about the same.
    z = _illinois(residual, np.zeros(A.size), np.full(A.size, z_top), -A, f_top, rtol=1e-13,
                  ftol=1e-11 * A)
    z = np.where(saturated, z_top, z)
    return np.where(A > 0.0, -np.expm1(-z) * Q_max, np.where(A == 0.0, 0.0, np.nan))


def flow_for_area(profile, A, Q, T_sw_in, cp, U_nom, m_nom, side, exponent=U_FLOW_EXPONENT):
    """Seawater flow [kg/s] with which an exchanger of area ``A`` transfers ``Q`` [kW, > 0].

    The heat-transfer coefficient follows the seawater flow,
    ``U = U_nom (m / m_nom) ** exponent``. NaN where no flow up to
    ``_MAX_FLOW_RATIO * m_nom`` is enough.
    """
    shape = np.broadcast_shapes(profile.shape, np.shape(A), np.shape(Q), np.shape(T_sw_in),
                                np.shape(U_nom), np.shape(m_nom))
    if profile.shape != shape:
        raise ValueError(f"profile shape {profile.shape} does not match the elements {shape}")
    A, Q, T_sw_in, U_nom, m_nom = _flatten(shape, A, Q, T_sw_in, U_nom, m_nom)
    if profile.uniform_T is not None:
        return _flow_isothermal(profile.uniform_T.ravel(), A, Q, T_sw_in, cp, U_nom, m_nom, side,
                                exponent).reshape(shape)
    out = np.full(A.size, np.nan)
    for start in range(0, A.size, _CHUNK):
        flat = np.arange(start, min(start + _CHUNK, A.size))
        q, T_wf = profile.take(flat)
        out[flat] = _flow_chunk(q, T_wf, A[flat], Q[flat], T_sw_in[flat], cp, U_nom[flat],
                                m_nom[flat], side, exponent)
    return out.reshape(shape)


def _flow_chunk(q, T_wf, A, Q, T_sw_in, cp, U_nom, m_nom, side, exponent):
    span, room = _seawater_room(q, T_wf, T_sw_in, side)
    dq = np.diff(q, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        # Below this flow the seawater would cross the working fluid.
        inlet_ok = np.all(np.where(span <= 0.0, room > 0.0, True), axis=1)
        need = np.where(span > 0.0, np.where(room > 0.0, Q[:, None] * span / (cp * room), np.inf),
                        0.0)
        m_min = np.where(inlet_ok & (Q > 0.0), np.max(need, axis=1), np.nan)

    # Solved for y = -ln(1 - m_min / m), in which the area is close to
    # linear (as the NTU is for an isothermal fluid).
    def flow(y, idx):
        return m_min[idx] / -np.expm1(-y)

    def residual(y, idx):
        m = flow(y, idx)
        U = U_nom[idx] * (m / m_nom[idx]) ** exponent
        per_duty = _area_per_duty(span[idx], room[idx], dq[idx], Q[idx] / (m * cp))
        return np.minimum(Q[idx] * per_duty / U, 1e300) - A[idx]

    everyone = np.arange(A.size)
    with np.errstate(divide='ignore', invalid='ignore'):
        m_hi = np.maximum(_MAX_FLOW_RATIO * m_nom, 2.0 * m_min)
        y_lo = -np.log1p(-m_min / m_hi)        # the largest flow considered
        y_hi = -np.log1p(-1.0 / (1.0 + 1e-9))  # just above m_min
        y_hi = np.full(A.size, y_hi)
        y = _illinois(residual, y_lo, y_hi, residual(y_lo, everyone), residual(y_hi, everyone),
                      rtol=1e-13, ftol=1e-11 * A)
        m = flow(y, everyone)
    return np.where(Q > 0.0, m, np.where(Q == 0.0, 0.0, np.nan))
