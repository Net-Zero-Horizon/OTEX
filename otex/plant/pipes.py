# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Seawater pipes: sizing at design, pressure drop and pumping power.

Each seawater stream runs through pairs of equal inlet and outlet pipes and
one heat exchanger. The pumps overcome the pipe friction, a lumped loss
coefficient ``K_L`` at the seawater velocity in the heat exchanger
(``inputs['u_HX']`` at the design flow, in proportion to the flow in
operation) and the density head of the water in the pipes.
"""

import numpy as np

G = 9.81  # m/s2
# Thickness H [m] of the warm layer above an intake at depth D [m]: the ocean
# above it is lighter than a column of water from D by g H (rho(T_D) - rho(T_surface)),
# densities at 35 g/kg. Medians over the WOA23 annual climatology (Locarnini
# et al. 2024, Reagan et al. 2024, temperature and salinity, 30 S-30 N) where
# the top 20 m are at least 16 K warmer than D (scripts/warm_layer_from_woa.py). Against the full profiles the
# head is unbiased, with 80 % of the sites within 2.4 kPa at 1000 m and 4.1 kPa
# at 3000 m.
_WARM_LAYER_DEPTH = (400.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0, 2000.0, 2500.0, 3000.0)
_WARM_LAYER_THICKNESS = (137.0, 159.0, 178.0, 198.0, 219.0, 243.0, 272.0, 287.0, 297.0)

# A design that needs a slower flow or more pipe pairs has no pipes (NaN).
MIN_VELOCITY = 0.1       # m/s
MAX_PIPE_PAIRS = 1000
# Bisection steps of the fastest velocity: 2**-50 of the bracket.
_BISECTION_STEPS = 50
# Search of the cheapest velocity: a geometric grid from the fastest
# velocity down to MIN_VELOCITY (12 % apart), then golden-section steps
# between the neighbours of the best point (to 3e-4 of the velocity).
_GRID_POINTS = 24
_GOLDEN_STEPS = 16


def seawater_viscosity(T, salinity=35.0):
    """Dynamic viscosity [Pa s] of seawater at ``T`` [°C] and ``salinity`` [g/kg].

    Sharqawy, Lienhard & Zubair (2010), Desalination and Water Treatment
    16, 354-380: within 1.5 % of the data from 0 to 180 °C and 0 to 150 g/kg.
    """
    S = salinity / 1000.0
    mu_water = 4.2844e-5 + 1.0 / (0.157 * (T + 64.993)**2 - 91.296)
    A = 1.541 + 1.998e-2 * T - 9.52e-5 * T**2
    B = 7.974 - 7.561e-2 * T + 4.724e-4 * T**2
    return mu_water * (1.0 + A * S + B * S**2)


def friction_factor(Re, relative_roughness):
    """Darcy friction factor of turbulent pipe flow.

    Swamee & Jain (1976), J. Hydraulics Division 102(5): the explicit form
    of the Colebrook equation, within 1 % of it for 5e3 < Re < 1e8 and
    1e-6 < roughness / diameter < 1e-2.
    """
    return 0.25 / np.log10(relative_roughness / 3.7 + 5.74 / Re**0.9)**2


def pressure_drop(T_water, u_water, d_pipes, rho_water, roughness, length, K_L, u_HX):
    """Pressure drop [kPa] of seawater through its pipes and heat exchanger.

    Pipe friction over ``length`` [m] at the pipe velocity ``u_water``
    [m/s], plus ``K_L`` dynamic pressures at the heat-exchanger velocity
    ``u_HX`` [m/s]. ``T_water`` [°C] sets the viscosity, ``roughness`` [m]
    the friction.
    """
    Re = rho_water * u_water * d_pipes / seawater_viscosity(T_water)
    f = friction_factor(Re, roughness / d_pipes)
    return (f * length / d_pipes * u_water**2 + K_L * u_HX**2) * rho_water / 2 / 1000


def seawater_density(T, salinity=35.0):
    """Density [kg/m3] of seawater at ``T`` [°C], ``salinity`` [g/kg] and one atmosphere.

    UNESCO EOS-80 (Millero & Poisson 1981, Deep-Sea Research 28A, 625-629).
    """
    rho_water = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T**2 + 1.001685e-4 * T**3
                 - 1.120083e-6 * T**4 + 6.536332e-9 * T**5)
    A = 8.24493e-1 - 4.0899e-3 * T + 7.6438e-5 * T**2 - 8.2467e-7 * T**3 + 5.3875e-9 * T**4
    B = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T**2
    return rho_water + A * salinity + B * salinity**1.5 + 4.8314e-4 * salinity**2


def density_head(T_in, T_out, T_surface, inlet_depth, outlet_depth):
    """Pressure [kPa] the pumps add because the water in the pipes is denser than the ocean around them.

    Water at ``T_in`` [°C] rises from ``inlet_depth`` [m] inside a column
    heavier than the warm layer around it; water discharged at ``T_out``
    sinks back to ``outlet_depth`` and returns part of that. ``T_surface``
    is the temperature of the surface layer, the warm-water inlet.
    """
    warm_layer = np.minimum(inlet_depth, np.interp(inlet_depth, _WARM_LAYER_DEPTH, _WARM_LAYER_THICKNESS))
    rho_surface = seawater_density(T_surface)
    return G * (warm_layer * (seawater_density(T_in) - rho_surface)
                - outlet_depth * (seawater_density(T_out) - rho_surface)) / 1000


def pipe_lengths(inputs):
    """Lengths [m] of the warm- and cold-water pipes, inlet and outlet together.

    Offshore, both inlets hang from the platform down to their intake depths.
    An onshore plant on the coast draws its cold water through a pipe laid
    straight along the seabed to the intake depth at the site,
    ``inputs['dist_shore']`` [km] out; its warm-water intake and both
    outlets lie close to the coast.
    """
    length_CW = inputs['length_CW']
    if inputs.get('installation_type', 'offshore') == 'onshore':
        if 'dist_shore' not in inputs:
            raise ValueError("An onshore plant needs inputs['dist_shore'] [km] to size its cold-water pipe.")
        depth = inputs['length_CW_inlet']
        run = 1000.0 * np.ravel(np.asarray(inputs['dist_shore'], dtype=np.float64))
        length_CW = length_CW - depth + np.hypot(run, depth)
    return inputs['length_WW'], length_CW


def pump_power(m_water, rho_water, p_drop, inputs):
    """Electric power [kW] of the pumps that move ``m_water`` [kg/s] against ``p_drop`` [kPa].

    A negative pressure drop (a stream that would flow by gravity) needs no power and gives none back.
    """
    return m_water / rho_water * np.maximum(p_drop, 0.0) / inputs['eff_sw_pump_hyd'] / inputs['eff_sw_pump_el']


def _pipe_pairs(area, max_area):
    """Fewest pipe pairs (at least one) whose diameter stays within the maximum."""
    return np.maximum(np.ceil(area / max_area * (1 - 1e-12)), 1.0)


def _pipes(T, m, rho, length, head, inputs, u):
    """Pipes that carry ``m`` [kg/s] at the velocity ``u`` [m/s] in the fewest pairs."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        A_pipes = m / rho / u
        pairs = _pipe_pairs(A_pipes, np.pi / 4 * inputs['max_d']**2)
        pairs = np.where(np.isfinite(A_pipes) & (pairs <= MAX_PIPE_PAIRS), pairs, np.nan)
        d_pipes = np.sqrt(4 * A_pipes / (np.pi * pairs))
        wall = d_pipes / inputs['SDR_ratio']
        m_pipes = np.pi / 4 * ((d_pipes + 2 * wall)**2 - d_pipes**2) * length * inputs['rho_pipe'] * pairs
        p_drop = pressure_drop(T, u, d_pipes, rho, inputs['roughness_pipe'], length, inputs['K_L'],
                               inputs['u_HX']) + head
    return {
        'd_pipes': d_pipes,
        'num_pipes': 2 * pairs,
        'm_pipes': m_pipes,
        'A_pipes': A_pipes,
        'u_pipes': u + 0 * pairs,
        'p_drop': p_drop,
        'p_pump': pump_power(m, rho, p_drop, inputs),
    }


def _fastest_velocity(T, m, rho, length, head, inputs):
    """Highest velocity up to ``inputs['u_pipes']`` whose pressure drop stays below ``inputs['max_p']``.

    Within one pair count the pressure drop rises with the velocity, so the
    velocity is the root of ``pressure_drop = max_p`` there, or the top of
    the range; more pairs are taken only when none is feasible with fewer.
    """
    Q = m / rho
    max_area = np.pi / 4 * inputs['max_d']**2
    max_p = inputs['max_p']

    def drop(u, pairs):
        d = np.sqrt(4 * Q / (np.pi * pairs * u))
        return pressure_drop(T, u, d, rho, inputs['roughness_pipe'], length, inputs['K_L'], inputs['u_HX']) + head

    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        top = np.full(np.shape(Q), float(inputs['u_pipes']))
        pairs = _pipe_pairs(Q / top, max_area)
        sized = (pairs <= MAX_PIPE_PAIRS) & (drop(top, pairs) < max_p)
        u = np.where(sized, top, np.nan)
        pending = ~sized & np.isfinite(Q) & (Q > 0) & (pairs <= MAX_PIPE_PAIRS)
        while np.any(pending):
            # Slowest velocity that still fits ``pairs`` pipes of the maximum diameter.
            bottom = np.maximum(Q / (pairs * max_area), MIN_VELOCITY)
            bracketed = pending & (drop(bottom, pairs) < max_p)
            if np.any(bracketed):
                lo, hi = bottom.copy(), top.copy()
                for _ in range(_BISECTION_STEPS):
                    mid = (lo + hi) / 2
                    ok = drop(mid, pairs) < max_p
                    lo = np.where(ok, mid, lo)
                    hi = np.where(ok, hi, mid)
                u = np.where(bracketed, lo, u)
            # Too slow, or too many pairs: no pipes.
            pending &= ~bracketed & (bottom > MIN_VELOCITY) & (pairs < MAX_PIPE_PAIRS)
            top = np.where(pending, bottom, top)
            pairs = np.where(pending, pairs + 1, pairs)
    return u


def _cheapest_velocity(u_fast, cost):
    """Velocity in ``[MIN_VELOCITY, u_fast]`` with the lowest ``cost(u)``.

    ``cost`` takes velocities with leading axes over the shape of
    ``u_fast`` and is NaN or infinite where a velocity is not allowed; the
    result is NaN where ``u_fast`` is.
    """
    def value(u):
        c = np.asarray(cost(u), dtype=np.float64)
        return np.where(np.isfinite(c), c, np.inf)

    steps = np.arange(_GRID_POINTS) / (_GRID_POINTS - 1)
    grid = u_fast * (MIN_VELOCITY / u_fast)**steps.reshape((-1,) + (1,) * np.ndim(u_fast))
    values = value(grid)
    best = np.argmin(values, axis=0)
    u_best = np.take_along_axis(grid, best[None], 0)[0]
    c_best = np.take_along_axis(values, best[None], 0)[0]

    # Golden-section search between the neighbours of the best grid point
    # (the grid runs from fast to slow).
    hi = np.take_along_axis(grid, np.maximum(best - 1, 0)[None], 0)[0]
    lo = np.take_along_axis(grid, np.minimum(best + 1, _GRID_POINTS - 1)[None], 0)[0]
    r = (np.sqrt(5) - 1) / 2
    x1, x2 = hi - r * (hi - lo), lo + r * (hi - lo)
    f1, f2 = value(np.stack([x1, x2]))
    for _ in range(_GOLDEN_STEPS):
        left = f1 < f2
        hi, lo = np.where(left, x2, hi), np.where(left, lo, x1)
        x_kept, f_kept = np.where(left, x1, x2), np.where(left, f1, f2)
        x_new = np.where(left, hi - r * (hi - lo), lo + r * (hi - lo))
        f_new = value(x_new)
        x1, f1 = np.where(left, x_new, x_kept), np.where(left, f_new, f_kept)
        x2, f2 = np.where(left, x_kept, x_new), np.where(left, f_kept, f_new)
    u_golden, c_golden = np.where(f1 < f2, x1, x2), np.minimum(f1, f2)
    u = np.where(c_golden < c_best, u_golden, u_best)
    return np.where(np.isfinite(np.minimum(c_golden, c_best)), u, np.nan)


def seawater_pipe_sizing(T_in, m_water, rho, length, inputs, head=0.0, cost=None):
    """Inlet and outlet pipes for a seawater flow ``m_water`` [kg/s] at design.

    The flow runs in the fewest pipe pairs no wider than ``inputs['max_d']``
    [m], at a velocity up to ``inputs['u_pipes']`` [m/s] whose pressure
    drop stays below ``inputs['max_p']`` [kPa]: the fastest such velocity,
    or with ``cost`` the one of lowest ``cost(pipes)``, a function of the
    dict returned here. ``length`` [m] is the inlet and outlet pipe together;
    ``head`` [kPa] adds to the pressure drop (:func:`density_head`).

    Returns ``d_pipes`` [m], ``num_pipes`` (twice the pairs), ``m_pipes``
    [kg], ``A_pipes`` [m2, all pairs], ``u_pipes`` [m/s], ``p_drop`` [kPa]
    and ``p_pump`` [kW]. All NaN where the flow needs more than
    ``MAX_PIPE_PAIRS`` pairs or a velocity below ``MIN_VELOCITY``.
    """
    shape = np.broadcast_shapes(np.shape(T_in), np.shape(m_water)) or (1,)
    T = np.broadcast_to(np.asarray(T_in, dtype=np.float64), shape)
    m = np.broadcast_to(np.asarray(m_water, dtype=np.float64), shape)

    u = _fastest_velocity(T, m, rho, length, head, inputs)
    if cost is not None:
        def cost_at(v):
            pipes = _pipes(T, m, rho, length, head, inputs, v)
            c = np.asarray(cost(pipes), dtype=np.float64)
            c = np.reshape(c, np.shape(v)) if c.size == np.size(v) else np.broadcast_to(c, np.shape(v))
            return np.where(pipes['p_drop'] <= inputs['max_p'] * (1 + 1e-9), c, np.inf)
        u = _cheapest_velocity(u, cost_at)
    return _pipes(T, m, rho, length, head, inputs, u)


def seawater_pipes_operation(m_water_ts, T_water_ts, rho_water, length, A_pipes, d_pipes, m_water_nom, inputs,
                             head_ts=0.0):
    """Pressure drop [kPa] and pump power [kW] of the design pipes at the flows ``m_water_ts`` [kg/s].

    The heat-exchanger velocity follows the flow from ``inputs['u_HX']`` at
    the design flow ``m_water_nom`` [kg/s]; ``head_ts`` [kPa] adds to the
    pressure drop (:func:`density_head`).
    """
    u_water_ts = m_water_ts / rho_water / A_pipes
    u_HX_ts = inputs['u_HX'] * m_water_ts / m_water_nom
    p_drop_ts = pressure_drop(T_water_ts, u_water_ts, d_pipes, rho_water,
                              inputs['roughness_pipe'], length, inputs['K_L'], u_HX_ts) + head_ts
    return p_drop_ts, pump_power(m_water_ts, rho_water, p_drop_ts, inputs)
