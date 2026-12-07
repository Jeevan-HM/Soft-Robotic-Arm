"""Engine-independent pouch gas dynamics (NumPy only), shared by MuJoCo and SOFA.

STATUS: UNFITTED. The equations are physical, but the default parameters are
initial estimates and have not been fitted or tested against robot data.

Each of the 4 x 5 pouches holds an amount of gas ``N``. For polytropic
exponent ``kappa`` (1 = isothermal) its absolute pressure is
``P = (N / V) ** kappa`` where ``V`` is the *current* pouch volume, so body
motion changes pressure. The same pressure pushes back on the body through
virtual work, ``Q_j = sum_i P_gauge_i * dV_i/dq_j``. Sensing and actuation
therefore share one ``dV/dq`` and cannot be tuned independently.

A *driven* pouch exchanges gas with a regulator (first-order fill / vent after
a transport delay). A *sealed* pouch only leaks toward atmosphere. Sealed
pouches in one column are independent ("parallel") or share one instantaneous
manifold ("coupled").

Pressures cross this module's API in psi gauge; volumes are in cubic metres.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ATM_PSI = 14.696
PA_PER_PSI = 6894.76
SHAPE = (4, 5)  # (columns A/S1, B, C, D) x (pouch levels, 0 nearest the mount)


def _pouch_array(value, name):
    try:
        out = np.broadcast_to(np.asarray(value, dtype=float), SHAPE).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must broadcast to shape {SHAPE}") from exc
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


class PouchGas:
    """Gas state of all pouches with per-pouch regulator pneumatics."""

    def __init__(self, tau_fill_s=0.6, tau_vent_s=0.6, delay_fill_s=0.0,
                 delay_vent_s=0.0, gain=1.0, leak_tau_s=3000.0, kappa=1.0):
        self.tau_fill = _pouch_array(tau_fill_s, "tau_fill_s")
        self.tau_vent = _pouch_array(tau_vent_s, "tau_vent_s")
        self.delay_fill = _pouch_array(delay_fill_s, "delay_fill_s")
        self.delay_vent = _pouch_array(delay_vent_s, "delay_vent_s")
        self.gain = _pouch_array(gain, "gain")
        self.leak_tau = _pouch_array(leak_tau_s, "leak_tau_s")
        self.kappa = float(kappa)
        if min(self.tau_fill.min(), self.tau_vent.min(), self.leak_tau.min()) <= 0:
            raise ValueError("time constants must be positive")
        if min(self.delay_fill.min(), self.delay_vent.min()) < 0:
            raise ValueError("delays must be nonnegative")
        if self.gain.min() <= 0 or not 1.0 <= self.kappa <= 1.4:
            raise ValueError("gain must be positive and kappa in [1, 1.4]")
        self.sealed = np.zeros(SHAPE, dtype=bool)
        self.coupled_columns: set[int] = set()
        self.amount = None

    # -- state ------------------------------------------------------------
    def reset(self, volume, gauge_psi=0.0):
        """Unseal every pouch and set its pressure at the given volume."""
        volume = self._volume(volume)
        absolute = _pouch_array(gauge_psi, "gauge_psi") + ATM_PSI
        if absolute.min() <= 0:
            raise ValueError("absolute pressure must be positive")
        self.amount = absolute ** (1.0 / self.kappa) * volume
        self.sealed[:] = False
        self.coupled_columns = set()
        self.time = 0.0
        self.last_command = np.zeros(SHAPE)
        self.delayed_command = np.zeros(SHAPE)
        self._events: list[tuple[float, int, tuple[int, int], float]] = []
        self._sequence = 0
        self._applied = np.full(SHAPE, -1)

    def seal(self, columns, volume, topology="parallel"):
        """Close the supply to whole columns, keeping the gas they hold now."""
        if topology not in ("parallel", "coupled"):
            raise ValueError("topology must be 'parallel' or 'coupled'")
        columns = [int(c) for c in columns]
        if any(not 0 <= c < SHAPE[0] for c in columns):
            raise ValueError("column indices must be in 0..3")
        volume = self._volume(volume)
        for column in columns:
            self.sealed[column] = True
            if topology == "coupled":
                self.coupled_columns.add(column)
            else:
                self.coupled_columns.discard(column)
        self._equalise(volume)

    def pressures(self, volume):
        """Gauge pressure [psi] of every pouch at the given volume."""
        return (self.amount / self._volume(volume)) ** self.kappa - ATM_PSI

    # -- dynamics ---------------------------------------------------------
    def step(self, dt, command_psi, volume):
        """Exchange gas for ``dt`` at the current volume; return gauge psi.

        ``command_psi`` is a (4, 5) array of regulator setpoints. Entries for
        sealed pouches are ignored here; engine wrappers reject nonzero ones.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        command = _pouch_array(command_psi, "command_psi")
        if command.min() < 0:
            raise ValueError("pressure commands must be nonnegative")
        volume = self._volume(volume)
        self._delay(command)
        gauge = self.pressures(volume)
        goal = np.where(self.sealed, 0.0, self.gain * self.delayed_command)
        tau = np.where(goal > gauge, self.tau_fill, self.tau_vent)
        tau = np.where(self.sealed, self.leak_tau, tau)
        new_gauge = goal + (gauge - goal) * np.exp(-dt / tau)
        self.amount = (new_gauge + ATM_PSI) ** (1.0 / self.kappa) * volume
        self._equalise(volume)
        self.time += dt
        return self.pressures(volume)

    def set_driven_pressure(self, gauge_psi, volume):
        """Impose measured chamber pressures on driven pouches (no lag)."""
        volume = self._volume(volume)
        gauge = np.maximum(_pouch_array(gauge_psi, "gauge_psi"), 0.0)
        imposed = (gauge + ATM_PSI) ** (1.0 / self.kappa) * volume
        self.amount = np.where(self.sealed, self.amount, imposed)

    def advance_sealed(self, dt, volume):
        """Leak sealed pouches only (use with ``set_driven_pressure``)."""
        volume = self._volume(volume)
        gauge = self.pressures(volume)
        leaked = gauge * np.exp(-dt / self.leak_tau)
        amount = (leaked + ATM_PSI) ** (1.0 / self.kappa) * volume
        self.amount = np.where(self.sealed, amount, self.amount)
        self._equalise(volume)
        self.time += dt

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _volume(volume):
        volume = _pouch_array(volume, "volume")
        if volume.min() <= 0:
            raise ValueError("pouch volumes must be positive (inverted mesh?)")
        return volume

    def _equalise(self, volume):
        for column in self.coupled_columns:
            total = self.amount[column].sum()
            self.amount[column] = total * volume[column] / volume[column].sum()

    def _delay(self, command):
        for index in zip(*np.nonzero(command != self.last_command)):
            rising = command[index] > self.last_command[index]
            delay = (self.delay_fill if rising else self.delay_vent)[index]
            self._events.append((self.time + delay, self._sequence, index, float(command[index])))
            self._sequence += 1
        self.last_command = command.copy()
        due = [e for e in self._events if e[0] <= self.time + 1e-12]
        if due:
            self._events = [e for e in self._events if e[0] > self.time + 1e-12]
            for _, sequence, index, value in sorted(due):
                # A newer, faster vent request must not be undone by an older fill.
                if sequence > self._applied[index]:
                    self.delayed_command[index] = value
                    self._applied[index] = sequence


@dataclass(frozen=True)
class PouchGeometry:
    """Pouch volume as a smooth function of the 5-level articulated posture.

    Level coordinates ``q`` have shape (5, 3): extension [m], bend x [rad],
    bend y [rad]. Strain ``s = g_ext*ext + g_bend*(axis . theta)`` and
    ``V = v0 * exp(s_max * tanh(s / s_max))``. The tanh makes volume change,
    and hence force, saturate like strain-limiting fabric.
    """
    v0: float
    g_ext: float
    g_bend: float
    axes: np.ndarray  # (4, 2): +theta along axes[c] increases volume of column c
    s_max: float = 0.5

    def __post_init__(self):
        if self.v0 <= 0 or self.s_max <= 0 or np.shape(self.axes) != (4, 2):
            raise ValueError("invalid pouch geometry")

    def _strain(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (SHAPE[1], 3) or not np.isfinite(q).all():
            raise ValueError("q must be finite with shape (5, 3)")
        return self.g_ext * q[:, 0][None, :] + self.g_bend * (self.axes @ q[:, 1:].T)

    def volumes(self, q):
        return self.v0 * np.exp(self.s_max * np.tanh(self._strain(q) / self.s_max))

    def generalized_forces(self, q, gauge_psi):
        """Virtual-work forces (5, 3): axial [N], bend x and y [N m]."""
        ratio = np.tanh(self._strain(q) / self.s_max)
        dv_ds = self.volumes(q) * (1.0 - ratio ** 2)
        work = _pouch_array(gauge_psi, "gauge_psi") * PA_PER_PSI * dv_ds  # (4, 5)
        return np.column_stack([self.g_ext * work.sum(axis=0),
                                self.g_bend * (work.T @ self.axes)])


def level_gravity_stiffness(cfg, g=9.81):
    """Small-angle gravity restoring stiffness [N m/rad] at each bend joint."""
    h = cfg.level_height()
    out = np.zeros(cfg.n_pouches)
    for k in range(cfg.n_pouches):
        below = sum((cfg.mass / cfg.n_pouches) * (i - k + 0.5) * h
                    + 0.006 * (i - k) * h for i in range(k, cfg.n_pouches))
        below += (cfg.tip_mass + 0.010) * (cfg.n_pouches - k) * h
        out[k] = g * below
    return out


def initial_estimate(calibration, bend_sign=1.0, reference_charge_psi=2.0, kappa=1.0):
    """Starting parameters derived from the historical sealed-S1 calibration.

    Bending ``dV/dq`` comes from the fitted *sensing* coupling (median
    |psi per rad| of the five sealed pouches), because that fixes how much
    pressure responds to motion. The matching actuation torque is much larger
    than the historical fitted torque, so the passive bending stiffness (with
    gravity included) is raised by the same ratio to keep the small-angle
    static deflection per psi. This is an estimate, not a fit.

    Returns ``(geometry, joint_stiffness (5,), stiffness_ratio)``.
    """
    cfg = calibration.make_arm_config()
    if bend_sign not in (-1.0, 1.0):
        raise ValueError("bend_sign must be +1 (historical) or -1")
    coupling = np.abs(np.asarray(
        calibration.reservoirs["parallel"]["curvature_coupling_psi_per_rad"], float))
    v0 = np.pi * cfg.col_radius ** 2 * cfg.level_height()
    g_bend = float(np.median(coupling)) / (kappa * (ATM_PSI + reference_charge_psi))
    g_ext = cfg.extension_gain / (PA_PER_PSI * v0)
    phi = cfg.col_azimuths()
    axes = np.stack([-np.sin(phi), np.cos(phi)], axis=1)
    if cfg.hang_down:
        axes = -axes
    geometry = PouchGeometry(v0=v0, g_ext=g_ext, g_bend=g_bend, axes=bend_sign * axes)
    legacy_torque = cfg.pressure_gain * cfg.moment_arm  # N m per psi per pouch
    ratio = PA_PER_PSI * v0 * g_bend / legacy_torque
    gravity = level_gravity_stiffness(cfg)
    stiffness = ratio * (cfg.base_stiffness + gravity) - gravity
    return geometry, stiffness, float(ratio)
