"""
Stratified tank model using TDMA (Tri-Diagonal Matrix Algorithm).

This module provides a 1D stratified hot-water tank model with vertical discretization.
The model uses effective thermal conductivity to account for both molecular conduction
and natural convection driven by buoyancy forces.
"""

import itertools
import math

import numpy as np

from ._inputs import as_float64, as_python_float
from .tdma import solve_tridiagonal_with_entry
from .tmhp.constants import beta, c_w, g, k_w, mu_w, rho_w


def calc_node_UA_arr(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """Node-to-ambient conductance of a vertically layered cylindrical tank.

    With ``r1 = r0 + x_shell``, ``r2 = r1 + x_ins`` and ``dz = H / N`` every
    node receives the radial conductance of its own side-wall segment, inner
    film, steel shell, insulation and outer film in series::

        side = 2π dz / (1/(h_w r0) + ln(r1/r0)/k_shell + ln(r2/r1)/k_ins + 1/(h_o r2))

    The top node (index 0) and the bottom node (index N-1) each add one flat
    end disc in parallel; with ``N == 1`` the single node receives both.  An
    end disc is a plane wall in series: inner film and shell over the inner
    disc area ``π r0²``, insulation and outer film over ``π r2²``::

        cap = π / ((1/h_w + x_shell/k_shell)/r0² + (x_ins/k_ins + 1/h_o)/r2²)

    Parameters
    ----------
    H : float
        Tank inner height [m], > 0.
    N : int
        Number of layers, ≥ 1.
    r0 : float
        Inner radius [m], > 0.
    x_shell, x_ins : float
        Shell and insulation thickness [m], ≥ 0.
    k_shell, k_ins : float
        Shell and insulation conductivity [W/(m·K)], > 0.
    h_w, h_o : float
        Water-side and ambient-side film coefficients [W/(m²·K)], > 0.

    Returns
    -------
    np.ndarray
        Per-node UA [W/K], shape (N,). Its sum is the whole-tank UA (side over
        the full height plus both end discs).

    Raises
    ------
    TypeError
        If an input is not a real number.
    ValueError
        If ``N`` is not a positive integer or an input is out of range, NaN
        or infinite.
    """
    N, H, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = _tank_inputs(
        H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o
    )
    r1 = r0 + x_shell
    r2 = r1 + x_ins
    side = (
        2
        * math.pi
        * (H / N)
        / (1 / (h_w * r0) + math.log1p(x_shell / r0) / k_shell + math.log1p(x_ins / r1) / k_ins + 1 / (h_o * r2))
    )
    cap = math.pi / ((1 / h_w + x_shell / k_shell) / r0**2 + (x_ins / k_ins + 1 / h_o) / r2**2)
    ua = np.full(N, side)
    ua[0] += cap
    ua[-1] += cap
    return ua


def _finite(name, value):
    """``value`` as a Python float; a NaN or infinity is a ``ValueError``, a non-number a ``TypeError``."""
    number = as_python_float(name, value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _finite_profile(name, value, n):
    """``value`` as a float array of shape (n,) holding finite numbers."""
    arr = np.atleast_1d(as_float64(name, value))
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _node_index(value, name, N):
    """0-based index of the 1-based node number ``value``; ``None`` stays ``None``.

    Integer-valued floats are accepted; a fractional value, which ``int()``
    would truncate to another node, is refused.
    """
    if value is None:
        return None
    number = as_python_float(name, value)
    if number not in range(1, N + 1):
        raise ValueError(f"{name} must be an integer node number in 1..{N}, got {value!r}")
    return int(number) - 1


def _tank_inputs(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """``N`` as an int and the other tank inputs as Python floats, or an error naming the input."""
    N = as_python_float("N", N)
    if not (N >= 1 and N.is_integer()):
        raise ValueError(f"N must be an integer number of layers >= 1, got {N}")
    values = [int(N)]
    for name, value in dict(
        H=H, r0=r0, x_shell=x_shell, x_ins=x_ins, k_shell=k_shell, k_ins=k_ins, h_w=h_w, h_o=h_o
    ).items():
        number = _finite(name, value)
        if number < 0.0 or (number == 0.0 and name not in ("x_shell", "x_ins")):
            sign = "non-negative" if name in ("x_shell", "x_ins") else "positive"
            raise ValueError(f"{name} must be {sign}, got {number}")
        values.append(number)
    return values


class StratifiedTankTDMA:
    """
    TDMA-based 1D stratified hot-water tank model (vertical discretization).

    This class models a cylindrical storage tank split into N vertical layers (nodes).
    Each node enforces an energy balance that includes:

    - Storage term ``C·V·dT/dt`` with volumetric heat capacity C = ρ c
      [J/(m³·K)] and node volume V; ``C·V`` is the node heat capacity [J/K].
    - Effective thermal conduction between adjacent nodes using effective
      conductivity (k_eff) that accounts for both molecular conduction and
      natural convection driven by buoyancy forces.
    - Advection due to draw/inlet flow (G = rho_w * c_w * dV).
    - Heat loss to ambient through a per-node UA array (side wall segment for
      every node; one top and one bottom disc added once to the end nodes,
      see ``calc_node_UA_arr``).
    - Optional point heater applied at a single node.
    - Optional external loop advection across a node range in either direction,
      with loop heat input Q_loop.

    Effective Thermal Conductivity Approach:
    ----------------------------------------
    The model uses an effective thermal conductivity (k_eff) approach to
    integrate molecular conduction and natural convection effects. For each
    node pair (i, i+1), the effective conductivity is calculated based on:

    - Temperature difference (dT = T[i+1] - T[i])
    - Rayleigh number (Ra), which characterizes the buoyancy-driven flow
    - Nusselt number (Nu), which relates effective to molecular conductivity

    Stable stratification (dT < 0, upper warmer than lower):

    - Convection is suppressed, primarily molecular conduction
    - Nu = 1 + 0.1 · (Ra / 1708)^0.25

    Unstable stratification (dT > 0, lower warmer than upper) and dT = 0:

    - Conduction (Ra < 1e3): Nu = 1
    - Laminar convection (1e3 ≤ Ra < 1e7): Nu = 0.2 · Ra^0.25
    - Turbulent convection (Ra ≥ 1e7): Nu = 0.1 · Ra^0.33

    The effective conduction coefficient between nodes is:
    K_eff = k_eff * A / dh, where k_eff = k_molecular * Nu

    Each step is backward Euler: storage, conduction, wall loss, draw and
    loop advection all use the new temperatures, while k_eff is evaluated
    from the old profile. The tri-diagonal system (plus one off-band entry
    when a closed loop connects non-adjacent nodes) is solved directly, so
    the discrete whole-tank energy balance closes to rounding error.

    Units

    - Temperatures: K
    - Geometry: m
    - Volumetric flow: m³/s
    - UA, K: W/K
    - Heater power, heat flows: W

    Parameters
    ----------
    H : float
        Tank height [m].
    N : int
        Number of vertical layers (nodes), ≥ 1. Node 1 (index 0) is the top.
    r0 : float
        Inner radius of tank [m] (D = 2*r0).
    x_shell : float
        Shell thickness [m].
    x_ins : float
        Insulation thickness [m].
    k_shell : float
        Shell thermal conductivity [W/mK].
    k_ins : float
        Insulation thermal conductivity [W/mK].
    h_w : float
        Internal convective heat transfer coefficient (water side) [W/m²K].
    h_o : float
        External convective heat transfer coefficient (ambient side) [W/m²K].
    C_d_mix : float
        Empirical discharge coefficient for buoyancy-driven mixing [-].
        (Note: This parameter is retained for compatibility but is not used
        in the effective conductivity approach.)

    Attributes
    ----------
    H, D, N : float, float, int
        Geometry and discretization (D = 2*r0).
    A : float
        Cross-sectional area [m²].
    dh : float
        Layer height [m].
    V : float
        Per-node volume [m³].
    UA : np.ndarray
        Node-to-ambient UA per node [W/K], shape (N,).
    K : float
        Reference axial conduction equivalent between nodes [W/K]
        (based on molecular conductivity only, for reference).
    C : float
        Volumetric heat capacity of water ρ c [J/(m³·K)] (not a node
        capacitance; the node heat capacity is ``C * V`` [J/K]).
    C_d_mix : float
        Mixing discharge coefficient [-] (retained for compatibility).
    g : float
        Gravitational acceleration [m/s²].
    beta : float
        Volumetric expansion coefficient of water [1/K].
    nu : float
        Kinematic viscosity of water [m²/s].
    alpha : float
        Thermal diffusivity of water [m²/s].
    Pr : float
        Prandtl number [-].
    k_molecular : float
        Molecular thermal conductivity of water [W/m·K].
    Ra_critical : float
        Critical Rayleigh number for stable stratification (≈1708).
    k_eff : np.ndarray
        Effective thermal conductivity between node pairs [W/m·K],
        shape (N-1,), updated during each time step.
    K_eff : np.ndarray
        Effective conduction coefficient between node pairs [W/K],
        shape (N-1,), updated during each time step.
    G_use, G_loop : float
        Flow-related terms cached from the last update step.

    Methods
    -------
    effective_conductivity(T_upper, T_lower)
        Calculate effective thermal conductivity between two nodes based on
        temperature difference and Rayleigh number.
    update_tank_temp(...)
        Advance temperatures by one time step using the TDMA scheme.
        Heater and optional external loop can be applied. Heater and loop
        node indices are 1-based in the public API.
    info(as_dict=False, precision=3)
        Print or return a concise summary of model geometry and thermal properties.

    Notes
    -----
    - Heater/loop node indices are 1-based (converted to 0-based internally).
    - External loop terms represent directed advection across a node range;
      the loop return temperature is ``T_out + Q_loop / G_loop`` with
      ``T_out`` at the new time level, so the loop delivers exactly Q_loop.
      The loop carries no water inventory (no transport delay).
    - The effective conductivity approach replaces the previous Boussinesq
      mixing flow model, providing a more physically consistent representation
      of heat transfer in stratified tanks.
    """

    def __init__(self, H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o, C_d_mix):
        """Build the tank geometry and per-node wall conductance.

        Parameters are described in the class docstring. ``self.UA`` comes
        from ``calc_node_UA_arr``; it may be replaced afterwards by any
        non-negative array of shape (N,) (e.g. zeros for an adiabatic tank).

        Raises
        ------
        TypeError, ValueError
            As ``calc_node_UA_arr``.
        """
        N, H, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = _tank_inputs(
            H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o
        )
        self.UA = calc_node_UA_arr(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o)
        self.H = H
        self.D = 2 * r0
        self.N = N
        self.A = np.pi * self.D**2 / 4.0
        self.dh = H / N
        self.V = self.A * self.dh
        self.K = k_w * self.A / self.dh
        self.C = c_w * rho_w
        self.C_d_mix = C_d_mix

        # Water transport properties (for effective conductivity calculation)
        self.g = g  # Gravitational acceleration [m/s²]
        self.beta = beta  # Volumetric expansion coefficient [1/K]
        self.nu = mu_w / rho_w  # Kinematic viscosity [m²/s]
        self.alpha = k_w / (rho_w * c_w)  # Thermal diffusivity [m²/s]
        self.Pr = (mu_w / rho_w) / (k_w / (rho_w * c_w))  # Prandtl number [-]
        self.k_molecular = k_w  # Molecular thermal conductivity [W/m·K]
        self.Ra_critical = 1708  # Critical Rayleigh number (horizontal layer)

    def effective_conductivity(self, T_upper, T_lower):
        """Calculate effective thermal conductivity between two adjacent nodes.

        Integrates molecular conduction and buoyancy-driven natural convection
        into a single effective conductivity using the Rayleigh–Nusselt approach.

        With ``dT = T_lower - T_upper`` and the node height ``dh`` as length
        scale, ``Ra = g β |dT| dh³ / (ν α)`` where ``ν = μ_w / ρ_w`` and
        ``α = k_w / (ρ_w c_w)``; ``k_eff = k_w · Nu``.

        Stable stratification (dT < 0, upper warmer):
            Convection is suppressed; heat transfer is primarily by conduction.
            Nu = 1 + 0.1 · (Ra / Ra_c)^0.25 with Ra_c = 1708.

        Unstable stratification (dT > 0, lower warmer) and dT = 0:
            Buoyancy drives natural convection, enhancing heat transfer.
            - Ra < 1e3:  Nu = 1.0 (conduction-dominated)
            - Ra < 1e7:  Nu = 0.2 · Ra^0.25 (laminar convection)
            - Ra ≥ 1e7:  Nu = 0.1 · Ra^0.33 (turbulent convection)

        The coefficients above are this model's; the references below are
        background for the Rayleigh–Nusselt approach, not the source of a
        specific equation. ``tests/test_stratified_tank.py`` pins hand-computed
        values of every branch.

        Parameters
        ----------
        T_upper : float
            Temperature of the upper node [K].
        T_lower : float
            Temperature of the lower node [K].

        Returns
        -------
        k_eff : float
            Effective thermal conductivity [W/m·K].

        References
        ----------
        Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, 7th ed.
        Bejan, *Convection Heat Transfer*, 4th ed.
        """
        dT = _finite("T_lower", T_lower) - _finite("T_upper", T_upper)
        Ra = self.g * self.beta * abs(dT) * self.dh**3 / (self.nu * self.alpha)
        if dT < 0.0:  # stable: convection suppressed
            Nu = 1.0 + 0.1 * (Ra / self.Ra_critical) ** 0.25
        elif Ra < 1e3:
            Nu = 1.0
        elif Ra < 1e7:
            Nu = 0.2 * Ra**0.25
        else:
            Nu = 0.1 * Ra**0.33
        return self.k_molecular * Nu

    # ═══ Time-stepping ═════════════════════════════════════════════════════

    def update_tank_temp(
        self,
        T,
        dt,
        T_in,
        dV_use,
        T_amb,
        T0,
        heater_node=None,
        heater_capacity=None,
        loop_outlet_node=None,
        loop_inlet_node=None,
        dV_loop=0.0,
        Q_loop=0.0,
    ):
        """Advance node temperatures by one backward-Euler time step.

        Energy balance of node i (index 0 = top)::

            C·V·(T'_i - T_i)/dt = conduction to neighbours + UA_i (T_amb - T'_i)
                                  + heater + draw advection + loop advection

        where primed temperatures are unknown and k_eff is evaluated from
        ``T``. Draw water leaves the top node and mains water enters the
        bottom node. The loop leaves at ``loop_outlet_node`` and returns at
        ``loop_inlet_node`` at ``T'_out + Q_loop / G_loop``. Between two nodes
        the water moves with the net flow of draw and loop, at the
        temperature of the node it leaves: a loop returning at the top against
        an equal draw moves nothing between the nodes. Summed over all
        nodes, the step satisfies exactly (to rounding)::

            Σ C·V·(T'_i - T_i)/dt = heater + Q_loop
                                    + G_use (T_in - T'_top) - Σ UA_i (T'_i - T_amb)

        Parameters
        ----------
        T : array_like
            Current node temperatures [K], shape (N,).
        dt : float
            Time step size [s], > 0.
        T_in : float
            Inlet (mains) water temperature [K].
        dV_use : float
            Draw-off volumetric flow rate [m³/s], ≥ 0.
        T_amb : float
            Ambient temperature [K].
        T0 : float
            Dead-state (reference) temperature for exergy [K]; stored as
            ``self.T0`` and not used in the balance.
        heater_node : int, optional
            1-based node index of the heater, in ``1..N``. Node numbers
            (here and for the loop) must be integers; integer-valued floats
            such as ``5.0`` are accepted, fractional values are rejected.
        heater_capacity : float, optional
            Heater thermal output [W]. ``None`` means 0 W. A non-zero value
            requires ``heater_node``; 0 W needs no node.
        loop_outlet_node : int, optional
            1-based node index where the external loop leaves the tank.
        loop_inlet_node : int, optional
            1-based node index where the external loop returns. With
            ``dV_loop > 0`` it must differ from ``loop_outlet_node``; with zero
            flow the two node numbers are only range-checked and may be equal.
        dV_loop : float, optional
            External loop volumetric flow rate [m³/s], ≥ 0. A positive value
            requires both loop nodes.
        Q_loop : float, optional
            Heat added to the loop stream outside the tank [W]. Non-zero only
            with ``dV_loop > 0``.

        Returns
        -------
        np.ndarray
            Node temperatures at the end of the step [K], shape (N,).

        Raises
        ------
        TypeError
            If an input is not a real number.
        ValueError
            If ``T`` or ``self.UA`` does not have shape (N,); an input is NaN
            or infinite; ``dt`` is not positive; a flow rate or an element of
            ``self.UA`` is negative; a node number is not an integer in
            ``1..N`` (also when its flow is zero); ``heater_capacity`` is
            non-zero without ``heater_node``; loop nodes are missing or equal
            while ``dV_loop > 0``; or ``Q_loop`` is non-zero without loop flow.
            These inputs would otherwise drop or move a source silently.

        Notes
        -----
        Side effects: on success sets ``self.T0``, ``self.G_use``,
        ``self.G_loop``, ``self.k_eff`` and ``self.K_eff``. A call that raises
        leaves them unchanged. ``T`` is not modified.
        """
        N = self.N
        T = _finite_profile("T", T, N)
        UA = _finite_profile("UA", self.UA, N)
        if np.any(UA < 0.0):
            raise ValueError("UA must be non-negative")
        dt, T_in, T_amb, T0, dV_use, dV_loop, Q_loop, heater = (
            _finite(name, value)
            for name, value in dict(
                dt=dt,
                T_in=T_in,
                T_amb=T_amb,
                T0=T0,
                dV_use=dV_use,
                dV_loop=dV_loop,
                Q_loop=Q_loop,
                heater_capacity=0.0 if heater_capacity is None else heater_capacity,
            ).items()
        )
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if dV_use < 0.0 or dV_loop < 0.0:
            raise ValueError(f"dV_use and dV_loop must be non-negative, got {dV_use} and {dV_loop}")

        # ---- Node numbers: validated whenever given, even with zero flow -----------
        heater_idx = _node_index(heater_node, "heater_node", N)
        out_idx = _node_index(loop_outlet_node, "loop_outlet_node", N)
        in_idx = _node_index(loop_inlet_node, "loop_inlet_node", N)
        if heater_idx is None and heater != 0.0:
            raise ValueError(f"heater_capacity = {heater} W needs a heater_node to reach the tank")
        G_use = c_w * rho_w * dV_use
        G_loop = c_w * rho_w * dV_loop
        if G_loop > 0.0:
            if out_idx is None or in_idx is None:
                raise ValueError("dV_loop > 0 requires both loop_outlet_node and loop_inlet_node")
            if out_idx == in_idx:
                raise ValueError(f"loop nodes must be distinct; got outlet={out_idx + 1}, inlet={in_idx + 1}")
        elif Q_loop != 0.0:
            raise ValueError(f"Q_loop = {Q_loop} W needs a positive dV_loop to reach the tank")

        # ---- Effective conduction coefficient between adjacent nodes [W/K] ---------
        k_eff = np.array([self.effective_conductivity(upper, lower) for upper, lower in itertools.pairwise(T)])
        K_eff = k_eff * self.A / self.dh

        # ---- Heater source ---------------------------------------------------------
        S = np.zeros(N)
        if heater_idx is not None:
            S[heater_idx] = heater

        # ---- Net upward flow through the face below each node but the last [W/K] ---
        flow = np.full(N - 1, G_use)  # draw: mains enters at the bottom, hot water leaves at the top
        if G_loop > 0.0 and in_idx > out_idx:
            flow[out_idx:in_idx] += G_loop
        elif G_loop > 0.0:
            flow[in_idx:out_idx] -= G_loop
        up, down = np.maximum(flow, 0.0), np.maximum(-flow, 0.0)

        # ---- Padded-N coefficients: a[i]·T'[i-1] + b[i]·T'[i] + c[i]·T'[i+1] = d[i] ----
        cap = self.C * self.V / dt  # storage coefficient of one node [W/K]
        K_up = np.r_[0.0, K_eff]  # conduction to the node above (none for the top)
        K_dn = np.r_[K_eff, 0.0]  # conduction to the node below (none for the bottom)
        a = -(K_up + np.r_[0.0, down])
        b = cap + UA + K_up + K_dn + np.r_[G_use, up] + np.r_[down, 0.0]
        c = -(K_dn + np.r_[up, 0.0])
        d = cap * T + UA * T_amb + S
        d[N - 1] += G_use * T_in  # mains water enters the bottom node

        # ---- External loop: leaves at T'_out, returns at T'_out + Q_loop / G_loop -----
        row = col = 0
        if G_loop > 0.0:
            row, col = in_idx, out_idx
            b[col] += G_loop
            d[row] += Q_loop

        # ---- Solve (tri-diagonal plus the return's coupling to the outlet node) -------
        T_next = solve_tridiagonal_with_entry(a, b, c, d, row, col, -G_loop)

        # ---- Cache on the instance only after the step succeeded -------------------
        self.T0 = T0  # Dead-state temperature
        self.G_use = G_use
        self.G_loop = G_loop
        self.k_eff = k_eff  # Effective conductivity array [W/m·K]
        self.K_eff = K_eff  # Effective conduction coefficient array [W/K]
        return T_next

    def info(self, as_dict: bool = False, precision: int = 3):
        """Print or return a summary of tank geometry and thermal properties.

        Parameters
        ----------
        as_dict : bool
            If True, return as dict; otherwise print a formatted summary.
        precision : int
            Number of significant digits for display.
        """

        H = float(self.H)
        D = float(self.D)
        N = int(self.N)
        dz = float(self.dh)
        A = float(self.A)
        V_node = float(self.V)
        V_tot = V_node * N
        C_node = float(self.C * self.V)
        C_tot = C_node * N
        K_ax = float(self.K)  # Axial conduction coefficient [W/K]
        UA_arr = np.asarray(self.UA, dtype=float)
        UA_sum = float(UA_arr.sum())
        UA_min = float(UA_arr.min()) if UA_arr.size else np.nan
        UA_max = float(UA_arr.max()) if UA_arr.size else np.nan

        out = {
            "geometry": {
                "H_m": H,
                "D_m": D,
                "area_m2": A,
                "layers_N": N,
                "dz_m": dz,
                "volume_node_m3": V_node,
                "volume_total_m3": V_tot,
            },
            "thermal": {
                "C_node_J_per_K": C_node,
                "C_total_J_per_K": C_tot,
                "K_axial_W_per_K": K_ax,
                "UA_sum_W_per_K": UA_sum,
                "UA_min_W_per_K": UA_min,
                "UA_max_W_per_K": UA_max,
            },
        }

        if as_dict:
            return out

        # pretty print
        p = precision

        def fmt(x):
            try:
                return f"{x:.{p}g}" if abs(x) >= 1 else f"{x:.{p}f}"
            except Exception:
                return str(x)

        lines = []
        lines.append("=== StratifiedTankTDMA :: Model Info ===")
        lines.append("[Geometry]")
        lines.append(f"  H = {fmt(H)} m,  D = {fmt(D)} m,  A = {fmt(A)} m²")
        lines.append(f"  N = {N} layers,  dz = {fmt(dz)} m")
        lines.append(f"  V_node = {fmt(V_node)} m³,  V_total = {fmt(V_tot)} m³")
        lines.append("[Thermal]")
        lines.append(f"  C_node = {fmt(C_node)} J/K,  C_total = {fmt(C_tot)} J/K")
        lines.append(f"  K_axial (conduction) = {fmt(K_ax)} W/K")
        lines.append(f"  UA_sum = {fmt(UA_sum)} W/K  (min {fmt(UA_min)}, max {fmt(UA_max)})")
        lines.append("[Mixing]")
        lines.append(f"  C_d_mix = {fmt(getattr(self, 'C_d_mix', None))}")
        print("\n".join(lines))
