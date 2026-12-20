Solar Thermal Collector (STC)
=============================

Solar Thermal Collectors (STCs) capture solar irradiance as heat. The scenario
models use TMHP's ``SolarThermalCollector``: a glazed collector described by the
quasi-steady efficiency of ISO 9806 (EN 12975), placed on a site and a clock so
that the sun position of every step is known.

Weather Inputs and the Sun Position
-----------------------------------

The dynamic models take two irradiance schedules: the **direct-normal**
irradiance :math:`I_\text{DN}` (``I_DN_schedule``) and the **diffuse-horizontal**
irradiance :math:`I_\text{dH}` (``I_dH_schedule``). The collector transposes them
onto its own plane itself, so the schedules are not plane-of-array values.

The sun position needs the place and the time of every step. Both are required
inputs of the models, with no default:

* ``site``: ``enex_analysis.solar_site.Site(latitude, longitude, utc_offset_h)``,
* ``start_time``: the local standard time of simulation second 0. It must be
  local standard midnight (00:00:00 at ``utc_offset_h``), because every
  schedule and operating window counts the hour of day from second 0 as local
  midnight (``t % 86400``, as in TMHP) while the sun is placed from
  ``start_time``; any other time of day raises a ``ValueError``. A
  timezone-aware value is converted to the site's standard time first, so
  daylight saving time does not move it. A ``numpy.datetime64`` of any
  unit is read exactly, a multiplied one such as ``15m`` included, although
  pandas rejects a multiplied unit (in the finest resolution that keeps it
  exact, so ``2262-04-12`` in ``1000ns`` is read in microseconds). Leave the collector at TMHP's default
  clock: TMHP reads a device's own ``start_time`` with pandas when it is
  built, so a multiplied unit there is TMHP's error. A string is read with
  the package's own grammar in these forms
  (``enex_analysis.solar_site.START_TIME_FORMS``):

  - date: ``YYYY-MM-DD``, ``YYYYMMDD``, ``YYYY/MM/DD``, ``YYYY.MM.DD``,
    ``D.M.YYYY`` (a day and month of one or two digits), ``21 Jun 2026``,
    ``21-Jun-2026`` or ``June 21, 2026``,
    with a four-digit year, English month names (full or three-letter, any
    case), an optional ordinal day (``21st``) and an optional leading
    weekday, which must fit the date; ``YYYY`` or ``YYYY-MM`` alone is the
    first day;
  - time (optional, before or after the date, joined by a space or a comma
    and a space; none is 00:00): a 24-hour ``HH:MM[:SS[.f]]`` or
    ``HHMM[SS[.f]]``, whose fraction ``f`` has 1 to 9 digits after ``.`` or
    ``,``, or a 12-hour ``h[:MM[:SS]] AM``/``PM``; ``T`` joins only an ISO
    date (``YYYY-MM-DD`` or ``YYYYMMDD``) to a 24-hour time;
  - zone (optional, right after the time): ``Z``, ``UTC`` or ``GMT``, any
    case, or a signed offset ``±HH:MM``, ``±HHMM`` or ``±HH``.

  Any other string raises a ``ValueError`` that shows it and lists the
  forms. It adds a reason only where the reason is certain: an empty string;
  a string in a form whose fields do not hold (a date not in the calendar;
  an hour out of 0–23, or 1–12 on a 12-hour clock, a minute or a second out
  of 0–59, each named; more than nine fraction digits; an offset hour out of
  0–23 or minute out of 0–59; a weekday or ordinal suffix that does not fit
  the date; nanoseconds outside 1677–2262); or a whole string of one of four
  common mistakes, each a form with one part changed: a slashed date that is
  not year first (``06/21/2026``, perhaps with a time and zone), a time
  written with colons or AM/PM and no date (``"00:00"``), a date and a zone
  with no time (``"2026-06-21 -03:00"``) and a date and time whose zone is
  ``Z``, ``UTC`` or ``GMT`` followed by an offset (``"2026-06-21 00:00
  UTC+03:00"``, whose sign is ambiguous). Any other rejected string gets
  only the list of forms.

At each step the collector places the sun at the midpoints of equal sub-samples
across the step, :math:`n = \min(12, \lceil \Delta t / 600\,\text{s} \rceil)` of
them (TMHP's cap): at most 10 minutes apart for steps up to 2 hours, and 12
positions for longer steps (120 minutes apart for a 24-hour step). It transposes the beam, sky-diffuse and ground-reflected
irradiance onto its tilt (``stc_tilt``) and azimuth (``stc_azimuth``, 180° =
south) with the Perez sky model, and averages over the sunlit sub-samples. The
irradiance of a step is a measured interval mean, so this is done once over the
whole step: when a schedule splits the step into pieces, every piece uses the
step's plane irradiance. A direct-normal irradiance above 1 W/m² while the sun
is below the horizon for the whole step contradicts the site or the clock: the
beam is dropped, and the run reports it once with a ``BeamBelowHorizonWarning``
that counts those steps (each once, however many pieces it has) and gives the
start of the first.

If the weather gives only the global horizontal irradiance (GHI), split it
first. ``enex_analysis.tmhp.weather.decompose_ghi_to_poa`` applies a
decomposition model (Erbs by default) and returns the columns ``dni`` and
``dhi``, which are the ``I_DN_schedule`` and ``I_dH_schedule`` inputs. Its time
zone must match the ``site`` of the model.

Collector Efficiency (ISO 9806)
-------------------------------

On the mean fluid temperature :math:`T_m = (T_\text{in} + T_\text{out})/2` the
useful heat is

.. math::

   Q_u = A \left[\eta_0 \left(K_b G_b + K_d G_d\right)
         - a_1 (T_m - T_0) - a_2 (T_m - T_0)\,\lvert T_m - T_0 \rvert\right]
       = \dot m c_w (T_\text{out} - T_\text{in})

where :math:`A` is the collector area ``A_stc``, :math:`\eta_0` the zero-loss
efficiency ``eta0_stc``, :math:`a_1` and :math:`a_2` the heat-loss coefficients
``a1_stc`` and ``a2_stc``, and :math:`T_0` the outdoor temperature.
:math:`G_b` and :math:`G_d` are the beam and diffuse (sky plus ground)
irradiance on the collector plane. :math:`K_b = 1 - b_0 (1/\cos\theta - 1)` is
the ASHRAE incidence-angle modifier of the beam at incidence angle
:math:`\theta` (``b0_stc``), and :math:`K_d` the diffuse one (from :math:`b_0`,
or ``K_d_stc`` when given). The absolute value keeps the loss odd in
:math:`T_m - T_0`. The equation is solved in closed form for
:math:`T_\text{out}`.

The absorbed heat :math:`Q_\text{sol,stc} = A \eta_0 (K_b G_b + K_d G_d)` and
the loss :math:`Q_\text{l,stc}` close the collector balance exactly:
:math:`Q_\text{sol,stc} = \dot m c_w (T_\text{out} - T_\text{in}) + Q_\text{l,stc}`.
With no flow, all absorbed heat is lost and the absorber settles at the
**stagnation temperature** :math:`T_\text{stag}`, the root of the same loss
law; the result column ``T_stc_stag [°C]`` reports it.

In the tank loop the pump circulates the loop flow ``dV_stc_w``, or the ISO
test flow 0.02 kg/(s·m²) × :math:`A` when ``dV_stc_w`` is ``None``, and draws
``E_stc_pump`` while it runs. Its power is added to the water leaving the
collector. The mains-preheat collector has no pump (see below).

Exergy of the Absorbed Radiation
--------------------------------

The radiation entropy of the incident beam and diffuse parts is carried in
proportion to the absorbed share,
:math:`S_\text{sol,stc} = Q_\text{sol,stc}\, s_\text{in} / G_T` with
:math:`s_\text{in} = k_D G_b^{0.9} + k_d G_d^{0.9}` and the total plane
irradiance :math:`G_T`, and the exergy of the absorbed radiation is
:math:`X_\text{sol,stc} = Q_\text{sol,stc} - T_0 S_\text{sol,stc}`.

System Configurations and Protections
-------------------------------------

The heat goes either to the storage tank (``stc_mode="tank_circuit"``, the tank
water circulates through the collector) or to the makeup water
(``stc_mode="mains_preheat"``, the collector warms the mains before it enters
the tank).

The mains-preheat collector follows TMHP's ``STCPreheat``. It sits in the
makeup line and carries the makeup flow itself: the implicit tank solve
evaluates its outlet at the makeup flow of every tank temperature it tries.
The mains pressure drives the water, so there is no pump power or pump heat
(``E_stc_pump [W]`` is 0 and nothing enters ``E_tot`` or ``X_tot``), and
``dV_stc_w`` and ``E_stc_pump`` must stay at their defaults. The collector is
put in line for a piece when its window is open, the plane irradiance is
positive, it is not freeze-protected, and at the makeup flow that the
start-of-piece tank temperature implies its outlet is warmer than the mains
and below ``T_stc_tank_max``. Without an explicit operating window the window
follows TMHP's ``SolarThermalCollector.is_preheat_on``: the collector's own hours as
the ordered half-open interval ``preheat_start_hour <= hour < preheat_end_hour``,
which does not run over midnight (an 18–06 h pair is never open, as in TMHP's
``STCPreheat``). As in every enex schedule, each window edge is rounded
separately to the nearest microsecond (``round(3600 * hour, 6)`` s, so that clock
times such as 7.0833… h fall on their second); a rounded edge :math:`t`
splits the step :math:`[t_0, t_1)` only when, compared in float arithmetic,
:math:`t_0 + 10^{-6} < t < t_1 - 10^{-6}` s (``BREAKPOINT_TOL_S``) and
:math:`t` exceeds the previous kept edge by more than :math:`10^{-6}` s; each
piece then takes the window's value at its midpoint. For the implicit window
enex thus compares each piece midpoint in seconds with the rounded edges of the
Python-float hours of the collector as placed at the model's site and clock
(the placement a run reads alone: a later check of the adapter changes its
checked copy, not these hours, until the adapter is placed again; before any
placement, those of the checked copy), while TMHP's
``is_preheat_on`` compares the midpoint in hours with the hours as stored on
the device. The two can differ, in either direction, for a midpoint at an edge
or within its rounding (with a 55 µs opening and 2 µs steps the 54–56 µs
piece's midpoint lies just below 55 µs, so the piece is off, but divides by
3600 to exactly the opening hour), and more widely when the device's hours are
NumPy scalars of lower precision. The rounding
and the float comparisons decide windows near a microsecond: an opening at
0.4 µs rounds to midnight and turns a 0.6 µs step on, although
``is_preheat_on`` at its 0.3 µs midpoint is off, while one at 0.8 µs rounds to 1 µs and
leaves that step off; in a 60 s step a window from 0 to 1 µs is not seen (its
closing edge lies exactly 1 µs from the step start), while 0 to 2 µs is on for
2 µs; a window from 2.0000001 to 2.0000009 s rounds to 2.0–2.000001 s, whose
float difference exceeds 1 µs, and is on for 1.00000000014 µs, while the same
window at 1.0000001 to 1.0000009 s rounds to 1.0–1.000001 s, whose difference
(9.9999999992e-7 s) does not, so its closing edge is dropped and the step stays
off. An explicit window (``stc_schedule``, ``preheat_schedule`` or
an adapter's ``schedule``) is a daily window like every enex schedule: one
whose start is after its end runs over midnight. A window that covers part of
a step splits it at its edges. Inside the piece the share in line is

.. math::

   s = \min\bigl(r(T_\text{out}, T_\text{tank,max}),\; r(T_\text{out}, T_\text{boil})\bigr),
   \qquad r(T, T_\text{lim}) = \operatorname{clip}\!\left(\frac{T_\text{lim} + 0.05\,\text{K} - T}{0.05\,\text{K}}, 0, 1\right)

and the makeup enters the tank at
:math:`T_\text{mains} + s \max(0, T_\text{out} - T_\text{mains})`; the column
``stc_duty [-]`` reports :math:`s` (in the tank loop it is the share of the
piece the pump runs). Mixing the bypassed mains with the collector outlet
destroys exergy, which ``Xc_stc`` carries.

The tank loop follows TMHP's ``_tank_loop_heat``. The pump draws tank water at
the end-of-piece tank temperature :math:`T` and returns it after the collector
and the pump, so with the loop gain :math:`g(T) = G\,(T_\text{out} - T)` on the
collector outlet :math:`T_\text{out}` (before the pump) the heat into the tank is

.. math::

   Q(T) = \begin{cases} 0, & g(T) \le 0,\\
   f\,\bigl(g(T) + E_\text{pump}\bigr), & g(T) > 0,\end{cases}
   \qquad f = \min\bigl(r(T, T_\text{tank,max}),\; r(T_\text{pump,out}, T_\text{boil})\bigr),

where the boiling ramp, as in TMHP, applies to the warmer post-pump outlet
:math:`T_\text{pump,out} = T_\text{out} + E_\text{pump} / G` (``T_stc_pump_w_out``)
and :math:`G = \rho c\,\dot V_\text{loop}`,

and the pump electricity is :math:`f\,E_\text{pump}` (0 when the gain is not
positive). The pump is still running at the end of the piece only when
:math:`f = 1`.

**The one departure from TMHP.** Both TMHP and enex solve the tank balance
implicitly (backward Euler) for the end-of-piece temperature and evaluate
:math:`Q` at every trial temperature (TMHP's ``STCTankLoop._build_residual_fn``).
The storage-limit and boiling ramps are continuous in :math:`T`, so a step that
ends on them has a root, which enex refines to the resolution of float64 when
Brent's 1e-9 K stopping distance leaves more energy residual than the
tolerance (a steep ramp on a small tank over a long step). The pump heat is
not continuous: at the zero-gain temperature :math:`T^*` (where the collector
outlet equals the tank) the heat drops from :math:`f\,E_\text{pump}` to zero,
because the pump's heat stops together with the collector's. When the step
would end on that drop the balance has no root: run throughout, the loop
would carry the tank past :math:`T^*`, where it is stopped; stopped
throughout, the tank would end below :math:`T^*`, where it runs. TMHP's
``root_scalar`` (Brent) converges to :math:`T^*` and accepts it with the jump's
residual left (for a 2 L tank with a 1 W pump over 2 hours, 40.5 °C with
−1,538 J). enex closes it instead: only when the refined bracket has closed to
two adjacent temperatures with the balance beyond the energy tolerance on both
sides, the loop's own heat and pump power are exactly zero above and its heat
positive below, and the jump goes away with the loop held off (so it is the
loop's and not another device's), the piece is held at :math:`T^*` and runs
the share

.. math::

   d = \frac{R_\text{off}(T^*)}{\Delta t\,Q_\text{on}(T^*)} \in (0, 1)

of its running side, where :math:`R_\text{off}` is the balance with the loop
off and :math:`Q_\text{on} = f\,\bigl(g(T^*) + E_\text{pump}\bigr)` (with
:math:`g(T^*) = 0` to float64 resolution) is the running heat there. This is
the Filippov sliding solution: heat, pump electricity, ``stc_duty`` (:math:`d\,f`)
and the loop's flow, heat and exergy columns all take the same share, so
``Q_sub_stc`` equals ``Q_stc_pump_w_out − Q_stc_w_in`` as on every other piece;
the balance closes within the same tolerance, and the next piece starts with
the pump stopped (:math:`d < 1`). Away from the drop enex and TMHP give the
same heat at the same tank temperature.

**The float64 resolution limit.** The energy tolerance of a step is
:math:`10^{-9}\,C\,T_\text{start} + 10^{-6}` J, and refinement can place the end
temperature no finer than one float64 step :math:`\operatorname{ulp}(T)`
(5.7e-14 K near 300 K). The ratio
:math:`\Delta t\,|\mathrm{d}Q/\mathrm{d}T|\,\operatorname{ulp}(T)` to the tolerance
estimates how much the balance changes across one such step (the
heat-capacity term :math:`C\,\operatorname{ulp}(T)` is about 2e-7 of the
tolerance). On a ramp the heat is the duty :math:`f` times the unthrottled
heat :math:`Q_\text{un}`, so
:math:`\mathrm{d}Q/\mathrm{d}T = f\,\mathrm{d}Q_\text{un}/\mathrm{d}T + Q_\text{un}\,\mathrm{d}f/\mathrm{d}T`,
with :math:`\mathrm{d}f/\mathrm{d}T = -1/0.05\,\text{K}` on the storage ramp (on
the boiling ramp, times the slope of the post-pump outlet); the ratio grows
with the collector area and the step length over the tank's heat capacity.
Measured at the solved temperature at 800 W/m²: 8 m² on 20 L over one hour
gives 6.8e-4, a default 2 m² collector on 200 L ending on its 85 °C ramp
9.3e-6, and 32 m² on 2 L over 6 hours 0.16. The ratio is a conditioning
estimate, not a guarantee: rounding inside a device's heat can move the
computed balance by more than the derivative suggests. On a boiling ramp of
132 m² on 2 L over one 24-hour step (96 °C start, 98 °C storage and 100 °C
boiling limits) the ratio is 0.97, but the rounded post-pump outlet moves by
−1, +3 and −1 ulps over four neighbouring tank temperatures and the computed
balance changes by 3.13 times the tolerance across the middle step, so the
two temperatures that close the bisection bracket both miss it. The
acceptance test is therefore the computed residual: before it reports a
closed bracket, the solver evaluates the 16 float64 temperatures stepping
outward from each end (within 1e-7 K of Brent's end point) and accepts the
in-tolerance one with the smallest residual (that case ends one ulp above
the bracket, +7.1e-4 J against 3.09e-3 J). 128 m² on 2 L over one 24-hour
step at the 39 °C storage limit (ratio 2.59) has no such neighbour: the two
adjacent temperatures leave −3.54e-3 J and +3.21e-3 J against a tolerance of
2.61e-3 J, and the residual grows outward from them. There, and wherever a
heat term jumps at a temperature without the collector's sliding share
applying (another device switching), the run stops with a ``RuntimeError``
that names the two adjacent temperatures, their residuals and the change
between them against the tolerance, and says that no scanned neighbour meets
it. The tolerance is not loosened for it; a shorter step or a tank sized for
the collector solves.

The collector's control and protection fields act in both:

* **Differential controller** (``dT_stc_on`` 6 K, ``dT_stc_off`` 2 K, tank loop
  only): a stopped pump starts when the idle collector is ``dT_stc_on`` above
  the tank and the outlet would stay ``dT_stc_off`` above it; a running pump
  runs on while its outlet stays ``dT_stc_off`` above the tank.
* **Storage limit** (``T_stc_tank_max`` 85 °C): the tank loop stops at the limit
  within the step and restarts once the tank is 2 K below it; the preheat
  collector is not put in line when its outlet would pass it and is bypassed
  for the rest of the piece once it does (:math:`s < 1`).
* **Boiling** (``T_stc_boil`` 100 °C): no start, and a running loop stops, when
  the outlet would pass it.
* **Freezing** (``T_stc_freeze`` 4 °C): no flow while the idle collector is
  below it (drain-back).
* **Stagnation lockout** (``T_stc_lockout`` 130 °C, tank loop only): a collector
  held off while it stagnates at or above the lockout stays off until it has
  cooled 10 K below it.

Setting a protection to ``None`` (freezing, lockout) turns it off. The result
columns ``stc_active``, ``stc_limit_hold``, ``stc_boil_protected``,
``stc_freeze_protected`` and ``stc_stagnation_lockout`` report which one acted
in each step. In both placements ``stc_limit_hold`` and ``stc_boil_protected``
are true in a piece where that protection held the collector off from the
start or stopped it within the piece (its share of the piece below 1).
