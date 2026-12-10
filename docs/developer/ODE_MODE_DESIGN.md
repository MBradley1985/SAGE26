# ODEModeOn: coupled ODE integration of the baryon cycle

**Status:** design, branch `exp-ode-solver`. Not part of the frozen v1.0.0 model.

## 1. Why

SAGE26 advances each snapshot interval in substeps. In each substep every
process (infall, reincorporation, stripping, cooling, AGN heating, star
formation, feedback) computes a rate from the current state, multiplies it by
the substep length, and moves the mass before the next process runs
(operator splitting with forward-Euler updates). The answer therefore depends
on the number of substeps.

Measured on mini-Millennium (`SubstepResolution` 0.1 to 8, i.e. at least 1 to
80 substeps per snapshot), relative to the finest run, z = 0 box totals:

| Quantity | res 0.1 | res 0.5 | res 1 (default) | res 2 | res 4 |
|---|---|---|---|---|---|
| Stellar mass | +119% | +32% | +16% | +7.5% | +2.3% |
| Bulge mass | -- | +42% | +21% | +8% | +2% |
| Intracluster stars | +83% | +27% | +13% | +6% | +2% |
| Hot gas | -23% | -6% | -3% | -1.5% | -0.5% |
| Black hole mass | -23% | -6% | -2% | 0% | +1% |

The low-mass stellar mass function is converged; the excess sits above
10^10.5 Msun. `ODEModeOn = 1` replaces the substep loop's continuous processes
with one coupled ODE system solved by an adaptive integrator.

## 2. Precedent: SHARK

Lagos et al. (2018, MNRAS, arXiv:1807.11180) Sec. 4.4.13: "We solve these
equations numerically using the Runge-Kutta Cash-Karp with adaptive stepsizes
of the C++ GSL library", with a user-set precision (Table 2: default 0.05,
range 1e-3 to 0.1). Their eqs. 53-63 evolve stars, cold gas, cold halo gas,
hot gas, ejected gas and the metals in each.

From the SHARK source (`~/Documents/PhD/shark`, commit 135b27b):

- `src/ode_solver.cpp:57` -- `gsl_odeiv2_driver_alloc_y_new(..., gsl_odeiv2_step_rkck, 42, 0, precision)`,
  i.e. absolute error 0, relative error = precision.
- `include/physical_model.h:119` -- the cooling rate is computed once per
  call, outside the ODE, and held constant through the solve.
- `src/shark_runner.cpp:349-366` -- mergers, then disc instabilities, then the
  ODE solve, once per snapshot interval. No substeps.
- Reincorporation and black-hole growth are outside the ODE.

`ODEModeOn` goes further than SHARK: cooling, AGN radio accretion and
reincorporation are inside the ODE (user decision, 2026-12-10).

## 3. Decisions (user, 2026-12-10)

| Item | Decision |
|---|---|
| Integrator | GSL `odeiv2`, Cash-Karp RK(4,5) stepper, as SHARK |
| ODE scope | full gas cycle: infall, stripping, reincorporation, hot and CGM cooling, AGN radio accretion and heating, SF, feedback, recycling, metals |
| Coupling | central and all satellites of a halo in one system |
| Discrete events | mergers, disruption, disc instability once per snapshot, before the solve (SHARK order) |
| `r_heat` | fixed during a solve; updated after it, `r_heat = max(r_heat, (heat / cool) * r_cool)` |
| Satellite stripping | excess computed once per snapshot, removed at a constant rate over the interval |
| Convergence test | `SubstepResolution` = number of back-to-back solves per snapshot (events still once). Pass: 1 vs 8 solves within 1%, and tolerance 1e-3 vs 1e-6 within 1% |

## 4. Per-snapshot sequence with ODEModeOn = 1

Inside `evolve_galaxies()`, replacing the substep loop:

1. As now: set `dT`, regimes (`determine_and_store_regime`), infall budget
   (`infall_recipe`), FFB regime.
2. **Events** (once): decrement `MergTime` by `dT`; resolve disruption and
   mergers (existing `disrupt_satellite_to_ICS`, `deal_with_galaxy_merger`);
   then `check_disk_instability` on every surviving galaxy.
3. **Budgets** (once): infall rate `infallingGas / dT`; each satellite's
   stripping rate `max(0, satBaryons - f_reion f_b Mvir) / dT`, using the
   same excess as `strip_from_satellite` (`src/model_infall.c:267-273`)
   without the `/ nsteps`.
4. **Solves**: K = number of solves (from `SubstepResolution`). For each:
   pack the state of every non-merged galaxy, hold `r_heat` and all halo
   properties fixed, integrate over `dT / K`, unpack, update `r_heat`.
5. As now: rates to output units, galaxy bookkeeping.

## 5. State vector (per galaxy)

Masses: `ColdGas, StellarMass, HotGas, CGMgas, EjectedMass, BlackHoleMass`.
Metals: `MetalsColdGas, MetalsStellarMass, MetalsHotGas, MetalsCGMgas, MetalsEjectedMass`.
Accumulators (integrated rates, for output only): stars formed (SFR),
reheated mass (OutflowRate), radio-mode accreted mass, cooling energy,
heating energy.

Fixed during a solve: `Mvir, Rvir, Vvir, Vmax, DiskScaleRadius, BulgeMass,
Regime, FFBRegime, r_heat, SnapNum` (redshift).

## 6. Right-hand side, term by term

Every term is the rate form of the existing v1.0.0 code (rate = what the code
multiplies by `dt`). Sources are the references already given in that code;
each must be re-checked against the paper before its implementation commit.

| Term | v1.0.0 code | Reference in code | Checked |
|---|---|---|---|
| Infall | `add_infall_to_hot` | Gnedin (2000), Kravtsov+04 | no |
| Reincorporation `(V/Vcrit - 1) M_ej / t_dyn` | `model_reincorporation.c:50` | Croton+16 | no |
| Stripping excess | `model_infall.c:272` | Croton+06/16 | no |
| Hot cooling, cold streams | `model_cooling_heating.c:146-332` | White & Frenk 91, Croton+06/16, Dekel & Birnboim 06 | no |
| CGM cooling `M_CGM / (t_cool + t_ff)` | `model_cooling_heating.c:334-406` | Carr+23 | no |
| r_heat suppression `(1 - r_heat/r_cool)` | `model_cooling_heating.c:119` | Croton+16 eqs. 18-20 | **yes** (Sec. 7 read 2026-12-10) |
| Bondi radio accretion, Eddington cap | `model_cooling_heating.c:708-762` | Bondi 52, Croton+16, Rybicki & Lightman 79 | no |
| SF, BR06 H2 | `model_starformation_and_feedback.c:196-256` | Blitz & Rosolowsky 06 | no |
| FIRE reheating | `:759-793` | Muratov+15 | no |
| Energy-based ejection | `:808-923` | Hirschmann+16 | no |
| FFB SF | `:1826-1965` | Li+24 | no |
| Recycling, yield | `update_from_star_formation`, `:1617-1637` | Croton+06 (IRA) | no |
| ODE method | -- | Lagos+18 Sec. 4.4.13; GSL ref. manual "Stepping Functions" | **yes** |
| Cash-Karp RK(4,5) | -- | Cash & Karp (1990) | no |

## 7. Scope limits for the first version

`ODEModeOn = 1` aborts at start-up unless `DarkSAGEMode = 0` and
`DustySAGEMode = 0`, and the recipes match the supported set in Sec. 9.

## 8. Tests (written first, must fail before the code exists)

Unit (`tests/test_ode_mode.c`):

1. Mass conservation: sum of all mass derivatives equals the infall rate.
2. Metal conservation: same for metals, plus yield.
3. Pure reincorporation: matches `M_ej(0) exp(-t / tau)` analytically.
4. Pure CGM cooling: matches the analytic solution of `dM/dt = -M^2 / (a + b M)`.
5. Croton+06 SF with constant `t_dyn`: matches the analytic exponential.
6. Positivity under extreme feedback: no reservoir goes negative.
7. Solver tolerance: halving the tolerance moves the answer by less than it.

Integration:

8. `ODEModeOn = 0` is bit-identical to the v1.0.0 regression baseline.
9. Convergence: 1 vs 8 solves per snapshot, and tolerance 1e-3 vs 1e-6, within 1%.

## 9. Answered design questions (user, 2026-12-10)

| Question | Answer |
|---|---|
| Negative infall (halo lost mass) | Removed once at the start of the snapshot with the existing `add_infall_to_hot`, before the solve |
| SN ejection when the hot / CGM reservoir is empty | Hard switch: once the reservoir is empty, ejection rate = min(requested, inflow into that reservoir) |
| New metals when `ColdGas <= 1e-8` | Keep the v1.0.0 step: all new metals go to the hot reservoir |
| Recipes supported | `SFprescription 1`, `AGNrecipeOn 2`, `SupernovaRecipeOn 1`, `FIREmodeOn 1`, FFB path. Anything else aborts at start-up |
