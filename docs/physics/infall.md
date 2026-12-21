# Infall, Reincorporation, and Stripping

This page covers the gas-supply side of the model: how baryons enter the
halo, how previously ejected gas comes back, and how satellite gas is
transferred to the central. All three operations are functions of the
halo's current potential and regime classification, not the local star
formation state.

Sources:
[`src/model_infall.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/model_infall.c),
[`src/model_reincorporation.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/model_reincorporation.c)

Called from: [Per-halo physics loop](../core_build_model.md) -- steps 4-7
of the substep ordering.

## What infall represents

At each snapshot, a halo of virial mass `Mvir` "should" contain a baryonic
mass `BaryonFrac * Mvir`. If it contains less, the missing baryons fall
in over the snapshot interval. If it contains more (the halo lost mass,
or its satellites brought in baryon-rich progenitors), the excess is
removed -- first from the ejected reservoir, then from the hot/CGM
reservoir.

SAGE26 routes the infalling gas to one of two destinations depending on the
central's regime classification:

- **Regime 0 (CGM):** infall accumulates in `CGMgas` and cools through the
  Carr et al. (2023) bulk CGM recipe.
- **Regime 1 (hot halo):** infall accumulates in `HotGas` and cools through
  the classical isothermal recipe.

## `infall_recipe()` -- the per-snapshot budget

Computed once per snapshot, before the substep loop opens:

```
infalling_mass = reionization_modifier * BaryonFrac * Mvir
               - (StellarMass + ColdGas + HotGas + EjectedMass
                  + BlackHoleMass + ICS + CGMgas)
```

The function also performs the per-snapshot satellite-to-central transfers:

- **Satellite EjectedMass** is reassigned to the central (centrals own the
  full ejected reservoir of the FoF group).
- **Satellite ICS** is added to the central's ICS; the mass-weighted
  assembly history is inherited with it and the contribution is recorded
  as accretion.
- **Satellite CGMgas** is summed into the central's appropriate reservoir:
  `CGMgas` if the central is in Regime 0, `HotGas` if it is in Regime 1
  (or unconditionally `HotGas` if `CGMrecipeOn` is off).

After these transfers, the function returns the per-snapshot total
`infalling_mass` (may be negative). The substep loop in `evolve_galaxies()`
then injects `infalling_mass / effective_steps` per substep via
`add_infall_to_hot()`.

## Reionization suppression -- `do_reionization()`

For halos with virial mass close to the filtering mass at the current
redshift, photoheating from the UV background prevents some of the
universal baryon fraction from falling in. SAGE26 uses the Gnedin (2000)
prescription with the Kravtsov et al. (2004) Appendix B fitting formulae:

```
modifier = (1 + 0.26 * M_F / Mvir)^-3
```

where `M_F` is the larger of the Gnedin filtering mass and the
characteristic mass corresponding to a virial temperature of 10^4 K.
The transition redshifts are controlled by:

- `Reionization_z0` -- the redshift at which reionization begins.
- `Reionization_zr` -- the redshift by which reionization is complete.

When `ReionizationOn = 0`, the modifier is fixed at 1 (no suppression).

## `add_infall_to_hot()` -- per-substep injection

Receives `infalling_gas = infalling_mass / effective_steps` per substep
and deposits it into the central's hot reservoir. The destination depends
on regime and the sign of the infall:

| Case | Destination |
|------|-------------|
| `infalling_gas > 0`, Regime 0 | `CGMgas` (metallicity unchanged) |
| `infalling_gas > 0`, Regime 1 | `HotGas` (metallicity unchanged) |
| `infalling_gas > 0`, `CGMrecipeOn = 0` | `HotGas` |
| `infalling_gas < 0` | first drained from `EjectedMass`, remainder from `CGMgas`/`HotGas` via metal-weighted draw |

The metal-weighted draw on negative infall preserves the metallicity of
the donor reservoir so that mass and metal accounting stay consistent.

As in SAGE, the removal stops when the central's reservoirs are empty: any
remainder of the excess is dropped rather than carried forward, and cold
gas and stars are never removed. Gas a satellite loses by ram pressure
becomes hot gas, passes to the central by satellite stripping, and is then
within reach of this removal. Both are intended.

## `reincorporate_gas()` -- ejected mass returning to hot

When supernova feedback ejects gas from the halo (into `EjectedMass`),
some of it falls back over the dynamical time. SAGE26 uses a
velocity-thresholded recipe scaled by `ReIncorporationFactor`:

```
reincorporated = (Vvir / Vcrit - 1) * EjectedMass * dt / t_dyn
```

where `t_dyn = Rvir / Vvir` and `Vcrit = 354.53 km/s * ReIncorporationFactor`.
The constant is `V_SN/sqrt(2)`, the halo virial velocity at which the escape
velocity `sqrt(2)*Vvir` matches the supernova ejecta velocity
`V_SN = sqrt(eta_SN * E_SN) = 501.38 km/s` (Paper I eq. 11, which quotes it
as 501 km/s). An earlier version used `V_SN = 630 km/s`, giving `445.48`;
`ReIncorporationFactor` was `0.15` against that constant and is `0.19` against
this one, which preserves the effective threshold to better than 1%.
The function only fires when `Vvir > Vcrit`, so low-mass halos do not
recover ejected material -- this is the mechanism that lets SN feedback
permanently quench faint galaxies.

The reincorporated gas inherits the metallicity of the ejected reservoir
and is routed by regime: `CGMgas` if Regime 0, `HotGas` if Regime 1
(or always `HotGas` when `CGMrecipeOn = 0`).

## `strip_from_satellite()` -- satellite hot-gas stripping

For Type 1 satellites (those with their own dark matter subhalo) the
function transfers excess hot-phase gas from the satellite to the central.
It is called from `evolve_galaxies()` once per substep, as in the original
SAGE. The "excess" is the satellite's current baryons (stars, cold, hot and
CGM gas, ejected mass, black hole and ICS) above `BaryonFrac * Mvir_sat *
reionization_modifier`. Each call removes `1 - exp(-dt / t_strip)` of the
current excess, with `dt = dT / N` the substep length and
`t_strip = Rvir / Vvir` of the satellite. As in SAGE, a galaxy's `Rvir`
and `Vvir` are refreshed only when its `Mvir` grows, so for a satellite
losing mass they are the pair from its last growth (roughly infall), and
`t_strip = 1 / (10 H(z))` at that time rather than now. The fractions
multiply to `1 - exp(-dT / t_strip)` per snapshot for any substep count and
compose across snapshots, so the stripping depends only on elapsed time,
not on the substep count or on the snapshot spacing of the simulation.

Up to v1.0.1 each call removed `excess / N` instead. Because the excess is
recomputed every substep at fixed `Mvir_sat`, that removed
`1 - (1 - 1/N)^N` of the excess per snapshot (about 64% at the default
substep counts) whatever the length of the interval, so the stripping rate
depended on the simulation's snapshot cadence (see
[`SATELLITE_STRIPPING_FINDINGS.md`](../developer/SATELLITE_STRIPPING_FINDINGS.md)).
At Millennium's low-redshift spacing the time-based scheme strips more
slowly (roughly 20-35% of the excess per snapshot).

The gas is taken from the reservoir the satellite holds its hot-phase gas
in -- `CGMgas` for a Regime 0 satellite, `HotGas` for a Regime 1 satellite
-- and given to the central's reservoir for the central's regime. There is
no fallback between the two: a Regime 0 satellite's `HotGas` is never
stripped, and a Regime 1 satellite's `CGMgas` is never stripped. With
`CGMrecipeOn = 1` satellites keep their `CGMgas` across snapshots
(`infall_recipe()` zeroes it only when the recipe is off).

## Ram-pressure stripping of cold gas (`RamPressureStrippingOn = 1`, default)

Before the excess is stripped, a Type 1 satellite loses cold gas to ram
pressure (`ram_pressure_strip_cold_gas()`). Following Gunn & Gott (1972),
and DarkSage's `ram_pressure_stripping()`, the medium is the host
central's hot-phase gas at the satellite's physical distance `r` (no
stripping beyond `R_vir`), each reservoir in the profile its cooling
recipe assumes: `HotGas` as the isothermal `rho(r) = HotGas / (4 pi R_vir
r^2)`, and `CGMgas` as the Carr et al. (2023) `alpha = 1.4` power law
(`cgm_gas_density()`), not an isothermal sphere. A CGM-regime host thus
strips through its CGM, a hot-regime host through its `HotGas` plus any
residual CGM. `P_ram = rho v^2` with `v` the satellite's velocity relative
to the central.

The satellite's gas and disc stars are exponential discs with scale
`r_d = DiskScaleRadius`, so the restoring pressure is `P0 exp(-2 r / r_d)`
with `P0 = 2 pi G Sigma_gas,0 (Sigma_gas,0 + Sigma_*,0)`, and gas beyond
`r_s = 0.5 r_d ln(P0 / P_ram)` is removed (all of it if `P_ram >= P0`).
The truncation is kept as a ratchet (`RamPressureRadius`), so a second
call at the same pressure removes nothing and the result does not depend
on the substep count. A ratchet of 0 means the whole disc was stripped;
cold gas the satellite gains later (by cooling) is treated as a new,
untruncated disc, so it can be stripped in turn. The ratchet is reset when
the satellite becomes a central. The stripped gas joins the satellite's own
hot-phase reservoir, from which the excess stripping passes it to the
central.

With `DarkSAGEMode`:

- **Mode 1** uses the bulk exponential-disc criterion above, so the bulk
  result is identical to `DarkSAGEMode = 0`; the stripped gas is taken
  from the outermost annuli inwards, and the annulus metals, dust and
  hydrogen phases are then re-synced to the bulk reservoirs, so the annuli
  still sum to the bulk.
- **Modes 2 and 3**, whose disc radii come from the annuli, apply Gunn &
  Gott per annulus, as DarkSage's `ram_pressure_stripping()` does
  (`RamPressureOn = 1` there): an annulus is emptied where
  `rho v^2 >= 2 pi G Sigma_disc Sigma_gas`, with `Sigma_disc` counting the
  disc stars only when the gas and stellar discs are within
  `DS_THETA_THRESH_DEG` of each other; if the innermost annulus goes, all
  the gas goes; otherwise an annulus is shielded by the satellite's own hot
  gas unless the satellite's cold gas and stars outweigh that hot gas or the
  annulus lies beyond it (`<r^2> = R2_hot_av`). The annulus's own gas,
  metals and dust move, and the bulk reservoirs are reduced by the same
  amounts. A stripped annulus is empty, so the result does not depend on the
  substep count.

Type 2 satellites (orphan satellites with no remaining subhalo) have no
hot reservoir and are skipped.

## Switches and parameters

| Parameter | Effect |
|-----------|--------|
| `ReionizationOn` | 0 disables the Gnedin/Kravtsov filtering-mass modifier. |
| `Reionization_z0` | Reionization onset redshift. |
| `Reionization_zr` | Reionization completion redshift. |
| `BaryonFrac` | Universal baryon fraction f_b = Omega_b / Omega_m. |
| `ReIncorporationFactor` | Sets `Vcrit` for the reincorporation cutoff (`Vcrit = 354.53 km/s * factor`). Larger values delay reincorporation in low-mass halos. Default `0.19`. |
| `CGMrecipeOn` | Routes infall, reincorporation, and satellite CGM by regime when set. |
| `RamPressureStrippingOn` | 1 (default) adds cold-gas ram-pressure stripping of Type 1 satellites; 0 switches it off. |

See [`parameters.md`](../parameters.md) for full descriptions and defaults.

## References

- Gnedin (2000), ApJ 542, 535 -- reionization filtering mass.
- Kravtsov, Gnedin & Klypin (2004), ApJ 609, 482 -- Appendix B fitting
  formulae for the filtering mass.
- Bryan & Norman (1998), ApJ 495, 80 -- virial overdensity Delta_c(z).
- Croton et al. (2006), MNRAS 365, 11 -- original SAGE infall recipe,
  baryon budget, and velocity-thresholded reincorporation.
- Dekel & Birnboim (2006), MNRAS 368, 2 -- M_shock criterion underlying
  regime classification.
- Carr et al. (2023), ApJ 949, 21 -- bulk CGM cooling model used by the
  Regime 0 destination.
