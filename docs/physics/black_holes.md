# Black Holes and High-Redshift Quenching

This page is for anyone working on black holes or quenching in SAGE26. It
describes how black holes grow and stop cooling in the model, how well the
massive quiescent galaxies compare with observations, why too few galaxies
quench at `z > 2.5`, and which changes have already been tried.

Unless stated otherwise, the numbers come from the default model (commit
`d7438db`, `input/millennium.par`) on the mini-Millennium box (62.5 Mpc/h,
h = 0.73), measured in December 2026.

## Summary

- Nearly all black hole mass comes from cold gas, through
  `grow_black_hole()`. Radio mode adds about 1% or less in massive galaxies at
  `z > 2.6`.
- Cooling shuts off once the radio mode can heat about **a quarter** of the gas
  being supplied. At `z ~ 3` that takes a black hole of about `10^8 Msun`;
  the median in the galaxies still being fed is `10^7.4 Msun`.
- The number of quiescent galaxies above `10^10.5 Msun` matches COSMOS2020 to
  about 0.1 dex at `1 < z < 2.3`, then falls 3x short at `z = 2.75` and 5x at
  `z = 3.25`.
- The galaxies that do quench early mostly gained their black hole in one large
  disc instability, typically after the halo spin dropped and the disc shrank.
- The shortfall is therefore one of **early black hole growth**. Changing the
  gas supply alone did not fix it.
- SHARK v2.0's black holes nearly remove the shortfall, but weaken quenching at
  `z = 0`. See the last section of this page.

## How black holes grow

| Channel | Where | Gas source | Output field |
|---|---|---|---|
| Galaxy mergers | `grow_black_hole()` in [`model_mergers.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/model_mergers.c) | `ColdGas` | `QuasarModeBHaccretionMass` |
| Disc instability | `grow_black_hole()`, called from [`model_disk_instability.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/model_disk_instability.c) | `ColdGas` | `QuasarModeBHaccretionMass` (same field) |
| Radio mode | `do_AGN_heating()` in [`model_cooling_heating.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/model_cooling_heating.c) | `HotGas`, hot regime only | `RadioModeBHaccretionMass` |
| Black hole mergers | added when galaxies merge | none | none; the remainder |

Mergers and instabilities share one equation:

```text
BHaccrete = BlackHoleGrowthRate * f * ColdGas / (1 + (280 km/s / Vvir)^2)
```

Here `f` is the merger mass ratio, or the unstable fraction of the cold gas.
Points to know before changing anything:

- **There are no seeds.** `BlackHoleMass` starts at zero and grows at the first
  merger or instability.
- **Cold-gas accretion is not Eddington-limited.** Radio mode is.
- **The `Vvir` term suppresses early growth.** The factor is 0.34 at
  `Vvir = 200 km/s` and 0.11 at 100 km/s.
- **There is no steady growth channel.** A stable disc with no mergers does not
  feed its black hole from its cold gas.
- **The accretion fields cover one snapshot interval.** They reset at every
  snapshot, so a growth history needs every snapshot in the output.

[Mergers and disruption](mergers_and_disruptions.md) and
[Disk instability](disk_instability.md) describe the code step by step.

## How a black hole stops cooling

Radio mode runs only in hot-regime haloes. `r_heat` suppresses cooling by
`(1 - r_heat / r_cool)` and never shrinks (see
[Cooling and AGN heating](cooling_and_heating.md)). Each update compares the
heating with the cooling that is *left*, so the two feed back on each other.
With `F` = (gas the radio mode can hold up) / (unsuppressed supply) and
`y = r_heat / r_cool`:

```text
y_new = F / (1 - y)      settles only if y (1 - y) = F, which needs F <= 1/4
```

Above `F = 1/4` there is no settled value: `r_heat` runs up to `r_cool` and
cooling stops. Heating does not have to match the supply, only reach a quarter
of it. The runs behave this way (hot centrals, `M* > 10^10.5 Msun`):

| z | Cooling off, `F < 1/4` | Cooling off, `F >= 1/4` | Median log M_BH still fed | log M_BH needed for `F = 1/4` |
|---|---|---|---|---|
| 2.07 | 16% of 274 | 75% of 122 | 7.63 | 7.91 |
| 2.62 | 6% of 157 | 88% of 42 | 7.55 | 7.99 |
| 3.06 | 1% of 111 | 92% of 12 | 7.43 | 8.02 |
| 3.58 | 0% of 52 | 80% of 5 | 7.46 | 8.05 |

The last column scales each galaxy's black hole to reach the threshold; the
Bondi rate is proportional to black hole mass. At lower redshift many galaxies
below the threshold are also off, because `r_heat` remembers earlier heating.

![Gas supply against radio-mode heating, and black hole masses](../figures/black_hole_supply_vs_heating.png)

*Medians for hot centrals above `10^10.5 Msun`. Left: at `z ~ 3` the radio mode
could hold up about 8% of the supply. Right: quiescent galaxies have black
holes about 1 dex heavier than star-forming ones at `z ~ 3` (only 4 are
quiescent there).*

At `z >= 2` the supply is mostly cold streams, and they pass through the same
heating step. The stream rate is 2-3x the baryon fraction times the halo growth
rate, because much of the gas is blown out and falls in again. This is not a
mass conservation error: the baryons in these haloes add up to 0.97-1.00 of
`f_b Mvir`.

## Comparison with observations

Quiescent means `sSFR < 0.2 H(z)` in the model and a colour selection in the
surveys. The table gives log10(model / COSMOS2020) for `M* > 10^10.5 Msun`,
integrating the Schechter fits of Weaver et al. (2023).

| z | 0.95 | 1.30 | 1.75 | 2.25 | 2.75 | 3.25 |
|---|---|---|---|---|---|---|
| Quiescent | -0.03 | +0.04 | -0.04 | -0.10 | **-0.48** | **-0.72** |
| Star-forming | -0.10 | +0.04 | +0.17 | +0.27 | +0.16 | +0.13 |
| Quiescent galaxies in the box | 408 | 258 | 110 | 35 | 10 | 3 |

![Quiescent and star-forming number densities against COSMOS2020](../figures/quiescent_counts_vs_cosmos2020.png)

- The quiescent shortfall at `z = 2.75` is at `10^10.5-10^11 Msun`. Above
  `10^11 Msun` there is none until `z ~ 3`.
- There are too many massive star-forming galaxies, by up to 0.27 dex at
  `z ~ 2.25`.
- Surveys disagree. Above `10^11 Msun`, COSMOS2020 has 0.2-0.5 dex more
  star-forming galaxies than Muzzin et al. (2013).
- Muzzin et al. (2013) tabulate only above `10^10.78 Msun` at `z ~ 2.75` and
  `10^10.96 Msun` at `z ~ 3.5`. Do not use a `10^10.5 Msun` cut with them there.
- Counts at `z > 2.5` are small. An earlier version gave nearly the same
  density at `z ~ 3` in the full Millennium box (8.5e-6 against 8.0e-6), so box
  size is not the cause.
- Black holes at `z = 0` follow the Kormendy & Ho (2013) relation with bulge
  mass. Any change to early growth has to keep that.

## What the early quenchers have in common

Hot centrals above `10^10.5 Msun` at `z = 2.62` were traced back through
snapshots 12-29. "Stopped" means `r_heat >= 0.99 r_cool`. Each stopped galaxy
is compared with fed galaxies of similar stellar and halo mass.

| Median | Stopped (47) | Still fed, matched (84) |
|---|---|---|
| log M_BH | 8.20 | 7.63 |
| Bulge / total stellar mass | 0.30 | 0.09 |
| Share of the black hole gained in its biggest snapshot step | 72% | 54% |
| Redshift of that step | 2.8 | 2.9 |
| Halo spin across that step | 0.030 -> 0.017 | 0.037 -> 0.032 |
| Disc radius after / before | 0.64 | 1.00 |
| Cold gas that went unstable (estimate) | 21% | 5% |

![Black hole, stellar and halo growth histories, and growth channels](../figures/black_hole_growth_channels.png)

- **Disc instability drives the big step.** In 98% of the stopped galaxies the
  bulge grew more by instability than by merging during it.
- **Major mergers and radio mode are negligible**, at 2% or less of the black
  hole mass each. Black holes merged in add 4-8%.
- **The minor-merger bar is not a merger contribution.** It marks snapshot
  steps that also contained a minor merger; the model does not record the two
  separately.
- **A smaller disc is the usual trigger.** `M_crit` is proportional to the disc
  radius, and the radius follows the halo spin at once. In 60% of the stopped
  galaxies the disc shrank by more than 30% in the big step; in the rest it
  shrank by about 15%.
- **The discs were already close to unstable.** Just before the step, the disc
  mass was about 0.9 of critical in stopped galaxies and 0.7 in fed ones
  (estimated with `Vvir` in place of the code's `Vmax`).

**Not tested:** whether the spin changes are real or noise in the halo
catalogue. Radii commonly change by -30% to +65% between snapshots here, so
which galaxies quench early may partly be noise.
[Disk sizes](disk_sizes.md) covers spin resolution.

## What has been tried

None of these was adopted. Rows marked * used versions from November to
mid-December 2026, so treat their numbers as indicative.

| Change | Result |
|---|---|
| `RadioModeEfficiency` x10 * | Raises the quiescent fraction at `z = 2-3.5` to about the Muzzin et al. (2013) level (rough beyond `z ~ 2.5`, see the mass limits above), but suppresses growth: 3-10x fewer massive galaxies at `z = 3`, and too few at `z = 0` |
| `EnhancedSFEfficiency` 0.2 -> 1.0 (bursts) * | More massive galaxies at `z >= 4`; quiescent fraction at `z = 3` only 0.03 -> 0.06 |
| Both, with radio x3 * | Best so far: quiescent fraction 0.26 at `z = 2` and 0.16 at `z = 3`; costs 0.12 dex of massive galaxies at `z = 0` |
| Streams bypass the radio mode * | Star formation 0.13-0.15 dex higher at `z ~ 2` |
| Streams capped at the cosmic inflow | Fewer massive galaxies *and* fewer quiescent ones; black holes are lighter too |
| Radio mode in CGM-regime haloes | More quenching, but only through heating that is hard to justify for that gas |
| `H2DepletionMode = 3` | Black holes about 2.5x smaller, less massive quenching |
| Leroy et al. (2008) H2 recipe (`SFprescription = 8`) | Less HI, but less massive quenching |
| One halo spin kept for life | Quiescent fraction at `10^11 Msun`, `z = 0`: 0.69 -> 0.44 |

Two lessons carry over:

1. Heating and growth are coupled. Stronger heating, or less gas, also starves
   the black hole.
2. Smoothing the disc sizes removes instabilities, and with them much of the
   massive quenching.

## Open questions

1. Are the spin drops that trigger early growth physical? Compare the same
   haloes at higher resolution, or with a second halo finder.
2. Would a steady channel, fed by cold gas in a stable disc, reach `10^8 Msun`
   by `z ~ 3` without overshooting the `z = 0` relation?
3. How much do zero-mass seeds and the 280 km/s term delay early growth?
4. Can quasar-mode accretion exceed Eddington by unrealistic amounts in one
   step? The model does not check.

A new growth channel would need recalibrating against the `z = 0` stellar mass
function, the black hole-bulge relation and the star formation history.

## Repeating the measurement

Set these in a copy of `input/millennium.par`, with a new `OutputDir`:

```text
NumOutputs        18
-> 29 28 27 26 25 24 23 22 21 20 19 18 17 16 15 14 13 12
```

- Follow a galaxy between snapshots with `GalaxyIndex`.
- `BlackHoleMass` is in `1e10 Msun / h`.
- The mass gained by merging black holes is the change in `BlackHoleMass` minus
  the two accretion fields.
- `RadioModeBHaccretionMassUncapped` gives the heating the radio mode could
  supply. `RadioModeBHaccretionMass` is capped at the cooling, so it is zero
  once cooling stops.

## SHARK v2.0 black holes in SAGE26

SHARK v2.0's black hole model (Lagos et al. 2024) was tried in SAGE26 in December
2026: seeds, spin, starburst and hot-halo accretion, jets and winds. It followed
SHARK's public code, fed the black hole from the whole disc as SHARK does, and was not
recalibrated. **The code was not kept**; this section records what was learned.

- **Mode 2** is SHARK's black holes with the paper's hot-halo accretion rate.
- **Mode 3** also turns the disc's cold gas into stars in each feeding event.
- **Mode 2 + SAGE26 wind** puts SAGE26's own quasar wind in place of SHARK's.

| | `main` | Mode 2 | Mode 3 | Mode 2 + SAGE26 wind |
|---|---|---|---|---|
| Quiescent `M* > 10^10.5` against COSMOS2020, `z = 2.75` (dex) | -0.48 | -0.11 | +0.04 | -0.02 |
| Same, `z = 3.25` (dex) | -0.72 | -0.16 | -0.07 | -0.08 |
| Star-forming `M* > 10^10.5` against COSMOS2020, `z = 2.75` (dex) | +0.16 | -0.18 | -0.23 | -0.29 |
| Quiescent fraction at `10^10.75`, `z = 0` (SDSS: 0.78) | 0.65 | 0.51 | 0.55 | 0.64 |
| Quiescent fraction at `10^11.25`, `z = 0` (SDSS: 0.96) | 0.88 | 0.76 | 0.79 | 0.81 |
| Star formation rate density against Madau & Dickinson (2014), `z = 0` (dex) | +0.03 | +0.15 | +0.20 | -0.06 |
| Stellar mass function at `10^10.9`, against GAMA, `z = 0` (dex) | -0.22 | -0.33 | -0.29 | -0.52 |
| AGN at `10^46.2 erg/s` against Hopkins et al. (2007), `z = 0.1` (dex) | -0.02 | +1.11 | +0.98 | +0.94 |

![Mass functions, quiescent fractions, black holes and gas for each variant](../figures/shark_black_holes_grid.png)

![AGN and K-band luminosity functions for each variant](../figures/shark_black_holes_luminosity_functions.png)

**What gets better.** The `z ~ 3` quiescent shortfall nearly disappears, the
K-band luminosity function at `z = 2-3` fits much better, and black holes lie on the
Kormendy & Ho (2013) relation.

**What gets worse.** Too few galaxies are quiescent at `z = 0`, star formation is
too high there, and there are about 10x too many bright AGN at `z = 0.1`.

**Seeds hardly matter.** Seeds of 1e4 and 1e5 `Msun/h` give nearly the same galaxies.

**Little red dots are not reproduced.** At `z ~ 5` modes 2 and 3 have about as many
AGN above `10^44 erg/s` as Kokorev et al. (2024) count little red dots, but too few at
`z ~ 7`. None has a black hole above 3% of the stellar mass. With SAGE26's
wind about 2 do at `z ~ 5`, where about 53 are expected. Colours
cannot be tested, because the model spectra contain no AGN light.

### Why quenching weakens at low redshift

SAGE26 relies on its quasar wind in CGM-regime haloes, where no radio mode or jet
acts. SHARK's wind almost never fires there:

| CGM-regime centrals | `main` | `main`, wind off | Mode 3 |
|---|---|---|---|
| Feeding events that drive a wind, `z < 0.5` | 12-49% | none | under 1% |
| Number above `10^10.5 Msun`, `z = 0` | 114 | 192 | 202 |
| Star formation rate density, `z = 0` (Msun/yr/Mpc^3) | 0.0066 | 0.0097 | 0.0103 |

Switching off the wind in `main` (`QuasarModeEfficiency = 0`) gives nearly the same
excess as SHARK, so the missing wind is the main cause. Lagos et al. (2024) also
find that their wind makes almost no difference to massive quiescent galaxies at
`z < 4`; SHARK quenches through its jets.

![How often each wind fires and what it removes](../figures/black_hole_winds_sage26_vs_shark.png)

*"SHARK 3" is mode 3.*

### Why SAGE26's wind cannot simply be added back

SAGE26's wind is all or nothing: above an energy threshold it ejects all the cold
gas. SHARK's accretion and the energy needed to eject the gas both scale roughly as
`Vvir^2`, so every event carries about 5x the energy needed, whatever the halo. Every
event fires, and the number of galaxies above `10^10.5 Msun` at `z = 0` falls from 862 to 554.
Lowering `QuasarModeEfficiency` does not tune this: little changes until about a
fifth of the present value, where the wind stops almost everywhere.

### What other models do

| Model | Approach | Relevance |
|---|---|---|
| GAEA (Fontanot et al. 2020; De Lucia et al. 2024) | Wind removes 320x the accreted mass (486x in the 2024 version) from the cold gas into the hot halo | A partial wind, run on the Millennium simulation. Quenched fractions match to `z ~ 3-4`. The 2020 version made too many passive galaxies below `10^10 Msun` |
| Somerville et al. (2008) | Momentum-driven wind: `0.5 * efficiency * c / V_esc` times the accretion | Also partial, calibrated on merger simulations |
| Bower et al. (2017, EAGLE) | Supernova outflows starve the black hole below about `10^12 Msun`; above it they stall and it grows quickly | Suggests that feeding in CGM-regime haloes may be too easy, which could contribute to the bright AGN excess |
| Davies et al. (2020, EAGLE and IllustrisTNG) | Expelling the halo's cooling gas is a crucial step in quenching centrals | Emptying only the disc may not last |

Estimated share of the cold gas one SHARK feeding event would remove, for a radiative
efficiency of 0.1 and `V_esc` between 1 and 2 `Vvir`:

| `Vvir` (km/s) | SAGE26 | GAEA (320) | Somerville et al. (2008) |
|---|---|---|---|
| 100 | all | 19% | 4-9% |
| 150 | all | 39% | 6-12% |
| 200 | all | 64% | 8-15% |

**None of these has been run in SAGE26.** GAEA's wind is the simplest to try, but its
320 was set for GAEA's own black hole feeding and may not suit SHARK's.

### Where this leaves it

SHARK's black holes fix much of the `z ~ 3` problem and create a new one at `z = 0`.
No single piece from another model is known to fix both. Going further means either
**more Frankensteining** (for example SHARK's black holes and jets, GAEA's wind, and
weaker feeding in CGM-regime haloes, all recalibrated together) or **something
completely new**, built for SAGE26's two halo regimes.

## References

- Bondi (1952), MNRAS 112, 195 -- radio-mode accretion rate.
- Bower et al. (2017), MNRAS 465, 32 ([arXiv:1607.07445](https://arxiv.org/abs/1607.07445)) -- black hole growth and stalled outflows.
- Croton et al. (2006), MNRAS 365, 11 -- quasar and radio modes.
- Croton et al. (2016), ApJS 222, 22 -- SAGE, including the `r_heat` ratchet.
- Davies et al. (2020) ([arXiv:1908.11380](https://arxiv.org/abs/1908.11380)) -- expelling halo gas and quenching.
- De Lucia et al. (2024), A&A ([arXiv:2401.06211](https://arxiv.org/abs/2401.06211)) -- quenching in GAEA.
- Dekel & Birnboim (2006), MNRAS 368, 2 -- cold streams in hot haloes.
- Dekel et al. (2009), Nature 457, 451 -- cosmic inflow rate.
- Fontanot et al. (2020), MNRAS 496, 3943 ([arXiv:2002.10576](https://arxiv.org/abs/2002.10576)) -- AGN and winds in GAEA.
- Hopkins et al. (2007), ApJ 654, 731 -- AGN luminosity function.
- Kokorev et al. (2024), ApJ 968, 38 -- little red dots.
- Kormendy & Ho (2013), ARA&A 51, 511 -- black hole-bulge relation.
- Lagos et al. (2024), MNRAS 531, 3551 ([arXiv:2309.02310](https://arxiv.org/abs/2309.02310)) -- SHARK v2.0.
- Leroy et al. (2008), AJ 136, 2782 -- H2 fraction from pressure.
- Madau & Dickinson (2014), ARA&A 52, 415 -- star formation history.
- Muzzin et al. (2013), ApJ 777, 18 -- quiescent and star-forming mass functions.
- Somerville et al. (2008), MNRAS 391, 481 ([arXiv:0808.1227](https://arxiv.org/abs/0808.1227)) -- momentum-driven AGN winds.
- Weaver et al. (2023), A&A 677, A184 ([arXiv:2212.02512](https://arxiv.org/abs/2212.02512)) -- COSMOS2020 mass functions.
