# Radially resolved discs and dust (DarkSAGEMode, DustySAGEMode)

Two optional layers of detail on top of the SAGE26 recipes. Both are off by
default (`DarkSAGEMode = 0`, `DustySAGEMode = 0`), and with both off the output
is identical to SAGE26. They work alone or together, and with every other
SAGE26 option. The parameters are in [Parameters](../parameters.md) and the
outputs in [Outputs](../outputs.md).

## DarkSAGEMode: discs in annuli of specific angular momentum

Follows DarkSage (Stevens, Croton & Mutch 2016; Stevens et al. 2024;
source `~/Documents/DarkSage/code`). Code: `src/model_darksage_disc.c`,
`model_darksage_sf.c`, `model_darksage_instability.c`,
`model_darksage_mergers.c`, and `darksage_deposit_cooling()` in
`model_cooling_heating.c`.

**Structure.** Each galaxy's gas and stellar disc is held in 30 annuli with
fixed specific angular momentum edges, j_0 = 0 and
j_i = 1 kpc/h km/s x 1.4^(i-1). Every snapshot, and every substep after the
first, `update_disc_radii()` maps the edges to radii through the galaxy's
rotation curve (NFW halo, beta-profile hot gas, Hernquist bulges and
intrahalo stars, the discs themselves, and the rotational support of the
disc). The annulus radii, potentials and circular velocities are refreshed
again at the end of each snapshot, so the written radii follow the final
masses, as in DarkSage.

**Angular momentum.** Cooling gas joins the annuli with an exponential
j-profile, j exp(-j/j_s); the gas-disc axis is the angular-momentum-weighted
mean of the hot gas and the existing disc, and a tilted disc is projected
onto the new axis. Counter-rotating gas collides and loses angular momentum.
The gas disc precesses towards the stellar disc. New stars join the stellar
disc by j. In minor mergers the satellite's gas joins the annuli its orbital
j reaches; in major mergers both discs are rebuilt from segments of each
annulus in the centre-of-momentum frame.

**Physics.** SAGE26 keeps deciding how much gas cools, forms stars, is
reheated, becomes unstable, feeds the black hole or bursts.
- Mode 1 shares those bulk masses over the annuli: star formation and H2 by
  the same law evaluated per annulus, the instability's gas and stars from
  the annuli the Toomre Q marks unstable. Annuli still unstable after that
  then pass 66% of their unstable gas, and 1 - 0.34 c_s / sigma of their
  unstable stars, to the neighbouring annuli, from the outside in, with the
  disc's angular momentum kept (DarkSage, `DiskInstabilityOn` 1); the rest
  stays put, as SAGE26 has decided the burst and black-hole growth, and the
  innermost annulus keeps its mass. The annuli sum to the bulk fields.
  `DiskScaleRadius` stays at SAGE26's halo-spin value, so every shared output
  is identical to SAGE26: SAGE26 with radially resolved discs and angular
  momentum tracking, and nothing else changed.
- Mode 2 is mode 1 with `DiskScaleRadius` measured from the annuli: half the
  mass-weighted mean radius of the gas and disc stars, using the disc's own
  rotation speed. This is the one change it makes to SAGE26's physics.
- Mode 3 is mode 2 with the star-formation law evaluated on each annulus's
  own surface density; the galaxy's star formation is the sum.

**Known behaviour** (Millennium, star-forming disc centrals of
10^10-10^11 Msun). The discs grow inside out: the inner stars formed when the
gas was poorer, and the gas metallicity rises about threefold after z ~ 2,
more than its radial gradient, so without the flows between annuli the
stellar metallicity would rise outwards (0.65 to 1.0 Zsun from 0.25 to 2
stellar half-mass radii in mode 1). The migrating stars flatten it: about
0.9 to 0.95 Zsun in modes 1 and 2; in mode 3 it peaks near the half-mass
radius and falls beyond (about 1.0 to 0.9 Zsun at 2 half-mass radii). The
flows make the annulus stellar half-mass radius about 25% smaller in mode 1;
in modes 2 and 3 they shrink `DiskScaleRadius` by ~4% and lower the
bulge-to-total ratio at 10^10.5-10^11 Msun by a few hundredths, and leave the
stellar mass function, star formation and black holes essentially unchanged.
The gas metallicity follows SAGE26's (`Yield` 0.025).

**Known behaviour** (modes 2 and 3). The stellar discs are more compact than observed
(about 0.3 dex below Lange et al. 2016 at z = 0), as in DarkSage's own runs
on the same trees. Black holes in galaxies below 10^9.5 Msun are about
0.4 dex heavier than in SAGE26, matching DarkSage. Gas-rich small discs come
out larger than SAGE26's (by ~0.15 dex at z ~ 2): SAGE26's halo-spin radius
assumes the disc rotates at Vvir, while the annuli follow the rotation curve,
which is slower inside a low-mass halo. They form stars less efficiently: the
cosmic star formation rate density is 0.07-0.15 dex lower at 1 < z < 6, and
the median central holds ~0.1 dex less stellar mass. Satellites' discs also
grow as their subhaloes are stripped (+0.4 dex after losing 0.5-1 dex of halo
mass, z ~ 2), since, as in DarkSage, their rotation curve follows the current
Mvir while SAGE26 holds Rvir at its peak. The gas-rich satellites tip more
mergers past SAGE26's major-merger threshold, as its mass ratio counts cold
gas (28% of mergers onto centrals in 10^11.5-10^12.5 Msun haloes, against
15-20% in SAGE26). The pure bulges these leave barely form H2, as in SAGE26,
so the stellar-to-halo mass ratio of those haloes has a low tail: its 10th
percentile is ~1 dex below SAGE26's at z = 0-2, and the median 0.1-0.5 dex
below it.
All of these enter through the disc scale radius (modes 2 and 3) and are
absent in mode 1.

**Ram-pressure stripping** (`RamPressureStrippingOn`, on by default; see
[`infall.md`](infall.md)). Mode 1 applies SAGE26's bulk criterion and takes
the gas from the outermost annuli, so it stays identical to mode 0. Modes 2
and 3 apply Gunn & Gott per annulus as DarkSage does. Their discs are larger
and less dense, so ram pressure removes much more: on mini-Millennium at
z = 0 it lowers satellite cold gas and HI by 35-36% in modes 2 and 3,
against 6% in modes 0 and 1, and in mode 3 total stellar mass rises by 2%
as the stripped gas reaches the centrals and cools there.

## DustySAGEMode: dust

Follows Dusty-SAGE (Triani et al. 2020; source `PhD/dusty-sage/src`). Code:
`src/model_dust.c`, and the dust transport helpers in `src/model_misc.h`.

**Reservoirs.** Cold, hot, CGM and ejected dust. Dust moves with the gas at
the dust-to-gas ratio of the reservoir the gas leaves, wherever SAGE26 moves
gas (cooling, star formation, feedback, reincorporation, infall, stripping,
mergers, disruption).

**Processes,** once per galaxy per substep after star formation and mergers
(`dust_evolve()`):
- Production by AGB stars and SNII from delayed element yields over the
  galaxy's star-formation history (Arrigoni et al. 2010 IMF; Raiteri et al.
  1996 lifetimes; Karakas 2010, Woosley & Weaver 1995 or Nomoto et al. 2006,
  Iwamoto et al. 1999 or Seitenzahl et al. 2013 yields), with Popping et al.
  (2017) condensation. SNIa dust is off, as in Dusty-SAGE.
- Grain growth in molecular gas (Asano et al. 2013 eq. 20) on the timescale
  `DustGrowthTimescale` x 0.02 / Z (100 Myr by default; Asano et al. and the
  source use 20 Myr), stopping at the dust-to-metals ratio `DustGrowthMaxDtoZ`
  (0.5, where the source stops). It needs H2, so it is off with
  `SFprescription` 0 or 2.
- Destruction by SN shocks (Asano et al. 2013).
- Thermal sputtering in the hot, CGM and ejected gas of centrals and
  satellites (Popping et al. 2017).

**Known behaviour.** With the 20 Myr growth time of Asano et al. (2013) and
Triani et al. (2020), grain growth in SAGE26 is ~25 times faster than SN
destruction and astration at 10^10 Msun (SAGE26's cold gas lasts ~16 Gyr per
unit star formation, Dusty-SAGE's ~4 Gyr), so the dust-to-metals ratio sits at
the ceiling, ~0.42 in mode 1, and the z = 0 dust masses are ~0.6 dex above the
observations Triani et al. compare with. The default `DustGrowthTimescale 100`
brings them back (mini-Millennium, 10^10-10^10.5 Msun: log M_dust 7.17 against
7.05 from Remy-Ruyer et al. 2014 and 7.11 from Santini et al. 2014; dust mass
function between Vlahakis et al. 2005 and Dunne et al. 2011; dust-to-metals
~0.1, against ~0.2 from Remy-Ruyer et al. 2014). With `DustGrowthMaxDtoZ 1`
(Asano as written) and 20 Myr the ratio reaches 0.8-0.9.

**Modes.**
- Mode 1, passive: SAGE26's metals are unchanged and the dust is part of
  them; production is capped by the metals SAGE26 made. Every non-dust output
  is identical to mode 0.
- Mode 2: the delayed yields replace SAGE26's instantaneous yield, and the
  dust is held outside `MetalsColdGas` (metals + dust are conserved). Stars
  forming from dusty gas take its dust into their metals; the cooling
  metallicity includes the halo's dust.

**Changes from the Dusty-SAGE source.** Fixed: the yield metallicity bin
(zero-metallicity yields were always used), the yield lookup time (truncated
to an integer), the IMF (missing square), the Nomoto metallicity grid (an
octal constant), and three errors that switched sputtering off. Changed: the
yields are made once per substep (the source made them again in every merger
burst); snapshot times and the growth, destruction and sputtering timescales
carry their factors of h; the yields read the current snapshot's mean star
formation rate so far; growth is limited by all the metals, with the
source's stopping point (dust-to-metals 0.5) kept as `DustGrowthMaxDtoZ`;
satellites' hot dust is sputtered; and a merged satellite's star-formation
history joins the central's. Grains are floored at 0.1% of their initial
size.

## Both together

With both modes on, the cold dust is carried by the annuli (`DiscDust`,
summing to `ColdDust`). It moves with the annulus gas in every annulus
operation, new stars and reheated gas take the dust of their own annulus,
the yields go to the annuli forming stars (else the stellar disc, else the
gas), and grain growth and SN destruction act on each annulus's gas, metals,
dust, H2 and star formation. DarkSAGEMode 1-2 share the galaxy-wide dust rates
over the annuli; DarkSAGEMode 3 sums the annuli's own. Neither source has
dust in annuli, so this combination follows the DarkSAGEMode pattern above.
