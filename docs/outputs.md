# Outputs

This page documents the galaxy catalogues SAGE26 writes to disk: file
layout, per-field units and descriptions, flag conventions, and the
optional auxiliary datasets controlled by run parameters.

Sources:
[`src/io/save_gals_hdf5.h`](https://github.com/MBradley1985/SAGE26/blob/main/src/io/save_gals_hdf5.h),
[`src/io/save_gals_hdf5.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/io/save_gals_hdf5.c),
[`src/io/save_gals_binary.h`](https://github.com/MBradley1985/SAGE26/blob/main/src/io/save_gals_binary.h),
[`src/io/save_gals_binary.c`](https://github.com/MBradley1985/SAGE26/blob/main/src/io/save_gals_binary.c).

## Output formats

The `OutputFormat` parameter selects one of two writers:

| Value | Format | Notes |
|-------|--------|-------|
| `sage_binary` | Raw little-endian C struct dump | One file per task (`<FileNameGalaxies>_<filenr>`). |
| `sage_hdf5` | HDF5 column store with metadata | One file per task plus a master file linking them. |

Both writers emit one file per output snapshot listed in
`NumOutputs`. Per-galaxy field content is the same in both
formats, but field *names* and the on-disk layout differ -- see the
field reference below.

Code units used internally are:

- Length: `Mpc / h`
- Mass: `1.0e10 Msun / h`
- Velocity: `km / s`
- Time: derived from length / velocity (UnitTime_in_Megayears stored in
  the header)

Where the writer converts to a more convenient unit (SFR, outflow rate,
cooling/heating power, merger times) it is noted explicitly in the
field reference. Everything else is in code units.

## How big the outputs get

Every galaxy is a row in every output snapshot, so a file is roughly rows x
bytes per row. The rows grow with the volume and with the snapshots in
`NumOutputs`; the options make each row bigger. Per galaxy row (measured on
mini-Millennium):

| What | Switched on by | Per row | With `CompressOutputOn 1` |
|------|----------------|---------|---------------------------|
| Galaxy properties (92 fields) | always | 0.5 kB | 0.25 kB |
| Dust reservoirs and rates | `DustySAGEMode >= 1` | 0.03 kB | 0.02 kB |
| SFH and metal-history bins (4 arrays x 64 bins) | `SaveFullSFH`, `SaveFullMH` | 1.0 kB | 0.12 kB |
| ICS channel histories (2 more arrays, 4 with `SaveFullMH`) | `SaveFullICS` | 0.25 kB each | ~0.03 kB each |
| Annuli (10 arrays x 30 annuli) | `DarkSAGEMode >= 1` | 1.2 kB | 0.9 kB |
| SED file, 20 bands | `MentariOutput 0` | 0.18 kB | 0.13 kB |
| SED file, 20 bands | `MentariOutput 1` | 0.34 kB | 0.24 kB |
| SED file with spectra (3 x 8306 wavelengths) | `MentariOutput 2` | 100 kB | 64 kB |

Every extra band in `MentariBands` adds 16 bytes per row at `MentariOutput 1`.

**Snapshots matter most.** Galaxies pile up towards z = 0, so `NumOutputs -1`
writes many times the rows of a short list: in Millennium the 8 snapshots of
`input/millennium.par` hold about 12% of the rows of all 64. The run time of
the SED post-processing grows the same way, and with spectra it is several
times longer again. On a large box with every snapshot, histories and SED
spectra, the output can reach many terabytes.

So choose what to write:

- List the snapshots you need rather than `NumOutputs -1`.
- Test on part of the volume (`FirstFile`, `LastFile`) before a full run.
- Switch on histories, annuli, dust and SEDs only when you need them, and
  use `CompressOutputOn 1` for large runs.
- Write only the galaxy fields you need with `OutputFields` (for example
  `OutputFields StellarMass,Mvir,Type,SfrDisk,SfrBulge`). `GalaxyIndex` is
  always written, and with `MentariSEDOn` so are `ColdGas`, `DiskRadius` and
  `ColdDust`. The list covers the annulus (`DarkSAGEMode`, ~1 kB of a
  compressed row), dust and ICS-channel fields too; the histories keep their
  own switches. The galaxy properties are only ~0.15-0.25 kB of a compressed
  row, so this saves most on runs without histories or SEDs. The `allresults` scripts
  read such output: plots that need a field it lacks are left empty or skipped,
  and the missing fields are listed at the end.
- Leave out unresolved galaxies with `MinResolvedParticles N`: only galaxies
  whose halo has had N particles or more at some snapshot are written (most
  rows are small haloes: on mini-Millennium, N = 100 keeps 21% of them and
  the stellar mass function above ~10^9.5 Msun unchanged).
- Keep `MentariOutput 2` for small volumes or a few snapshots, or trim it:
  `MentariSpectra 1` (the dusty `Spectrum` alone, 3x smaller),
  `MentariSpectraMinLogMass` (spectra only above a stellar mass, `NaN`
  below) and `MentariSpectraWaveMin`/`Max` (a rest-frame window). Spectra can be
  rebuilt exactly from the model file later, if it holds the histories
  (`SaveFullSFH 1`, `SaveFullMH 1`; see the SED section).

## HDF5 layout

```
<FileNameGalaxies>_<N>.hdf5
+- Header/
|  +- Simulation/   (attributes: SimulationDir, FileWithSnapList,
|  |                              LastSnapshotNr, SimMaxSnaps,
|  |                              omega_matter, omega_lambda, particle_mass,
|  |                              hubble_h, num_simulation_tree_files,
|  |                              box_size, num_trees_this_file)
|  +- Runtime/      (every recipe flag and model parameter from the .par
|  |                 file, plus UnitLength_in_cm/UnitMass_in_g/
|  |                 UnitVelocity_in_cm_per_s and frac_volume_processed)
|  +- Misc/         (attributes: num_cores, sage_data_version,
|  |                              sage_version, git_SHA_reference,
|  |                              sage26_version)
|  +- snapshot_redshifts   (1-D dataset, length SimMaxSnaps)
|  +- output_snapshots     (1-D dataset, length NumOutputs)
+- TreeInfo/<snap>/  (per-tree galaxy counts for each output snapshot)
+- Snap_<N>/         (one group per output snapshot)
   +- SnapNum, Type, GalaxyIndex, ...   (one dataset per field)
   +- SFHMassDisk, SFHMassBulge          (only if SaveFullSFH = 1)
   +- MHMetalsDisk, MHMetalsBulge        (only if SaveFullMH = 1)
   +- SFHMassICSDisrupt, SFHMassICSAccrete, ICS_disrupt, ICS_accrete, ICS_sum_mt  (only if SaveFullICS = 1)
   +- MHMetalsICSDisrupt, MHMetalsICSAccrete  (only if SaveFullICS = 1 and SaveFullMH = 1)
```

Provenance in `Header/Misc`: `sage26_version` is the SAGE26 release
(from `CITATION.cff` at build time) and `git_SHA_reference` is the commit
checked out at build time, ending in `-dirty` when `src/` or the `Makefile`
had uncommitted changes. `sage_version` and `sage_data_version` are the
inherited sage-model output-format markers and stay at `1.00`.

Each galaxy-property dataset has two HDF5 attributes:

- `Description` -- one-line text description.
- `Units` -- unit string.

The SFH datasets additionally carry a `NumSnapshots`
attribute equal to `SimMaxSnaps`.

With `CompressOutputOn = 1` every `Snap_<N>` dataset is gzip (level 4) +
shuffle compressed; the values are unchanged and h5py decompresses on read.
`h5ls -v` or h5py's `dataset.compression` shows the filter. Existing files can
be compressed after the fact with
`h5repack -f SHUF -f GZIP=4 in.hdf5 out.hdf5`.

A separate master file (`<FileNameGalaxies>.hdf5`) is written at the
end of the run; it contains the same `Header` group and uses HDF5
external links to expose each per-task file's snapshot data under a
single tree.

## Binary layout

```
[int32  ntrees]
[int32  tot_ngals]
[int32  forest_ngals[ntrees]]
[GALAXY_OUTPUT  galaxies[tot_ngals]]
```

Galaxies are stored in snapshot order; the i-th block of
`forest_ngals[i]` galaxies belongs to tree `i`. The `GALAXY_OUTPUT`
struct layout is fixed at compile time -- see
`src/io/save_gals_binary.h` for the canonical definition. No header
metadata, descriptions, or units are written; downstream tools must
know the struct layout in advance.

The binary writer does **not** emit the SFH arrays; use HDF5
output if you need `SFHMassDisk` / `SFHMassBulge`.

## Flag conventions

### `Type` -- galaxy hierarchy position

| Value | Meaning |
|-------|---------|
| 0 | Central galaxy of the main FoF halo. |
| 1 | Central of a sub-halo (Type 1 satellite, still has its own subhalo). |
| 2 | Orphan satellite (subhalo lost; will merge or disrupt within the current timestep). |

For Type 0 galaxies, all infall fields (`infallMvir`, `infallVvir`,
`infallVmax`, `infallStellarMass`, `TimeOfInfall`) are zeroed on
output -- they are only meaningful for satellites.

### `mergeType` -- merger/disruption channel

| Value | Meaning |
|-------|---------|
| 0 | None (galaxy still evolving). |
| 1 | Minor merger (mass ratio below `ThreshMajorMerger`). |
| 2 | Major merger (mass ratio above `ThreshMajorMerger`). |
| 3 | Reserved for disk instability (header documents it, but no code path sets this value). |
| 4 | Disrupted to intra-cluster stars. |

### `Regime` -- CGM regime classification

| Value | Meaning |
|-------|---------|
| 0 | CGM regime (cooling driven by `cooling_recipe_cgm()`, Carr et al. 2023 bulk cooling of `CGMgas`). |
| 1 | Hot-halo regime (Mvir above the Dekel & Birnboim 2006 M_shock; cooling driven by `cooling_recipe_hot()` on `HotGas`). |

Set every snapshot by `determine_and_store_regime()`, which always runs; the
flag is only acted on when `CGMrecipeOn = 1`.

The assignment is **stochastic**: a sigmoid in `log10(Mvir / M_shock)` of
width 0.1 dex gives the probability of the hot regime, and a uniform draw
decides. So `Regime` is not a deterministic function of mass, and haloes
near `M_shock` can be either. The draw is repeated every snapshot, so a
borderline halo may flip between snapshots. Bear this in mind when splitting
a population on `Regime` -- it is a probabilistic label, not a mass cut.

### `FFBRegime` -- feedback-free burst classification

| Value | Meaning |
|-------|---------|
| 0 | Normal halo (standard star formation + SN feedback). |
| 1 | FFB halo (Li+2024 / Boylan-Kolchin+2025 starburst path; disk-instability check skipped, SN feedback still applied). |

Only set when `EnhancedStarFormationOn > 0`. Only centrals are classified; a
satellite keeps the value it had as a central at infall.

## Galaxy property reference

The tables below list every per-galaxy field written to disk, with its
HDF5 name (the binary writer uses the corresponding `GALAXY_OUTPUT`
struct field name -- see the "Binary vs HDF5 name differences"
section below) and the unit actually written.

### Identity and tree linkage

| Field | Units | Description |
|-------|-------|-------------|
| `SnapNum` | -- | Snapshot the galaxy is located at. |
| `Type` | -- | Galaxy hierarchy position (see flag table above). |
| `GalaxyIndex` | -- | Galaxy ID unique across all trees and files. Computed from local galaxy number, tree number, and file number. |
| `CentralGalaxyIndex` | -- | `GalaxyIndex` of the central in this galaxy's FoF group. |
| `SAGEHaloIndex` | -- | Halo index from SAGE's restructured tree (not the input tree's). |
| `SAGETreeIndex` | -- | Tree number (within file) this galaxy belongs to. |
| `SimulationHaloIndex` | -- | `\|MostBoundID\|` from the input tree files. |
| `TaskForestNr` | -- | HDF5 only. Task-local forest number used for parallel bookkeeping. |
| `mergeType` | -- | Merger/disruption channel (see flag table above). |
| `mergeIntoID` | -- | `GalaxyIndex` of the galaxy this one is merging into. |
| `mergeIntoSnapNum` | -- | Snapshot of the merge target. |
| `dT` | h^-1 Myr | Time over which this galaxy was evolved to reach this snapshot (the snapshot interval). Code times carry a factor of h, so divide by h for Myr. |

### Halo properties

| Field | Units | Description |
|-------|-------|-------------|
| `Posx`, `Posy`, `Posz` | Mpc / h | Galaxy spatial position. HDF5 splits into three 1-D datasets; binary stores as `Pos[3]`. |
| `Velx`, `Vely`, `Velz` | km / s | Galaxy peculiar velocity. HDF5 splits; binary stores as `Vel[3]`. |
| `Spinx`, `Spiny`, `Spinz` | (Mpc / h)(km / s) | Halo specific angular momentum vector. HDF5 splits; binary stores as `Spin[3]`. |
| `Len` | -- | Number of particles in the galaxy's halo. |
| `Mvir` | 1.0e10 Msun / h | Virial mass of this galaxy's halo. |
| `CentralMvir` | 1.0e10 Msun / h | Virial mass of the main FoF halo (central). |
| `Rvir` | Mpc / h | Virial radius of this galaxy's halo. |
| `Vvir` | km / s | Virial velocity of this galaxy's halo. |
| `Vmax` | km / s | Maximum circular velocity of this galaxy's halo. |
| `VelDisp` | km / s | Velocity dispersion of this galaxy's halo. |
| `Concentration` | -- | NFW halo concentration from the method chosen by `ConcentrationOn` (1: Ishiyama+21; 2, 3: V_max/V_vir; 4: DarkSAGE). |
| `g_max` | code units (UnitLength / UnitTime^2) | Peak NFW gravitational acceleration used for the Boylan-Kolchin (2025) feedback-free-burst threshold (HDF5 dtype: float64). Set per snapshot by `EnhancedStarFormationOn = 2` (the BK25 method) and reset to 0 for non-FFB haloes; not a running maximum across snapshots, and unrelated to CGM cooling. |

### Baryonic reservoirs

| Field | Units | Description |
|-------|-------|-------------|
| `ColdGas` | 1.0e10 Msun / h | Mass of gas in the cold reservoir (disk + bulge). |
| `StellarMass` | 1.0e10 Msun / h | Total stellar mass (disk + bulge). |
| `BulgeMass` | 1.0e10 Msun / h | Stellar mass in the bulge (= `MergerBulgeMass` + `InstabilityBulgeMass`). |
| `HotGas` | 1.0e10 Msun / h | Mass of gas in the hot halo reservoir. |
| `EjectedMass` | 1.0e10 Msun / h | Mass of gas ejected from the halo by SN feedback. |
| `BlackHoleMass` | 1.0e10 Msun / h | Mass of the central black hole. |
| `IntraClusterStars` / `ICS` | 1.0e10 Msun / h | Total ICS mass (HDF5 name `IntraClusterStars`; binary field `ICS`). |
| `ICS_lost` | 1.0e10 Msun / h | Part of `IntraClusterStars` from satellites disrupted after the halo finder lost their subhalo (orphans); the rest is from satellites whose subhalo-to-baryonic mass ratio fell below `ThresholdSatDisruption`. HDF5 only. |
| `CGMgas` | 1.0e10 Msun / h | Mass of gas in the circum-galactic medium (Regime 0 reservoir). |
| `H2gas` | 1.0e10 Msun / h | Mass of molecular hydrogen in the cold gas. |
| `H1gas` | 1.0e10 Msun / h | Mass of atomic hydrogen in the cold gas. |
| `MergerBulgeMass` | 1.0e10 Msun / h | Stellar mass in the merger-built classical bulge (Tonini+2016 channel A). |
| `InstabilityBulgeMass` | 1.0e10 Msun / h | Stellar mass in the disk-instability pseudo-bulge (Tonini+2016 channel B). |

### Metals

| Field | Units | Description |
|-------|-------|-------------|
| `MetalsColdGas` | 1.0e10 Msun / h | Metals in the cold reservoir. |
| `MetalsStellarMass` | 1.0e10 Msun / h | Metals locked in stars. |
| `MetalsBulgeMass` | 1.0e10 Msun / h | Metals locked in bulge stars. |
| `MetalsHotGas` | 1.0e10 Msun / h | Metals in the hot reservoir. |
| `MetalsEjectedMass` | 1.0e10 Msun / h | Metals in the ejected reservoir. |
| `MetalsIntraClusterStars` / `MetalsICS` | 1.0e10 Msun / h | Metals in intra-cluster stars (HDF5 name `MetalsIntraClusterStars`; binary field `MetalsICS`). |
| `MetalsCGMgas` | 1.0e10 Msun / h | Metals in the CGM reservoir. |

### Star formation, feedback, and BH accretion

| Field | Units | Description |
|-------|-------|-------------|
| `SfrDisk` | Msun / yr | Disk SFR averaged over the snapshot interval (mean over the STEPS sub-steps). |
| `SfrBulge` | Msun / yr | Bulge SFR averaged over the snapshot interval (starburst component). |
| `SfrDiskZ` | dimensionless | Metallicity of the star-forming disk gas: within each substep bin the cold gas and its metals are summed over the samples in the bin (gas-weighted), and the bin metallicities are averaged. |
| `SfrBulgeZ` | dimensionless | Metallicity of the star-forming bulge (burst) gas, formed the same way as `SfrDiskZ`. |
| `OutflowRate` | Msun / yr | Cold-gas reheating rate (cold -> hot) integrated over the substep. |
| `MassLoading` | dimensionless | SN mass-loading factor (outflow rate / SFR). |
| `Cooling` | log10(erg / s) | log10 of cooling energy rate. Stored as 0.0 when no cooling occurred (i.e. zero, not "1 erg/s"). |
| `Heating` | log10(erg / s) | log10 of AGN radio-mode heating energy rate. Stored as 0.0 when no heating occurred. |
| `QuasarModeBHaccretionMass` | 1.0e10 Msun / h | Mass accreted by the black hole since the previous snapshot (over `dT`) in quasar mode (mergers and disk instabilities). Not Eddington-limited. |
| `RadioModeBHaccretionMass` | 1.0e10 Msun / h | Mass accreted by the black hole since the previous snapshot (over `dT`) in radio mode, from the hot halo (Regime 1 only). `Heating` = 0.1 c^2 x this mass / `dT`. |
| `RadioModeBHaccretionMassUncapped` | 1.0e10 Msun / h | Diagnostic, not used by the model: the radio-mode accretion over `dT` before the cap that limits the heating to the cooling (the recipe's rate x `RadioModeEfficiency`, Eddington- and reservoir-limited). For a jet power, 0.1 c^2 x this mass / `dT`. Equal to `RadioModeBHaccretionMass` when the cap does not bind. |

### Sizes

| Field | Units | Description |
|-------|-------|-------------|
| `DiskRadius` / `DiskScaleRadius` | Mpc / h | Disk exponential scale length from Mo, Mao & White (1998). HDF5 name `DiskRadius`; binary field `DiskScaleRadius`. |
| `BulgeRadius` | Mpc / h | Bulge half-mass radius (Lange et al. 2015 / Shen et al. 2003 normalisation; updated by mergers and instabilities). |
| `MergerBulgeRadius` | Mpc / h | Sub-component bulge radius from the merger channel. |
| `InstabilityBulgeRadius` | Mpc / h | Sub-component bulge radius from the disk-instability channel (Tonini+2016 Eq. 15 incremental update). |

### Times

| Field | Units | Description |
|-------|-------|-------------|
| `TimeOfLastMajorMerger` | Myr / h | Lookback time to z=0 of the last major merger, at the midpoint of its substep. Negative if the galaxy has had none. |
| `TimeOfLastMinorMerger` | Myr / h | Lookback time to z=0 of the last minor merger, at the midpoint of its substep. Negative if the galaxy has had none. |
| `TimeOfLastQuasarBurst` | Myr / h | Lookback time to z=0 of the last quasar-mode accretion (`grow_black_hole`, from a merger or disk instability), at the midpoint of its substep. Negative if the galaxy has had none. Only the snapshot interval is physical: orphan mergers fire late in the interval because of the linear `Mvir` ramp, and instabilities fire at its start when `Vmax` or the disk radius changes, so the position within the interval is not a real burst time. |
| `TimeOfInfall` | -- | Snapshot number at which this galaxy last became a satellite (zero for Type 0). |

### Two-regime cooling (CGM model)

| Field | Units | Description |
|-------|-------|-------------|
| `Regime` | -- | CGM regime flag (see flag table above). |
| `tcool` | Gyr/h | Meaning depends on regime. Regime 0: bulk cooling time of the Carr et al. (2023) `alpha = 1.4` CGM profile. Regime 1: the halo dynamical time `R_vir / V_vir`. Both are code times converted with `UnitTime_in_s`, so both carry the same factor of h (divide by h for Gyr). |
| `tff` | Gyr/h | Regime 0: halo free-fall time at the virial radius. Regime 1: set to **-1** as a sentinel -- the hot path has no CGM free-fall time. |
| `CoolingRate` | Msun / Gyr | Rate at which gas cooled onto the galaxy in the last substep, `coolingGas / dt`, including the active regime's final suppression. On the regime-aware path this is the sum of both reservoirs' contributions. A last-substep value, not a snapshot average. |
| `H2DepletionTime_Gyr` | Gyr | H2 depletion time from the K13 prescription. Set to -1 when not applicable. |
| `RcoolToRvir` | dimensionless | Ratio of the cooling radius to the virial radius, from the hot-halo path only. **Uncapped**, so values > 1 occur and are physical (a corona cooling faster than it can be shock-heated). Set to **-1** when the cooling radius was never evaluated for this halo. |
| `mdot_cool` | Msun / yr | Quasi-static hot-halo cooling rate, the `(1 - f_stream)` share of the flow out of `HotGas`, in the last substep and after the reservoir cap and AGN suppression. Hot-regime path only. |
| `mdot_stream` | Msun / yr | Dekel & Birnboim cold-stream accretion rate, the `f_stream` share of the flow out of **`HotGas`** -- a hot-regime quantity, not a CGM one -- in the last substep and after the reservoir cap and AGN suppression. Zero for Regime 0 galaxies. |
| `r_heat` | Mpc / h | AGN heating radius; the monotonic ratchet that suppresses cooling by `(1 - r_heat / r_cool)`. Set by the hot-halo (Regime 1) radio mode only; it keeps its last value while a halo is in Regime 0. |

A halo that has drained its `CGMgas` has `tcool`, `tff` and `RcoolToRvir`
cleared rather than left holding the last values it computed, so selecting on
`Regime` alone does not pick up stale timescales.

### Infall properties (Type > 0 only)

For Type 0 (central) galaxies, all five infall fields are zeroed on
output. For satellites, they record the halo state at the snapshot
just before infall:

| Field | Units | Description |
|-------|-------|-------------|
| `infallMvir` | 1.0e10 Msun / h | Virial mass of this halo at the previous timestep (the "infall snapshot"). |
| `infallVvir` | km / s | Virial velocity at the infall snapshot. |
| `infallVmax` | km / s | Maximum circular velocity at the infall snapshot. |
| `infallStellarMass` | 1.0e10 Msun / h | Stellar mass at the moment of becoming a satellite. |

### Feedback-free burst diagnostic

| Field | Units | Description |
|-------|-------|-------------|
| `FFBRegime` | -- | FFB classification flag (see flag table above). |

### ICS assembly tracking

These three fields accumulate per-channel deposits into the ICS so
that the mean assembly time can be reconstructed downstream:

| Field | Units | Description |
|-------|-------|-------------|
| `ICS_disrupt` | 1.0e10 Msun / h | Cumulative stellar mass disrupted to ICS via satellite disruption. |
| `ICS_accrete` | 1.0e10 Msun / h | Cumulative ICS accreted from satellites via per-snapshot inheritance. |
| `ICS_sum_mt` | 1.0e10 Msun / h * code_time | Mass-weighted sum of `mass * time_of_deposition` (code-time units). |

Mean ICS assembly lookback for a given galaxy:

```
<t_assembly> = ICS_sum_mt / (ICS_disrupt + ICS_accrete) = ICS_sum_mt / IntraClusterStars
```

The result is in code-time units; multiply by
`UnitTime_in_Megayears` (read from the HDF5 header) to convert to Myr.

The fields always accumulate. In the HDF5 output all three are written only
with `SaveFullICS = 1`, together with `SFHMassICSDisrupt` / `SFHMassICSAccrete`, which resolve each
channel by formation time (see the star formation history section); the
binary writer has a fixed record layout and always includes them.

## DarkSAGEMode annuli (`DarkSAGEMode >= 1`)

HDF5 output only, written when `DarkSAGEMode` is 1, 2 or 3 (files from
`DarkSAGEMode = 0` are unchanged). Per-annulus fields are 2-D datasets of
shape (ngalaxies, 30), or (ngalaxies, 31) for the annulus edges. The
annuli sum to the bulk fields: `DiscGas` to `ColdGas`, `DiscGasMetals` to
`MetalsColdGas`, `DiscStars` to `StellarMass - BulgeMass` (the bulge is not
in the annuli), `DiscStarsMetals` to `MetalsStellarMass - MetalsBulgeMass`,
`DiscH2` to `H2gas`, `DiscHI` to `H1gas` and `DiscSFR` to `SfrDisk`. In
modes 2 and 3 `DiskRadius` is measured from the annuli, J_disc / (2 M_disc
V_disc) over gas and disc stars, V_disc being the disc's own rotation speed
(half the mass-weighted mean radius), rather than from the halo spin. The
radii, rotation curve and half-mass radii are refreshed at the end of each
snapshot, so they follow the written masses.

| Field | Units | Description |
|-------|-------|-------------|
| `DiscRadii` | Mpc / h | Radius of each annulus edge (j-bin edge through the rotation curve). |
| `DiscVcirc` | km / s | Circular velocity at each annulus edge, from the same rotation curve. The rotation speed j/r is lower in the centre, where rotational support is partial. |
| `DiscGas`, `DiscGasMetals` | 1.0e10 Msun / h | Cold gas and its metals in each annulus. |
| `DiscStars`, `DiscStarsMetals` | 1.0e10 Msun / h | Disc stars and their metals in each annulus. |
| `DiscH2`, `DiscHI` | 1.0e10 Msun / h | H2 and HI in each annulus. H2 and HI half-mass radii can be computed from these. |
| `DiscSFR` | Msun / yr | Star formation rate in each annulus, averaged over the snapshot like `SfrDisk`. |
| `VelDispStars` | km / s | Stellar velocity dispersion in each annulus. |
| `SpinGas`, `SpinStars` | -- | Unit vectors of the gas- and stellar-disc angular momenta. |
| `GasDiscScaleRadius`, `StellarDiscScaleRadius` | Mpc / h | Exponential scale radii fitted to the cold-gas annuli (all of `ColdGas`) and the disc-star annuli (`StellarMass - BulgeMass`), DarkSage's method. |
| `GasDiscHalfMassRadius`, `StellarDiscHalfMassRadius` | Mpc / h | Radii enclosing half the cold gas and half the disc stars in the annuli. |
| `VelDispBulge`, `VelDispMergerBulge` | km / s | Velocity dispersions of the instability and merger bulges. |
| `SpinClassicalBulge` | (Mpc / h) (km / s) | Specific angular momentum vector of the merger bulge. |
| `ICSMeanRadius` | Mpc / h | Mass-weighted radius at which the intrahalo stars were deposited. |

## DustySAGEMode dust (`DustySAGEMode >= 1`)

HDF5 output only, written when `DustySAGEMode` is 1 or 2 (files from
`DustySAGEMode = 0` are unchanged). In mode 1 each reservoir's dust is part
of its metals (`MetalsColdGas` etc. include it); in mode 2 it is held
outside them, so the total metals of the cold gas are `MetalsColdGas +
ColdDust`.

| Field | Units | Description |
|-------|-------|-------------|
| `ColdDust`, `HotDust`, `CGMDust`, `EjectedDust` | 1.0e10 Msun / h | Dust in the cold, hot halo, CGM and ejected gas. |
| `DustFormationRate` | Msun / yr | Dust made by AGB stars and SNII, averaged over the snapshot. |
| `DustGrowthRate` | Msun / yr | Dust grown by accretion in the cold gas, averaged over the snapshot. |
| `DustDestructionRate` | Msun / yr | Dust destroyed by supernova shocks, averaged over the snapshot. |
| `DiscDust` | 1.0e10 Msun / h | `[ngal, 30]`, written only when `DarkSAGEMode` is also on: dust in the cold gas of each annulus, summing to `ColdDust`. |

## Star formation history (`SaveFullSFH = 1`)

HDF5 output only. When `SaveFullSFH = 1`, two extra 2-D datasets are
written per output snapshot:

| Dataset | Shape | Units | Description |
|---------|-------|-------|-------------|
| `SFHMassDisk` | (ngalaxies, SimMaxSnaps) | 1.0e10 Msun / h | Stellar mass now in the disk, by the snapshot bin in which it formed. Sums to `StellarMass - BulgeMass`. |
| `SFHMassBulge` | (ngalaxies, SimMaxSnaps) | 1.0e10 Msun / h | Stellar mass now in the bulge, by the snapshot bin in which it formed: bulge starbursts, merged satellites (all their stars), and disk stars moved by disk instabilities and major mergers (which take the disk's age mix with them). Sums to `BulgeMass`. |

Each dataset carries `Description`, `Units`, and `NumSnapshots`
attributes. The bins are not cumulative: bin k holds the stars formed
during the galaxy's interval ending at snapshot k, that is, between its
previous snapshot and snapshot k. The galaxy's own snapshot bin is
therefore usually non-zero, and entries for snapshots beyond the galaxy's
current `SnapNum` are zero. Each bin holds the mass that survives
recycling, (1 - R) x formed, so the bins sum to `StellarMass`. The mean
SFR over an interval is bin k divided by the interval length (the time
from the previous snapshot to snapshot k); do not difference consecutive
bins. When a progenitor skipped snapshots, the interval spans all of them
and the mass is filed in the bin of the snapshot that ends it.

With `SaveFullICS = 1` (which needs `SaveFullSFH = 1`) a third history is
written in the same bins:

| Dataset | Shape | Units | Description |
|---------|-------|-------|-------------|
| `SFHMassICSDisrupt` | (ngalaxies, SimMaxSnaps) | 1.0e10 Msun / h | Intracluster stars disrupted straight into this galaxy's ICS, by the snapshot bin in which they formed: the disk and bulge histories of the disrupted satellites. Sums to `ICS_disrupt`. |
| `SFHMassICSAccrete` | (ngalaxies, SimMaxSnaps) | 1.0e10 Msun / h | ICS carried in already formed by infalling or merging satellites (both of their channels), by formation bin. Sums to `ICS_accrete`. |
| `MHMetalsICSDisrupt`, `MHMetalsICSAccrete` | (ngalaxies, SimMaxSnaps) | 1.0e10 Msun / h | Metal mass in those stars, by formation bin (also needs `SaveFullMH = 1`). Together they sum to `MetalsIntraClusterStars`. |

`SFHMassICSDisrupt + SFHMassICSAccrete` sums to `IntraClusterStars`.

This option roughly doubles the per-galaxy footprint of the output
file, so leave it off unless you need the full SFH.

## SED post-processing (`MentariSEDOn = 1, 2`)

With `MentariSEDOn = 1`, each task runs `sed/mentari_sed.py` on its own
`<FileNameGalaxies>_<task>.hdf5` when the run ends and writes
`<FileNameGalaxies>_sed_<task>.hdf5` beside it: the same `Snap_N` groups, the
galaxies in the same rows (`GalaxyIndex` is copied to check against).
Galaxies without stars have `NaN` magnitudes, as do bands a galaxy has no
light in.

**Histories.** Mentari builds the light from the star-formation and metal
history bins, so `MentariSEDOn` has the run track them (and `MentariICSOn`
the ICS bins). Like every history, they reach the model files only when their
own toggle is on (`SaveFullSFH`, `SaveFullMH`, `SaveFullICS`). Those Mentari
needs but the toggles leave out go to `<FileNameGalaxies>_histories_<task>.hdf5`,
which Mentari reads and SAGE26 deletes once the SED file is written (it is
kept if the post-processing fails, to rerun `sed/mentari_sed.py` by hand with
`--histories`).

| Dataset | Units | Description |
|---------|-------|-------------|
| `Mag_<band>` | AB mag | Absolute magnitude (10 pc, rest frame), through the dust with its emission. |
| `MagNoDust_<band>` | AB mag | Absolute magnitude of the stars alone. |
| `MagApp_<band>`, `MagAppNoDust_<band>` | AB mag | Apparent magnitudes at the snapshot's redshift, in the run's cosmology (`MentariOutput >= 1`; `NaN` at z = 0). |
| `LIR` | L_sun | The starlight the dust absorbed (longward of 912 A), re-emitted in the infrared. |
| `TauV_ISM`, `TauV_BC` | -- | V-band optical depths of the diffuse ISM and of the birth clouds. |
| `EtaISM` | -- | Slope of the ISM's attenuation curve, tau ~ lambda^eta. |
| `Spectrum`, `Wavelength` | L_sun / A, A | Rest-frame spectrum through the dust with its emission (`MentariOutput = 2`). Only the `MentariSpectraWaveMin`/`Max` window when set; `NaN` rows for galaxies below `MentariSpectraMinLogMass`. |
| `MagICS_<band>` | AB mag | Absolute magnitude of the intracluster stars (`MentariICSOn = 1`): their own SFH and metal-history bins (`SFHMassICSDisrupt + SFHMassICSAccrete`), no dust, since they lie outside the gas. `NaN` for galaxies without ICS. |
| `MagAppICS_<band>` | AB mag | The same, apparent at the snapshot's redshift (`MentariICSOn = 1`, `MentariOutput >= 1`). |
| `SpectrumYoung`, `SpectrumOld` | L_sun / A | The stars younger and older than 10 Myr, no dust, on the same grid (`MentariOutput = 2`, `MentariSpectra = 0`). Their sum is the stars alone; with `TauV_BC`, `TauV_ISM` and `EtaISM` they give `Spectrum` without the dust emission (young stars dimmed by exp(-(tau_ISM + tau_BC)), the rest by exp(-tau_ISM), tau = tau_V (lambda / 5500 A)^eta with eta = -1.3 for the clouds), so the dust can be redone, e.g. at a galaxy's own inclination. |

`Header` records the bands, `MentariOutput`, the cosmology and
`RecycleFraction` used, and where the dust came from. With
`CompressOutputOn = 1` the SED files are gzip + shuffle compressed like the
model files (the spectra always are).

**Spectra without `MentariOutput 2`.** The spectra are about 64 kB per galaxy
per snapshot (see [How big the outputs get](#how-big-the-outputs-get)). Every
spectrum can be rebuilt exactly, bit for bit, from the model file of any run
with `MentariSEDOn`, `SaveFullSFH` and `SaveFullMH` on, for just the galaxies you need.
`plotting/spectra.py` does this for you: it picks galaxies by `GalaxyIndex` or by
type and stellar mass at chosen redshifts, and plots their spectra or the
median of a selection, reading stored spectra when the SED files hold them and
building them otherwise (the two are identical). By hand (`rows`, sorted, at
snapshot `snap`; `alist` the run's snapshot scale factors, and `method` the
run's `MentariSEDOn`):

```python
import sys, h5py, numpy as np
sys.path.insert(0, "<SAGE26>/sed"); import mentari_sed as m
f = h5py.File("model_0.hdf5"); g = f[f"Snap_{snap}"]
sim, R = f["Header/Simulation"].attrs, float(f["Header/Runtime"].attrs["RecycleFraction"])
h, om, ol = float(sim["hubble_h"]), float(sim["omega_matter"]), float(sim["omega_lambda"])
mf = 1e10 / h
sfh = (g["SFHMassDisk"][:][rows].astype(float) + g["SFHMassBulge"][:][rows]) * mf / (1 - R)
mh = (g["MHMetalsDisk"][:][rows].astype(float) + g["MHMetalsBulge"][:][rows]) * mf / (1 - R)
dust = (g["ColdDust"][:][rows] * mf, g["ColdGas"][:][rows] * mf,
        g["DiskRadius"][:][rows].astype(float) / h, g["GalaxyIndex"][:][rows])
out = m.light(sfh, mh, alist, snap, h, om, ol, dust=dust,
              z=float(g.attrs["redshift"]), level=2, method=method)
# out["Spectrum"], out["SpectrumYoung"], out["SpectrumOld"], out["Wavelength"]
```

It takes about 2 ms per galaxy.

**How the light is built.** The method is Mentari's (Triani, Croton & Sinha
2020; Triani et al. 2023), taken from its code:

- *Stars.* Bruzual & Charlot (2003) populations (Chabrier IMF), from
  each galaxy's cumulative mass formed and metals interpolated onto their 221
  ages, with the metallicity the stars formed with interpolated (in log Z)
  between the six they have. The histories are SAGE26's own
  SFH and metal-history bins (`SaveFullSFH`, `SaveFullMH`, which
  `MentariSEDOn` writes), turned from the mass that survives recycling back
  into mass formed (/ (1 - `RecycleFraction`)).
- *Dust* (`DustySAGEMode >= 1`; none otherwise). Charlot & Fall (2000): stars
  younger than 10 Myr behind their birth clouds (Lagos et al. 2019) and all
  stars behind the diffuse ISM, its depth and slope drawn from the ranges of
  Trayford et al. (2020) for the galaxy's dust surface density (`ColdDust`
  over half its `DiskRadius`, at a random inclination). Each galaxy's random
  draws come from its `GalaxyIndex`, so they don't depend on how a run is
  split between tasks.
- *Dust emission.* The absorbed light re-emitted as a Dale et al. (2014)
  template (chosen by the Marcillac et al. 2006 relation) and, beyond 30
  micron, a Safarzadeh et al. (2016) template for the galaxy's L_IR and dust
  mass.
- *Magnitudes.* Photon-counting AB magnitudes through Mentari's filter curves.

**Where SAGE26 departs from Mentari's code**, each a correction:
the run's own ages and cosmology (Mentari assumes 13.6098 Gyr and counts ages
from z = 0); stars formed before the first snapshot are kept; stars have the
metallicity they formed with, interpolated between BC03's six (Mentari takes
the galaxy's mean so far, at the nearest of the six, so colours came out too
blue and jumped where the nearest one changes); apparent
magnitudes include the 1/(1 + z) of the redshifted flux; the upper range of
the ISM slope has its minus signs (Mentari's has 0.91 for -0.91, so a third
of galaxies had dust that reddened backwards); the Dale templates, which are
lambda L_lambda, are divided by lambda before use (as Mentari already does for
the Safarzadeh ones; it gives star-forming galaxies the observed
L_IR / nu L_nu(8 micron) ~ 5 of Elbaz et al. 2011, where Mentari's gives
20-55); and the GALEX NUV, WFC3 F110W and WFPC2 F300W filters are taken from
their own rows of Mentari's filter file.

**Method 2** (`MentariSEDOn 2`) changes two things, both within the published
pieces Mentari is built from:
- *The diffuse ISM's dust surface density* is computed as Trayford et al.
  (2020, eq. 4) define it for the tau and eta relations Mentari takes from
  them: the dust within the projected stellar half-mass radius R_e over
  2 pi R_e^2 (R_e = 1.68 R_d for an exponential disc, holding half its dust),
  at Mentari's random inclination. Mentari puts all the dust within 0.5 R_d
  (Triani et al. 2023), ~20 times Trayford's surface density. Their tau is an
  effective optical depth (from radiative transfer), so the screen stays.
  The birth clouds are Mentari's.
- *The dust emission* is a Dale et al. (2014) template over the whole infrared
  (Mentari's own option, `add_IR_Dale`), rather than switching to a
  Safarzadeh et al. (2016) template beyond 30 micron.

**Mini-Millennium, z = 0** (`DustySAGEMode 1`).
The stars alone (`MagNoDust_*`) give g, r, i, z, J, H and K luminosity
functions that follow GAMA (Driver et al. 2012), mostly within ~0.1 dex (K
0.2-0.3 dex low at the very bright end), and the 250, 350 and 500 micron
luminosity functions follow HerMES (Vaccari et al. 2010) within their errors.
The dust dims too much: with the old 20 Myr grain-growth time
(`DustGrowthTimescale 20`) the bright end falls 0.4-0.8 dex below GAMA in the
optical and near-infrared, and 1-2 mag in the FUV and NUV (at 10^10 Msun the
median A_FUV is ~3 mag, where ~1-2 is observed), most of it in the diffuse
ISM, as the dust masses are ~0.6 dex too high. With the default 100 Myr the
dust masses match the observations and the median A_r at 10^10 Msun falls
from 1.3 to 0.8 mag, but the r-band bright end is still ~0.45 dex low: with
realistic dust, method 1 still dims SAGE26's bright galaxies too much, as its
dust surface density is ~20 times the one Trayford et al.'s relations were fitted
with. Method 2 (default dust) brings the bright ends to GAMA (r -0.02 dex, K
-0.28 of which -0.22 is already there without dust, FUV +0.16; median A_FUV
1.3 mag at 10^10 Msun) and the bright end of the total infrared luminosity
function to IRAS (Sanders et al. 2003, within 0.2 dex). Its 250 micron
luminosity function is 0.3-0.6 dex low at the bright end (0.5-0.7 with
Safarzadeh templates). The total infrared is right, so the glow of the dust-rich
galaxies is too warm: their template is picked from L_IR alone, whatever their
dust mass. Picking it from L_IR / M_dust instead (tried, not adopted) brings the
brightest bin from 0.6 to 0.4 dex low, but lowers the fainter galaxies at
160-500 micron, as the Dale et al. (2014) templates spread the dust over a wide
range of starlight intensities. In the u-r and g-r colour
distributions against SDSS (Blanton et al. 2005) the faint galaxies are too red
with dust and the bright ones lose their blue cloud; without dust the bright
ones are too blue.

**Higher redshift.** The light is validated at z = 0 and is approximate beyond
it. Mentari's authors say the same: their galaxy model is calibrated on local
galaxies only, and their far-UV is too faint at z = 2 and 3 (Triani et al.
2023). Against the median 3D-HST galaxy of the same stellar mass (Skelton et al.
2014; F606W to F160W, mini-Millennium, default dust):
- *Method 1* is within ~0.15 dex at 10^10-10^10.5 Msun over z = 1-3. At
  10^9.5-10^10 Msun it is 0.1-0.5 dex too faint, and at 10^10.5-10^11.2 Msun
  0.2-0.8 dex too bright at z = 2-3.
- *Method 2*, the better one at z = 0, dims too little: above 10^10 Msun it is
  0.1-0.4 dex too bright at z = 1 and 0.4-1.4 dex at z = 2-3, most in the
  rest-frame UV. Its median A_V there is 0.2-0.4 mag, where the 3D-HST fits have
  0.6-1.1.

Don't rely on the UV and optical light of galaxies above 10^10.5 Msun at z >= 2
with either method, and don't switch methods between redshifts: it puts a step
in any evolution.

**Beyond z = 3.** Against the rest-frame UV luminosity function (Reddy &
Steidel 2009 at z = 3; Bouwens et al. 2015 and Finkelstein et al. 2015 at
z = 4-7; GALEX FUV, mini-Millennium, method 2):
- At z = 3-5 the bright end (M_UV < -21) is 0.5-1.5 dex too high with dust.
  The stars alone (`MagNoDust`) follow the UV-SFR relation of Madau & Dickinson
  (2014), and dimming them by the observed A_1600 at their stellar mass (McLure
  et al. 2018) brings the bright end onto the data: the dust dims too little.
  Method 2's A_FUV is about half of McLure et al.'s at every mass over
  z = 1.4-5; method 1's crosses it near 10^10.5 Msun. Both use the Trayford et
  al. (2020) relations, which were derived at z = 0.1-2.
- At z >= 6 most galaxies above 10^9.5 Msun are in the FFB regime (58% at
  z = 6.2, 90% at z = 7.3) and have no cold gas or dust at output, so neither
  method dims them. The FFB papers expect little dust (Dekel et al. 2023), with
  A_UV ~ 0.5 at z ~ 10 (Li et al. 2024).

For UV work at z >= 3, start from `MagNoDust` (or `SpectrumYoung` and
`SpectrumOld`) and apply the attenuation of your choice.

**While it runs** each task prints a line as it starts (file, snapshots,
galaxies, bands) and as it ends (time); task 0 also draws a progress bar.

**Figures.** When a run has SED files, `plotting/allresults-local.py` plots the
comparisons above and, for `MentariOutput 2`, spectra, and
`plotting/allresults-history.py` the evolution of the magnitudes and L_IR;
`plotting/allresults-compare.py` does both for several runs.

**Checking a run.** `python tests/check_sed_files.py <OutputDir>` checks each
SED file (datasets, values, rows against the model file).
`tests/test_mentari_sed.sh` runs mini-Millennium with `MentariSEDOn`, checks its
files the same way and its z = 0 luminosity functions against observations.

**The tables.** `sed/data/mentari_tables.hdf5` (29 MB) holds Mentari's tables
(BC03, every filter curve, the Dale and Safarzadeh templates), packed once from
a copy of Mentari by `sed/make_mentari_tables.py`.

**By hand**, e.g. on an older run (it needs `SFHMass*` and `MHMetals*`):

```bash
python sed/mentari_sed.py output/millennium/model_0.hdf5 --level 1 --bands Sdss_r,TwoMass_Ks
```

## Binary vs HDF5 name differences

A handful of fields use different names between the two writers.
Otherwise the field set is identical:

| Binary (GALAXY_OUTPUT) | HDF5 (HDF5_GALAXY_OUTPUT) |
|------------------------|----------------------------|
| `Pos[3]` | `Posx`, `Posy`, `Posz` |
| `Vel[3]` | `Velx`, `Vely`, `Velz` |
| `Spin[3]` | `Spinx`, `Spiny`, `Spinz` |
| `DiskScaleRadius` | `DiskRadius` |
| `ICS` | `IntraClusterStars` |
| `MetalsICS` | `MetalsIntraClusterStars` |
| -- | `TaskForestNr` (HDF5 only) |

The HDF5 writer also lays out fields as struct-of-arrays (one
dataset per field), whereas the binary writer lays them out as
array-of-structs.

## Parameter -> output mapping

| Parameter | Effect on output |
|-----------|------------------|
| `OutputFormat` | Selects `sage_binary` or `sage_hdf5`. |
| `OutputDir` | Directory for the output files. |
| `FileNameGalaxies` | Filename stem; final names are `<stem>_<filenr>` (binary) or `<stem>_<filenr>.hdf5` (HDF5), plus `<stem>.hdf5` master. |
| `NumOutputs` | Number of snapshots to write, followed by a `->` line listing them in the parameter file. `-1` writes every snapshot. Each selected snap becomes either its own binary file or a `Snap_<N>` HDF5 group. |
| `CompressOutputOn` | gzip + shuffle compresses every `Snap_<N>` dataset (HDF5 only); values unchanged. |
| `OutputFields` | Writes only the listed galaxy fields (annulus, dust and ICS-channel fields included), plus `GalaxyIndex` (HDF5 only); empty writes them all. |
| `MinResolvedParticles` | Writes only galaxies whose halo has had at least this many particles at some snapshot; `0` writes them all. |
| `SaveFullSFH` | Enables the per-snapshot `SFHMassDisk` / `SFHMassBulge` 2-D HDF5 datasets. |
| `SaveFullICS` | Enables `ICS_disrupt`, `ICS_accrete`, `ICS_sum_mt` and the per-snapshot `SFHMassICSDisrupt` / `SFHMassICSAccrete` (and, with `SaveFullMH`, `MHMetalsICSDisrupt` / `MHMetalsICSAccrete`) HDF5 datasets. |
| `ConcentrationOn` | Populates the `Concentration` field (otherwise 0). |
| `CGMrecipeOn` | Populates `CGMgas`, `MetalsCGMgas`, `tcool`, `tff`, `RcoolToRvir`, `mdot_cool`, `mdot_stream`. With it off, these stay at their initialised values. `Regime` is written either way (the classifier always runs) but is only acted on when this is 1; `CoolingRate` is populated on both paths. |
| `EnhancedStarFormationOn` | Populates `FFBRegime`, and `g_max` in mode 2. |

See [`parameters.md`](parameters.md) for full parameter descriptions
and defaults.

## Where to go next

- [`getting_started.md`](getting_started.md) -- run SAGE26 and produce
  these outputs.
- [`parameters.md`](parameters.md) -- the parameter file that controls
  which fields are populated.
- [`physics/ics.md`](physics/ics.md) -- detail on the ICS assembly
  channels that feed `ICS_disrupt` / `ICS_accrete` / `ICS_sum_mt`.
- [`physics/cooling_and_heating.md`](physics/cooling_and_heating.md) --
  what `tcool`, `tff`, `Regime`, and `Cooling` /
  `Heating` actually measure.
