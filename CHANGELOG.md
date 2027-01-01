# Changelog

Notable changes to SAGE26. This file starts at the pre-release cleanup;
earlier history is in `git log`.

The cleanup pass is bound by a bit-identical output guarantee: every entry
below reproduces the committed regression baseline dataset-for-dataset unless
it says otherwise. See
[docs/developer/REGRESSION_BASELINE.md](docs/developer/REGRESSION_BASELINE.md).

## v1.3.2 -- 2027-01-01

- `mergeIntoID`: an orphan that merges into a host satellite which itself merges
  later in the same snapshot now points to the galaxy that is output, not the
  next one in the list (this could stop a run in `core_save.c`, seen on
  miniUchuu with `CGMrecipeOn 0`). Output only: galaxy properties are
  bit-identical.
- `input/miniuchuu.par`: parameter file for miniUchuu.
- `input/millennium.par`: stray output directory and optional modes reset to
  their defaults (off).
- `plotting/paper3_plots.py`: the runs, figures and numbers of SAGE26 Paper III
  (intracluster stars), including the ICS channel runs and bootstrap errors.
- Plotting scripts (`allresults-*.py`) and cluster run scripts updated.

## v1.3.1 -- 2026-12-23

- `DarkSAGEMode`: the annulus gas now always sums to `ColdGas`. Ram-pressure
  stripping that emptied the annuli left a float remainder in `ColdGas`, and
  feedback that took all of `ColdGas` left one in the annuli (mini-Millennium
  file 0, 8 snapshots: 34, 44 and 12 rows in modes 1, 2 and 3, mostly with
  one side empty); the metal sync also rescales the annulus gas to `ColdGas`.
  When stripping takes all the cold gas, exactly its metals and dust move
  (before, the annuli's sums did, which can differ). `DarkSAGEMode 1` totals
  unchanged; modes 2-3 within 0.5% at z = 0. Runs without `DarkSAGEMode` are
  bit-identical.

## v1.3.0 -- 2026-12-23

Faster `DustySAGEMode` and `DarkSAGEMode` runs, and output options for large
boxes. **The output is bit-identical** to v1.2.0 with the new options
at their defaults (checked on mini-Millennium for the base model,
`DustySAGEMode` 1 and 2, `DarkSAGEMode` 1 + `DustySAGEMode` 1 and
`DarkSAGEMode` 3 + `DustySAGEMode` 2, every field at every snapshot) except
that `DarkSAGEMode` runs change through the annulus metal and dust fix below
(galaxy totals to rounding), and `GalaxyIndex` changes for LHalo binary files
of more than a million forests (last entry).

- Speed, `DustySAGEMode`: the yields no longer set up and free a GSL spline
  for each of their 26 integrals per galaxy per substep (the same integral is
  summed as trapezoids), the stellar lifetimes and IMF weights on the fixed
  mass grids are worked out once in `dust_init()`, and mode 1 skips the
  yields when its caps would make them zero. mini-Millennium: mode 1
  82 s -> 16 s, mode 2 83 s -> 17 s (base model 10 s).
- Speed, `DarkSAGEMode`: the annulus potential `Potential[]`, splined in
  every call of `update_disc_radii()` but never read, is gone (each galaxy
  record holds N_BINS + 1 fewer floats), and the per-annulus BR06 molecular
  fraction works out the stellar scale height once per galaxy instead of
  once per annulus. mini-Millennium: `DarkSAGEMode` 1 + `DustySAGEMode` 1
  199 s -> 105 s, `DarkSAGEMode` 3 + `DustySAGEMode` 2 178 s -> 118 s.
- `OutputFields` now also covers the `DarkSAGEMode` annulus fields, the
  `DustySAGEMode` dust fields and the `SaveFullICS` channel fields: they are
  written only if listed (empty `OutputFields` still writes everything).
  With `MentariSEDOn`, `ColdDust` is kept with `ColdGas` and `DiskRadius`.
  A DarkSAGE + Dusty galaxy: 1223 -> 304 stored bytes with a nine-field list.
- New `MinResolvedParticles` (default 0): write only galaxies whose halo has
  had at least this many particles at some snapshot of its history (the new
  `PeakLen`, so stripped satellites stay). Output only; a `mergeIntoID`
  naming a galaxy left out is -1. mini-Millennium: 100 particles keeps 21%
  of the rows and the stellar mass function above ~10^9.5 Msun.
- New spectra controls for `MentariOutput 2`: `MentariSpectra` (1: the dusty
  `Spectrum` alone), `MentariSpectraMinLogMass` (spectra only for galaxies
  with at least 10^x Msun of stars, `NaN` rows below; magnitudes kept for
  all) and `MentariSpectraWaveMin`/`MentariSpectraWaveMax` (a rest-frame
  window, A). All 0 by default: the SED files are unchanged. mini-Millennium
  file 0 with `MentariSpectra 1`, 10^9.5 Msun and 900-30000 A: SED file
  1.36 GB -> 39 MB, the kept values identical.
- Fixes from a code review:
  - DarkSAGEMode annuli: no annulus holds more metals than its gas, nor
    (`DustySAGEMode 1`) more dust than its metals. The syncs to the bulk
    totals rescaled every annulus by one factor, after the yields landed
    where star formation had just taken the gas (mini-Millennium file 0,
    `DarkSAGEMode 2` + `DustySAGEMode 1`: annuli with Z > 1 2 -> 0, with dust >
    metals 76 -> 0, D/Z up to 179 before).
  - `mergeIntoID` named the next galaxy when an orphan came before its host
    in the working array (1 of 45,654 mini-Millennium mergers, at a
    snapshot not written by default).
  - GADGET-4 trees: two forests of a file could share a tree number, and so
    `GalaxyIndex`, when one ran into the next file; `frac_volume_processed`
    was too low for small trees (0.5 for one file of 2 forests).
  - A task left with no forests by the weighted distribution now stops with
    a clear error instead of failing in `malloc`.
  - With every history and annulus array off, the end of the first forest
    could free an unset pointer (`run_params` from reused memory).
  - `CoolingRate` starts at 0 for galaxies born at the first snapshot.
  - `KarpovModeOn`: the parameter comment and docs had 0 and 1 the wrong way
    round (0 is off; 1 is the Karpov et al. 2020 feedback, whose Eq. 5 form is
    still a placeholder).
  - `--check` refuses a `MentariSpectraWaveMin`/`Max` window with no
    wavelength in it; `plotting/spectra.py` reads `MentariSpectra 1` files
    and builds the spectra below `MentariSpectraMinLogMass`.
- Tests: new `tests/test_min_resolved.sh`; four spectra-control tests in
  `tests/test_mentari_sed.py`; `tests/test_output_fields.sh`
  covers the annulus and dust fields and sets `MentariICSOn 0`;
  `tests/test_compression.sh` allows the SED file's `Compressed` flag to
  differ between its two runs.
- LHalo binary trees (`lhalo_binary`, `mimic_lhalo_binary`) with more than a
  million forests in a file stopped at the first galaxy written: the fixed
  `GalaxyIndex` file factor (1e15) had no room for 1e9 IDs per forest. The
  factor is now the next power of ten that holds the largest file's forests
  (Uchuu, 8.4 million forests per file: 1e16), and the run stops at setup if
  the IDs would not fit in 64 bits. Files of up to a million forests keep
  1e15, so mini-Millennium output, `GalaxyIndex` included, is bit-identical.

## v1.2.0 -- 2026-12-22

New SED post-processing (`MentariSEDOn`, `MentariICSOn`), output and memory
options, and small fixes. **The output changes** through the ram-pressure
stripping fix below (mini-Millennium z = 0: satellite cold gas -0.23%,
stellar mass -0.003%) and, for every `DustySAGEMode >= 1` run (the default
par's mode 1 included), the new `DustGrowthTimescale` default of 100 Myr
(20 Myr before). The smaller galaxy record leaves the output bit-identical.

- Memory: the galaxy record (`struct GALAXY`) is 960 bytes instead of
  11,440. The nine per-snapshot histories (`DustSfh`, the SFH, MH and ICS
  histories) and the twelve DarkSAGE annulus arrays now live in a float
  block beside each galaxy array, sized to `LastSnapshotNr + 1` snapshots
  instead of 256 and allocated only when their switch is on
  (`DustySAGEMode`, `SaveFullSFH`/`MH`/`ICS`, `DarkSAGEMode`). The working
  galaxy array now starts at 10,000 records instead of one per halo, and
  both arrays grow by 10% when full. A forest needs about 1 KB per halo with
  everything off, so Shin-Uchuu's largest forest (126 million haloes), which
  asked for 1.4 TB per array, fits on one node. Output is bit-identical.

- Ram-pressure stripping: a satellite whose whole cold disc was stripped (its
  truncation ratchet at 0) was then immune while it stayed a satellite, even
  after cooling new gas. New cold gas is now an untruncated disc and can be
  stripped. The ratchet is also recorded when the gas removed rounds to zero,
  and a tolerance of 1e-6 disc scale lengths stops float rounding from
  stripping a sliver again at the same pressure. On mini-Millennium at z = 0,
  satellite cold gas falls by 0.23% and stellar mass by 0.003%; 2-3% of
  galaxies change. Changes the output.

- `tcool` and `tff` are reset at the start of the CGM cooling recipe, so an
  orphan holding CGM gas no longer reports an earlier snapshot's values, and
  the hot recipe resets `CoolingRate` before its early returns
  (`CGMrecipeOn 0`). Diagnostics only; mini-Millennium output is bit-identical.

- Documented as intended (code unchanged): `Rvir` and `Vvir` follow a halo
  only while its `Mvir` grows, as in SAGE, so satellite stripping uses the
  dynamical time at the last growth; and the removal of baryons from a
  shrinking halo can take gas that ram pressure stripped from satellites, and
  drops any remainder its reservoirs cannot cover. `docs/parameters.md` gives
  `RadioModeEfficiency = 0.08 h` per box (0.0584 Millennium, 0.0542 Uchuu).

- Fixed the colours of the SED files (`MentariSEDOn`): stars now have the
  metallicity they formed with, interpolated between BC03's six. They had the
  galaxy's mean so far, at the nearest of the six, so colours came out too blue
  and jumped at Z = 0.0022, 0.006 and 0.014. At z = 0, for M* > 10^9 Msun,
  g-r is redder by 0.02 mag in the median (u-r 0.05, r-K 0.13). The galaxies
  are unchanged; SED files need remaking.

- `plotting/spectra.py`: spectra of chosen galaxies (`--galaxy`), or of a type
  and stellar-mass range (`--select`, `--mstar`), at chosen redshifts (`--z`),
  one by one or as the median of the selection (`--stack`). It builds them from
  the history bins (`SaveFullSFH 1`, `SaveFullMH 1`) by Mentari's method, with
  the run's dust and `MentariSEDOn` method, and reads them instead when the SED
  files hold them (`MentariOutput 2`); the two are identical.

- New `MentariICSOn` (needs `MentariSEDOn`): the SED files also hold the light
  of the intracluster stars, `MagICS_<band>` (and `MagAppICS_<band>` with
  `MentariOutput >= 1`), from their own history bins and without dust; `NaN`
  for galaxies without ICS. Default off; the galaxy columns are unchanged.
  `tests/test_mentari_ics.sh` checks it.

- Every history toggle now works the same way: the SFH, metal and ICS history
  bins reach the model files only when their own `SaveFullSFH`, `SaveFullMH`
  or `SaveFullICS` is on (the `ICS_*` columns too). `MentariSEDOn` and
  `MentariICSOn` still have the run track what they need, but bins left out
  go to `<FileNameGalaxies>_histories_<task>.hdf5`, which is deleted once the
  SED files are written. Before, `MentariSEDOn` always wrote the SFH and
  metal bins into the model files. The SED files are unchanged; rebuilding
  spectra from a model file now needs `SaveFullSFH 1` and `SaveFullMH 1`.
  `SaveFullMH` and `SaveFullICS` need `SaveFullSFH` with Mentari on as well.
  The header's `SaveFull*` attributes record the toggles as set.

- `input/millennium_all.par` lists every parameter: the Mentari ones were
  missing. The output toggles are now together, and the Dusty-SAGE parameters
  follow `DustySAGEMode`.

- New `SFprescription 8`: H2 from the midplane pressure relation of Leroy et
  al. (2008; eqs. 9, 34 and B3), forming stars at `SfrEfficiency * H2 / t_dyn`
  as the other H2 recipes. New `H2DepletionMode 6`: their fixed H2 star
  formation efficiency, 5.25e-10 per yr (a 1.9 Gyr depletion time), for any H2
  recipe; the two together are the paper's full recipe. Both work in every
  `DarkSAGEMode`. The defaults are unchanged.

- The docs say how far the SED light can be trusted beyond z = 0, from a
  comparison with 3D-HST at z = 1-3 (`docs/outputs.md`).

- The SED post-processing (`MentariSEDOn`) keeps to one CPU per MPI task:
  the maths libraries use one thread each unless the user sets otherwise,
  where OpenBLAS started a thread per core in every task. With
  `MentariOutput 2` the spectra are written a chunk of 256 galaxies at a time
  instead of held for a whole snapshot. Peak memory per task on
  mini-Millennium: 2.4 -> 0.7 GB with spectra, 1.3 -> 0.7 GB without. The SED
  files are bit-identical (PR #52).

- `OutputFields` writes only the listed galaxy fields to the HDF5 output, plus
  `GalaxyIndex` (and `ColdGas`, `DiskRadius` with `MentariSEDOn`); empty, the
  default, writes every field as before. An unknown name stops the run.
  `tests/test_output_fields.sh` checks it. The three `allresults` scripts read
  such output, and the 8-snapshot list of `input/millennium.par`: plots that need
  a missing field are left out or empty, and the missing fields are listed.

- The README and docs say how big the outputs get: bytes per galaxy for each
  option, why the number of snapshots matters most, and how to rebuild SED
  spectra from the model file instead of writing them (`docs/outputs.md`).

- The docs add the UV luminosity function at z = 3-7: too little dust dimming
  at z = 3-5, and none for the FFB galaxies at z >= 6, which have no cold gas
  or dust at output (`docs/outputs.md`).

- The SED figures are part of the plotting scripts, drawn when a run has SED
  files: `allresults-local.py` (luminosity functions, colours, spectra),
  `allresults-history.py` (evolution) and `allresults-compare.py` (both, for
  several runs). The total infrared luminosity function is new. They replace
  `plotting/validate_seds.py`, whose file checks moved to
  `tests/check_sed_files.py`. Both local and compare also plot the H2 fraction,
  H2 / (HI + H2), against stellar mass with xGASS, xCOLD GASS and Calette et
  al. (2018).

- New `MentariSEDOn 2`: the SED post-processing with the diffuse ISM's dust
  surface density as Trayford et al. (2020) define it for the relations
  Mentari takes from them (dust within the stellar half-mass radius; Mentari
  uses all the dust within 0.5 R_d, ~20 times denser) and Dale et al. (2014)
  dust emission over the whole infrared (Mentari's own option). With the
  default dust it brings the z = 0 r, K and FUV bright ends to GAMA and the
  total infrared to IRAS; the 250 micron bright end stays 0.3-0.6 dex low.
  `MentariSEDOn 1` is unchanged. The SED file's header records the method.

- New `DustGrowthTimescale` (default 100 Myr): the grain-growth time at
  Z = 0.02 of Asano et al. (2013) eq. 20, hard-coded at their 20 Myr until now.
  With 20 Myr SAGE26's dust-to-metals ratio sits at the growth ceiling and the
  z = 0 dust masses are ~0.6 dex above the observations Triani et al. (2020)
  compare with; 100 Myr brings the dust masses, dust mass function and
  dust-to-metal ratios to them. **Changes the dust of every DustySAGEMode >= 1
  run**; the default mini-Millennium run (dust off) is unchanged (660 datasets
  bit-identical). Listed in `input/millennium_all.par`. Known tension:
  with the observed dust masses, Mentari's 250 micron luminosity function
  falls short at the bright end, and `tests/test_mentari_sed.sh` fails that
  check (~0.23 dex against 0.20).

Build provenance and an optional SED post-processing; the model and its
default galaxy output are unchanged (mini-Millennium regression baseline
bit-identical, 660 datasets).

- New `MentariSEDOn` (default 0): after the run, each task writes the light
  of its galaxies to `<FileNameGalaxies>_sed_<task>.hdf5` (absolute AB
  magnitudes with and without dust, `LIR`, dust depths), by the method of
  Mentari (Triani et al. 2020, 2023) ported into `sed/mentari_sed.py`, with
  its tables packed in `sed/data/mentari_tables.hdf5`. `MentariOutput` 1
  adds apparent magnitudes at each snapshot's redshift, 2 rest-frame spectra;
  `MentariBands` picks the filters. It needs HDF5 output, switches
  `SaveFullSFH` and `SaveFullMH` on itself, follows `CompressOutputOn`, and
  checks for a Python with numpy, h5py and scipy before reading any trees.
  Corrections to Mentari's code are listed in
  [docs/outputs.md](docs/outputs.md#sed-post-processing-mentarisedon--1-2).
  `Header/Runtime` records `MentariSEDOn`, `MentariOutput` and `MentariBands`.
- `MentariOutput 2` also writes `SpectrumYoung` and `SpectrumOld`: the light
  of the stars younger and older than 10 Myr without dust, on the same grid
  as `Spectrum`, so the dust can be redone (Charlot & Fall 2000, with
  `TauV_BC`, `TauV_ISM` and `EtaISM`) or left out after the run.
- The SED post-processing reports as it runs: each task prints a line as it
  starts and ends, and task 0 draws a progress bar.
- `tests/check_sed_files.py` checks the SED files, and the plotting scripts
  (see above) compare the z = 0 luminosity functions (FUV to K with GAMA,
  250-500 micron with HerMES) and the u-r and g-r colour distributions (SDSS)
  with observations; `tests/test_mentari_sed.sh` runs the check on
  mini-Millennium. Observations in `data/lf2/` and `data/Colours/`.
- The docs' account of mini-Millennium is corrected: the stars alone follow
  GAMA, but Mentari's dust dims the bright end 0.4-0.8 dex in the optical and
  near-infrared, not only in the UV.
- Fix: no negative light from rounding. Where a galaxy formed no stars
  lately, the interpolation of its cumulative mass onto BC03's ages left
  ~1e-16 of rounding, so `SpectrumYoung` could dip slightly below zero
  (to -2e-5 against 2e8); mass formed per step is now clipped at zero.
- `Header/Misc/git_SHA_reference` is now `git rev-parse HEAD`, with `-dirty`
  appended when `src/` or the `Makefile` differ from that commit. Previously
  it had no dirty flag, and because objects only rebuild when their source
  changes, a binary could keep the SHA of an older checkout.
  `save_gals_hdf5.o` now depends on a build-info stamp (`src/.build_info`,
  ignored by git), so a new commit rebuilds it without `make clean`.
- New `Header/Misc/sage26_version` attribute with the release number, read
  from `CITATION.cff`. `sage_version` and `sage_data_version` stay at the
  sage-model format value `1.00`.

## v1.1.2 -- 2026-12-13

Output and input options only; **the model and its default output are
unchanged** (mini-Millennium regression baseline bit-identical).

- New `CompressOutputOn` (default 0): 1 writes every HDF5 galaxy dataset
  with gzip (level 4) + shuffle. Lossless; h5py and the HDF5 library read the
  files as before, and the 8192-row chunks are kept. The history arrays
  (`SaveFullSFH`/`MH`/`ICS`) are mostly empty bins: a mini-Millennium run with
  every history on shrinks 535 MB -> 54 MB (10x), and with the DarkSAGE and
  Dusty annulus arrays on as well 850 MB -> 255 MB (3.3x). 1 with
  `sage_binary` output, or an HDF5 library without zlib, stops the run.
  `tests/test_compression.sh` checks that every dataset and attribute is
  identical with and without it.
- GADGET-4 reader: reads GADGET-4's single-file `trees.hdf5` (falls back from
  `trees.0.hdf5`), converts the stored HDF5 types on read (64-bit IDs, double
  precision builds), and reads the int64 `SubhaloNr` correctly. Galaxy output
  unchanged.
- `ABSOLUTEMAXSNAPS` 200 -> 256: trees with up to 255 snapshots.

## v1.1.1 -- 2026-12-11

Reverts one model change of v1.1.0: the feedback-free-burst (FFB) path keeps
the v1.0.1 feedback, the model of SAGE26 Paper II. The stars are capped at
ColdGas only, the reheated mass eta * stars sets the lift cost of the SN
ejection as it stands, and the reheated mass is clamped afterwards to the
cold gas the burst leaves; there is no stars + reheated balance, by design.
The code comment and `docs/physics/starformation_and_feedback.md` now explain
why. Against v1.1.0 on mini-Millennium: stellar mass +24% at z = 7.3, +11% at
z = 6.2, < 0.4% below z = 3; cosmic SFR density +14% at z = 7.3. All other
v1.1.0 changes are kept.

## v1.1.0 -- 2026-12-11

Bug fixes from the second Mimic review of v1.0.1, two new options and a new
default for satellite stripping. **The model and its output change**; Paper I
and Paper II were run with v1.0.x. Effects quoted are for mini-Millennium.

### Model changes (default output)

- Satellite stripping is time-based: each substep removes
  1 - exp(-dt / t_dyn) of a satellite's baryon excess, with its own
  Rvir/Vvir, so stripping no longer depends on the substep count or the
  snapshot cadence (it was excess/N per substep, ~64% per snapshot).
- New `RamPressureStrippingOn` (default 1): Gunn & Gott (1972) stripping of
  satellites' cold gas by the host's HotGas (isothermal) and CGMgas
  (Carr et al. 2023 profile); bulk exponential disc in DarkSAGEMode 0-1
  (mode 1 stays identical to mode 0), per annulus as in DarkSage in modes 2-3.
- FFB bursts compute the SN ejection from the reheated mass actually removed
  (z = 7.3: M* -19%, SFRD -12%; < 0.4% below z = 3). Reverted in v1.1.1.
- The CGM cooling time and the hot-halo cooling density carry their factor
  1/h (CGM t_cool +0.13 dex, r_cool -0.07 dex; z = 0 M* -1.4%).
- The Bondi-Hoyle radio-mode rate carries its factor 1/h;
  `RadioModeEfficiency` in the shipped par files is 0.0584 (= 0.08 h), which
  reproduces the previous calibration exactly.
- Orphans of a merged Type 1 go to the FoF central (3 events); one
  morphology test per merger for the satellite's disk stars; FFB
  classification for centrals only; the ionisation cut applies to H1 after
  merger bursts; instability bursts split their yield independently of
  ThreshMajorMerger; galaxies born at the first snapshot get a zero interval.
- Round-off conservation: emptied reservoirs hand over all their metals (no
  negative MetalsColdGas), stripping credits the metals debited, quasar winds
  clear H2/HI, `dT` is a double.

### Diagnostics and metadata

- `CoolingRate` is true Msun/Gyr (values fall by h); `mdot_cool`/`mdot_stream`
  are the applied rates; `RcoolToRvir` is -1 outside the hot path; `SfrDiskZ`
  is gas-weighted per bin; the NFW concentration inversion no longer locks to
  c = 1; merger times, Spin, r_heat, SFH and tcool descriptions corrected;
  binary `TimeOfInfall` is a snapshot number.

### New options and output

- `SaveFullICS` (needs `SaveFullSFH`): per-snapshot ICS histories by channel,
  `SFHMassICSDisrupt` / `SFHMassICSAccrete` (and their metals with
  `SaveFullMH`). `ICS_disrupt`, `ICS_accrete` and `ICS_sum_mt` are now written
  to HDF5 only with `SaveFullICS` (the binary layout is unchanged).
- `input/millennium.par` writes the SAGE16 snapshot list
  (63 37 32 27 23 20 18 16) and no per-snapshot histories.

### Plotting and documentation

- Plotting defects fixed in `allresults-local/-history/-compare.py`; the
  history scripts handle runs that write only some snapshots.
- Physics and output documentation corrected (reincorporation constant
  354.53 km/s, stripping, SFH bins, FFB differences, regime behaviour).

## v1.0.1 -- 2026-12-08

Documentation and metadata only; the model and its output are unchanged from
v1.0.0. First release archived on Zenodo.

- `CITATION.cff`: version and release date updated.
- `README.md`: acknowledgement section removed.
- `.gitignore`: local editor entries moved out of the repository.

## v1.0.0 -- 2026-11-27

First formal release, the model of the resubmitted SAGE26 Paper I (ApJS) and
Paper II. The model is frozen at this release: no changes to the physics,
parameters or output; later releases fix only bugs that break mass
conservation, documentation or plotting. The model is unchanged from v0.98.1
(output is bit-identical).

### Plotting

- `paper2_plots.py`: one resolution cut throughout, haloes with `Len >= 20`.
  Fig 4 (`SFE_FFB`) no longer also requires Mvir >= 20 particle masses, and the
  z = 0 survivor count applies the same cut. The numbers report gives
  eps_SFE as percentages (medians, 16-84% ranges, fractions above 5% and 10%,
  above and below the threshold mass, and the per-halo enhancement over the
  same haloes without the efficient mode).
- `paper2_plots.py`: Fig 5 histogram transparency adjusted so FFB and MBK25
  bars stay visible; Fig 5 also writes `FFBPropertiesContours_Combined`, SFR
  and Z* against Mvir as number-density contours.
- `paper1_plots.py`: the mass-loading figure starts both axes at
  log10 V_vir = 1.4, with the legends moved to the upper left.
- `CITATION.cff` gives version 1.0.0.

## v0.98.1 -- 2026-11-26

### One regime draw per galaxy (changes output)

- The CGM/hot and FFB classifications compare a uniform draw with a sigmoid
  in halo mass (Dekel & Birnboim 2006 shock mass; Li et al. 2024 eq. 3; the
  Boylan-Kolchin 2025 log-normal concentration). Up to v0.98 the draw was fresh
  every snapshot, so a central near the threshold changed regime at a rate
  2P(1-P) per snapshot (up to 47% of snapshot steps on mini-Millennium)
  whatever its mass did, and the rate depended on the snapshot spacing. Each
  CGM/hot change moved 0.2-0.6 of its f_b Mvir between `HotGas` and `CGMgas`.
- A galaxy now keeps one draw of each kind from creation
  (`set_fixed_regime_draws()`, hashed from the creating halo's `MostBoundID`
  and snapshot). Each halo has its own threshold mass (and BK25 concentration
  quantile); across the population the thresholds follow the same sigmoid, so
  the fraction in each regime at fixed (Mvir, z) is unchanged. The halo is
  still re-tested every snapshot and changes regime when its mass crosses its
  own threshold.
- On mini-Millennium: CGM/hot changes per step at Mvir = 10^11.4-12.3 fall from
  0.224 to 0.034; Li+24 FFB changes near the threshold from 0.395 to 0.096, and
  FFB episodes last 3.9 snapshots on average instead of 1.4. The SMF, SFRD and
  FFB fractions are unchanged within the noise; quenching starts at lower halo
  mass (central quiescent fraction at Mvir = 10^12: 0.27 -> 0.56).
- `RegimeDrawFixed` and `FFBDrawFixed`, briefly available on a development
  branch, are removed: their setting 1 is now the only behaviour, and runs made
  with them set to 1 are reproduced exactly. `determine_and_store_ffb_regime()`
  no longer takes a snapshot argument.
- Regression baselines re-captured.

### Plotting

- `plotting/paper1_plots.py` and `plotting/paper2_plots.py` reproduce the
  figures and quoted numbers of SAGE26 Papers I and II. Both are self-contained
  (they need only the runs and `data/`), read each model file once in parallel
  (4 workers by default) and write to `<run>/paper1/` and `<run>/paper2/`;
  `--box big` selects the full 500 Mpc/h runs.
- `paper_plots.py`, `ablation_series.py` and the other one-off scripts are no
  longer distributed; `plotting/` keeps the `allresults-*` exploration scripts
  and the two paper scripts.

## v0.98 -- 2026-11-24

### No radio mode in the CGM regime; no Rvir cap on r_heat (changes output)

- With `CGMrecipeOn 1`, `cooling_recipe_cgm()` no longer runs the radio
  mode: it neither reads nor writes `r_heat`, the entropy floor of a hot
  atmosphere, which a CGM-regime (Regime 0) halo lacks. `r_heat` keeps its
  last hot-regime value. The recipe used to run the `r_heat` ratchet against
  `rcool` pinned at `Rvir`; a reservoir-capped heating that passes a quarter
  of the cooling sends `r_heat` to `Rvir`, and since `r_heat` only moves
  outwards the halo stopped cooling for good. On Millennium at z = 0 that
  locked out 5/23/47/70% of Regime 0 centrals at `Mvir` = 10^10.5/11/11.5/
  11.75 Msun, about half of the quenched centrals at M* = 10^8.5-10.5.
- The hot-regime cap of `r_heat` at `Rvir` is gone, so the hot regime is
  SAGE16's radio mode. The cap came with the `rcool <= Rvir` cap of 2026-07,
  which was removed in 2026-09.
- On mini-Millennium at z = 0 the quiescent fraction at M* = 10^9.5 falls
  from 0.24 to 0.08, the number of galaxies above M* = 10^10.5 rises by 20%
  and the stellar mass density by 20%, the SMF knee moves towards Baldry et
  al. (2008), and the cosmic SFR density rises by 0.15 dex at z = 0, fading
  to no change by z ~ 5. The excess over the observed SMF at z = 1.4-3
  grows. The model has not been recalibrated.
- The experimental `RheatFix` parameter (branch `exp-rheat-hot-only`) is not
  kept; this is its option 2. Output is bit-identical to it.

### UseM200c parameter (new toggle, default off)

- With `UseM200c 1` the Consistent-Trees readers (ASCII and HDF5) take
  `M200c` as the halo mass instead of Rockstar's Bryan & Norman (1998)
  `mvir`, so `Mvir` matches the 200 rho_crit virial radius SAGE computes.
  A halo with no positive `M200c` (a few-particle halo, 0.7% of microUchuu
  haloes) keeps its `mvir`; ASCII trees without an `M200c` column print a
  warning and use `mvir`. The L-Halo, Mimic, Genesis and Gadget-4 readers
  already give M200c, so the parameter changes nothing there.
- On microUchuu, 1 lowers halo masses by 0.06 dex at z = 0 and 0.02-0.03 dex
  at z >= 1, and the cosmic SFR density by 0.02-0.05 dex; the z = 0 stellar
  mass function moves by at most 0.04 dex.
- `UseM200c` is written to the HDF5 header (`Header/Runtime`). At the default
  every dataset is bit-identical (Millennium regression; microUchuu, 25200
  datasets).

### Mimic L-Halo tree reader (new TreeType)

- `TreeType mimic_lhalo_binary` reads the L-Halo binary trees written by
  Mimic's tree converter (`src/io/read_tree_mimic_lhalo_binary.c`): the
  classic L-Halo header followed by an 88-byte halo record that stores
  `M_Crit200` in Msun/h and an already-specific `Spin`, and lacks
  `M_Mean200`, `M_TopHat`, `SubhaloIndex` and `SubHalfMass`. Each record is
  converted to `struct halo_data`, the mass scaled to 10^10 Msun/h and the
  absent fields set to -1. Ported from the Mimic team's branch
  `dev-mimic-lhalo-reader` on sage-home/SAGE26.
- The `lhalo_binary` setup pass is shared through
  `setup_forests_io_lht_binary_recsize()`, and both readers now refuse a file
  whose size is not header plus one record per halo, or whose per-forest
  halo counts are negative or do not sum to the header total.
- `input/shin-uchuu/shin-uchuu.a_list` holds the 70 Shin-Uchuu snapshot
  scale factors.
- Output of the existing readers is unchanged (Millennium regression baseline
  bit-identical).

## v0.95 -- 2026-11-21

### Merger gas joins the target's regime reservoir (changes output)

- With `CGMrecipeOn 1`, `add_galaxies_together()` now adds the satellite's
  `HotGas` and `CGMgas` (with metals and dust) to the reservoir of the
  target's regime: `HotGas` for Regime 1, `CGMgas` for Regime 0, as stripping
  and infall already do. It used to add `CGMgas` to `CGMgas` whatever the
  regime. A hot-regime central holding that CGM ran the secondary CGM
  cooling recipe, whose AGN step sets `r_heat` against `rcool = Rvir`; a
  small reservoir is always out-heated, so `r_heat` jumped to `Rvir` and,
  as `r_heat` only moves outwards, the halo never cooled again.
- The effect grows with resolution, since smaller satellites bring smaller
  CGM packets. Reported on Shin-Uchuu, where nearly all centrals above
  10^12.5 Msun had stopped cooling by z = 3. In Millennium and microUchuu
  about 1% of hot-regime centrals above 10^12.5 Msun had `r_heat` pinned at
  `Rvir` (none after the fix); the z = 0 stellar mass function and
  stellar-halo mass relation barely change.
- As a safeguard, the CGM recipe no longer sets `r_heat` in a Regime 1 halo
  that holds hot gas; `do_AGN_heating()` already sets it against the hot
  halo's `rcool`. Output is bit-identical (Millennium; microUchuu, 25200
  datasets), since after the merger fix such haloes carry no CGM.

### Millennium particle mass (changes output)

- `PartMass` in `input/millennium.par` and `input/millennium_all.par` is now
  Millennium's 0.0860657 (10^10 Msun/h), not 0.086, which made particle-count
  masses 0.08% low. Output is not bit-identical to earlier runs; the
  regression baseline needs recapturing.
- Output attributes: `TimeOfInfall` is described as a snapshot number
  (unitless, previously labelled Myr), and `Concentration`'s description names
  the method for each `ConcentrationOn`. Values are unchanged.
- `tcool` in Regime 1 was written about 14,000 times too large: the hot-halo
  path converted code time to Gyr with an inverted factor and a stray 1e10/h.
  It now uses the CGM path's conversion, so Regime 1 holds `Rvir/Vvir` in
  Gyr/h. `tcool` and `tff` are labelled Gyr/h (both were in Gyr/h, labelled
  Gyr). Only the `tcool` dataset changes (Millennium file 0, 5632 datasets).

### RheatMode parameter removed

- The experimental `RheatMode` toggle (r_heat relaxation and the Croton et
  al. 2016 eqs. 18-20 order) is gone; its default, mode 0, is the model:
  `r_heat` only moves outwards and the heating is measured against the
  suppressed cooling. `RheatMode` is no longer read or written to the HDF5
  header; a parameter file that sets it is rejected as an unknown key.
  Output is bit-identical to the default.

### input/millennium_all.par lists every parameter

- Added `MergerTimeFactor`, `ConcentrationScatter` and
  `DustGrowthMaxDtoZ`, at their code defaults. `docs/parameters.md` now gives
  `MergerTimeFactor`'s default as 2.0, as in the code.

### RadioModeBHaccretionMassUncapped output (new dataset)

- Radio-mode accretion is capped so that the heating never exceeds the
  cooling, so once `r_heat >= r_cool` a black hole accretes nothing in radio
  mode; at z=0 on Millennium 87% of centrals above 10^12.5 Msun have
  `RadioModeBHaccretionMass` = 0 and none reach a radio-loud jet power. The
  new dataset records the accretion before that cap (the recipe's rate,
  Eddington- and reservoir-limited) as a jet-power diagnostic. It feeds no
  recipe: every existing dataset is bit-identical.

### ConcentrationScatter parameter

- The log-normal scatter in halo concentration for the BK25 threshold
  (`EnhancedStarFormationOn = 2`) was fixed at σ_ln c = 0.2 in the code; it is
  now the parameter `ConcentrationScatter` (default 0.2), so the width of the
  transition can be varied without a rebuild. At the default the output is
  bit-identical.

### H1gas within the cold gas's hydrogen (H1gas not bit-identical)

- After star formation, feedback and black-hole accretion take cold gas,
  `H2gas` and `H1gas` were each capped at 0.74 ColdGas, so their sum could
  exceed the hydrogen (3% of galaxies at z=0, 72% at z~5). `H2gas` is still
  capped first and is unchanged; `H1gas` now takes the hydrogen left
  (`clamp_phases_to_hydrogen()`). Only `H1gas` (and `DiscHI`) change; it feeds
  no other recipe, so every other output is bit-identical. Median `H1gas`
  falls by up to 15% at z~2 and more at z~5 in small galaxies; z=0 HI mass
  functions and fractions are unchanged.

### Radially resolved discs (DarkSAGEMode)

- New `DarkSAGEMode` (default 0): galaxies carry their gas and stellar discs in
  30 annuli of specific angular momentum, following DarkSage (Stevens et al.
  2016, 2024): rotation-curve radii, gas and stellar spins, precession, cooling
  and merger gas placed by j, per-annulus H2, star formation and instability.
  Mode 1 shares SAGE26's bulk recipes over the annuli and keeps SAGE26's
  `DiskScaleRadius`, so its output is identical to SAGE26; mode 2 measures
  `DiskScaleRadius` from the annuli; mode 3 also evaluates the star-formation
  law per annulus.
  New outputs: `DiscRadii`, `DiscVcirc`, `DiscGas`, `DiscGasMetals`,
  `DiscStars`, `DiscStarsMetals`, `DiscH2`, `DiscHI`, `DiscSFR`,
  `VelDispStars`, spins, bulge dispersions, disc scale and half-mass radii.
- New `ConcentrationOn = 4` (Dutton & Macciò 2014, DarkSage) and
  `H2DepletionMode = 5` (DarkSage, M_H2 / 2.30 Gyr).
- With `DarkSAGEMode = 0` the output is bit-identical to before.

### Dust (DustySAGEMode)

- New `DustySAGEMode` (default 0): cold, hot, CGM and ejected dust following
  Dusty-SAGE (Triani et al. 2020), with delayed AGB and SNII yields, grain
  growth, SN destruction and thermal sputtering. Mode 1 keeps SAGE26's metals
  unchanged (every non-dust output bit-identical to mode 0); mode 2 replaces
  SAGE26's metal production with the delayed yields and holds dust outside
  the metals. Several source bugs are fixed; see
  `docs/physics/darksage_and_dust.md`.
- New parameters `DustSNIIYields`, `DustSNIaYields`, `DustBinaryFraction`;
  new outputs `ColdDust`, `HotDust`, `CGMDust`, `EjectedDust`,
  `DustFormationRate`, `DustGrowthRate`, `DustDestructionRate`, and
  `DiscDust` when `DarkSAGEMode` is also on.
- With `DustySAGEMode = 0` the output is bit-identical to before.

### Stellar metallicity histories

- New `SaveFullMH` toggle (default 0, needs `SaveFullSFH = 1`) writes
  `MHMetalsDisk` and `MHMetalsBulge`, the metal mass in the stars of each
  `SFHMassDisk`/`SFHMassBulge` bin. Output only: the existing datasets are
  bit-identical.

### Quasar burst timing

- New output field `TimeOfLastQuasarBurst`, the lookback time of the last
  quasar-mode accretion from either a merger or a disk instability. It is
  meaningful to the snapshot interval, not to the substep. Output only: the
  existing datasets are bit-identical.

## v0.9 -- 2026-10-27

### Reproducible regime draws (not bit-identical)

- The CGM/hot classification now draws from a hash of the halo's MostBoundID
  and the snapshot, as the FFB classification already did, instead of the
  global `rand()` stream. Each classification has its own hash stream, so a
  halo's CGM/hot and FFB draws are independent. The same trees give the same
  output on every run, and changing the substep count or other physics no
  longer reshuffles which haloes land either side of the thresholds.
- FFB draws are unchanged. CGM/hot draws are a new Monte Carlo realisation,
  so outputs differ from the previous baseline.
- `rand()` is no longer called anywhere in the model; the discarded draws in
  `init_galaxy()` and `determine_and_store_ffb_regime()` are gone.


### Removed and renamed parameters (breaking)

The release build carries only the prescriptions the papers use. Switches that
selected alternatives are gone, along with the parameters that only those
alternatives read.

**An unrecognised tag is a startup error.** A parameter file written against
an earlier version aborts with `Tag 'X' not allowed or multiply defined` until
the removed lines are deleted. The same names are also gone from the
`Header/Runtime` attributes of the HDF5 output.

[docs/parameters.md](docs/parameters.md#removed-parameters) has the full table
of what each one became.

Renamed:

- `FeedbackFreeModeOn` -> `EnhancedStarFormationOn`, reduced from twelve modes
  to three: `0` off, `1` Li+24 mass threshold with their eq. 3 sigmoid, `2`
  Boylan-Kolchin 2025 acceleration threshold with log-normal concentration
  scatter. Old mode 4 is the new mode 2; old modes 2, 3, 5, 6, 7 and 8-11 are
  gone.
- `FFBMaxEfficiency` -> `EnhancedSFEfficiency` (still tunable).

Hardcoded to their published values, and the switch removed:

- `ColdStreamCeilingOn` -- Dekel & Birnboim (2006) eq. 39 is the only
  cold-stream prescription.
- `TrackICSAssembly` -- ICS assembly history is always accumulated.
- `FFBIgnoreRegime` -- the FFB criteria always apply, whatever the halo regime.
- `RegimeRandomMode`, `FFBRandomMode` -- both draws are always fresh each
  snapshot.
- `SNEnergyConservationOn` -- the supernova energy bound is always applied to
  both the reheating and the ejection term.

Moved to named constants in the source, cited at their definition:

- `StreamMassFactor`, `StreamThresholdWidthDex`, `GasDiskRadiusFactor`,
  `MaxSNEnergyCoupling`, `FFBConcSigma`, `FFBThresholdSlope`,
  `RedshiftPowerLawExponent`.

Removed outright with the Dekel+23 shell and disc FFB criteria:

- `FFBFeedbackDelayMyr`, `FFBCloudClumping`, `FFBCloudClumpingDisk`,
  `FFBStreamRadiusFraction`, `FFBShellSoundSpeedKms`, `FFBToomreQ`,
  `FFBSigmaCritMsunPc2`, `StreamZCritWidth`.

### Removed API

- `calculate_gmax_BK25()` (the old FFB mode 2/3 implementation) is gone from
  `model_regimes.h`.
- `determine_and_store_ffb_regime()` no longer takes `infallingGas` and `dt`;
  they were only read by the removed Dekel+23 criteria.

### Removed galaxy fields

- `FFBRandom` and `RegimeRandom` are gone from `struct GALAXY`. They were never
  written to output.

### Fixed

- `docs/parameters.md` and `README.md` documented `H2DiskAreaOption` as taking
  1/2/3; the code accepts 0/1/2, so the documented meaning of the default was
  wrong by one.
- Two merger-timescale unit tests asserted a positive merger time against a
  value that was identically zero, because their fixtures never set
  `MergerTimeFactor`.
- `MergerTimeFactor` was missing from the parameter reference.
- This file did not exist, so the `docs/changelog.md` Sphinx include was broken.
