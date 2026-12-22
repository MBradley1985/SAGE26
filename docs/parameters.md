# SAGE26 Parameter Reference

This document is the canonical reference for every parameter accepted by SAGE26
parameter files (`input/*.par`). Parameter files are parsed by
[`src/core_read_parameter_file.c`](../src/core_read_parameter_file.c).

**Syntax:** `ParameterName  value  % optional comment`

Lines beginning with `%` are comments. Required parameters must be present;
optional parameters take the listed default if omitted.

---

## Output

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `FileNameGalaxies` | string | yes | — | Base name for output files (e.g. `model` → `model_0.hdf5`). |
| `OutputDir` | string | yes | — | Directory for galaxy output. Created if absent. |
| `OutputFormat` | string | no | `sage_hdf5` | `sage_hdf5`, `sage_binary`, or `lhalo_binary_output`. The last converts any supported input tree format to lhalo-binary and writes no galaxy catalogue. |
| `NumOutputs` | int | no | `-1` | Number of snapshot outputs; `-1` = all snapshots. |
| `SaveFullSFH` | 0/1 | no | `0` | Store per-snapshot SFR history arrays (`SFHMassDisk`, `SFHMassBulge`). |
| `SaveFullMH` | 0/1 | no | `0` | Store the metal mass in the stars of each SFH bin (`MHMetalsDisk`, `MHMetalsBulge`). Needs `SaveFullSFH = 1`. |
| `RamPressureStrippingOn` | 0/1 | no | `1` | Gunn & Gott (1972) ram-pressure stripping of satellites' cold gas by the host's hot-phase gas (`HotGas` in its isothermal profile, `CGMgas` in the Carr et al. 2023 profile). With `DarkSAGEMode` 0-1 the satellite's disc is the bulk exponential disc (mode 1 takes the gas from the outermost annuli and stays identical to mode 0); with `DarkSAGEMode` 2-3 the criterion is applied per annulus, as in DarkSage. See `docs/physics/infall.md`. The excess-baryon stripping of satellites is always the time-based `1 - exp(-dt / t_dyn,sat)` scheme. |
| `SaveFullICS` | 0/1 | no | `0` | Store the ICS assembly outputs `ICS_disrupt`, `ICS_accrete` and `ICS_sum_mt`, and the channel histories per SFH bin (`SFHMassICSDisrupt`, `SFHMassICSAccrete`), and with `SaveFullMH = 1` their metals (`MHMetalsICSDisrupt`, `MHMetalsICSAccrete`). Built from the disk and bulge histories of disrupted satellites. Needs `SaveFullSFH = 1`. |
| `CompressOutputOn` | 0/1 | no | `0` | Compress every galaxy dataset of the HDF5 output with gzip (level 4) and the shuffle filter. Lossless: the values are identical, and h5py and the HDF5 library read the files as before. Histories (`SaveFullSFH`/`MH`/`ICS`) and the DarkSAGE/Dusty annulus arrays are mostly empty bins and shrink most; on mini-Millennium with every history on the files are ~10x smaller, at a few per cent extra run time. Needs `OutputFormat sage_hdf5` and an HDF5 library with zlib. Recommended for large boxes and full-history runs. |
| `OutputFields` | string | no | empty | Comma-separated galaxy fields to write (no spaces), e.g. `StellarMass,Mvir,Type`. Empty or absent writes every field. `GalaxyIndex` is always written, and with `MentariSEDOn` so are `ColdGas`, `DiskRadius` and (with `DustySAGEMode`) `ColdDust`, which the SED post-processing reads. The names are the datasets of a `Snap_<N>` group; an unknown name stops the run. The `DarkSAGEMode` annulus fields (`DiscGas`, ...), the `DustySAGEMode` dust fields and the `SaveFullICS` channel fields are written only if listed (and their option is on); the history arrays (`SFHMass*`, `MHMetals*`) keep their own switches. Needs `OutputFormat sage_hdf5`. |
| `MinResolvedParticles` | integer >= 0 | no | `0` | Write only galaxies whose halo has had at least this many particles at some snapshot of its history (`PeakLen`, the largest `Len` so far; a satellite keeps the peak of the halo it had before infall). `0` writes every galaxy. Output only: the model runs as without it, and the galaxies written have the same values. A `mergeIntoID` naming a galaxy left out is `-1`. Recorded as `Header/Runtime/MinResolvedParticles` when on. |
| `MentariSEDOn` | 0-2 | no | `0` | After the run, each task writes the light of its galaxies to `<FileNameGalaxies>_sed_<task>.hdf5`. 1: Mentari's method; 2: the same with the diffuse ISM's dust surface density as Trayford et al. (2020) define it and Dale et al. (2014) dust emission over the whole infrared, which matches the z = 0 UV to near-infrared luminosity functions. By Mentari's method (Triani et al. 2020, 2023; `sed/mentari_sed.py`, see [outputs](outputs.md#sed-post-processing-mentarisedon--1-2)). Needs `OutputFormat sage_hdf5`; switches `SaveFullSFH` and `SaveFullMH` on itself. Dust needs `DustySAGEMode >= 1`. SAGE26 finds the first `python3`/`python` on the `PATH` with numpy, h5py and scipy, and checks the bands, before it reads any trees. The star-formation and metal histories it needs are tracked for it; they reach the model files only with `SaveFullSFH`/`SaveFullMH`, and otherwise go to `<FileNameGalaxies>_histories_<task>.hdf5`, which is deleted once the SED files are written. |
| `MentariICSOn` | 0/1 | no | `0` | The SED files also hold the light of the intracluster stars, from their history bins and without dust (they lie outside the gas): `MagICS_<band>`, and `MagAppICS_<band>` with `MentariOutput >= 1`; `NaN` for galaxies without ICS. Needs `MentariSEDOn`. The ICS bins are tracked for it and reach the model files only with `SaveFullICS = 1`. |
| `MentariOutput` | 0-2 | no | `0` | What the SED files hold. 0: absolute AB magnitudes with and without dust, `LIR` and the dust depths; 1: also apparent magnitudes at each snapshot's redshift; 2: also each galaxy's rest-frame spectra, through the dust and without it (young and old stars), ~7000 wavelengths each (large). |
| `MentariSpectra` | 0/1 | no | `0` | With `MentariOutput 2`: 0 writes `Spectrum`, `SpectrumYoung` and `SpectrumOld`; 1 writes `Spectrum` alone (a third of the size; the dust can then not be redone). |
| `MentariSpectraMinLogMass` | log10 Msun | no | `0` | With `MentariOutput 2`: spectra only for galaxies with at least 10^x Msun of stars (`StellarMass`); the others' rows are `NaN`, which gzip stores in almost no space. Magnitudes are kept for every galaxy. 0: every galaxy. |
| `MentariSpectraWaveMin`, `MentariSpectraWaveMax` | A (rest frame) | no | `0` | With `MentariOutput 2`: keep only this rest-frame window of `Wavelength` and the spectra, e.g. 900 and 30000 for the UV to near-infrared. 0: no limit on that side. |
| `MentariBands` | string | no | (empty) | Filter names separated by commas, no spaces, e.g. `Sdss_r,TwoMass_Ks`, from Mentari's filter list (the groups of `sed/data/mentari_tables.hdf5`). Empty: GALEX FUV/NUV, SDSS ugriz, 2MASS JHKs, WISE W1-W4, PACS 70/100/160 and SPIRE 250/350/500. |
| `UseM200c` | 0/1 | no | `0` | Halo mass definition for Consistent-Trees input. 0: `Mvir` is the trees' own `mvir` (Rockstar's Bryan & Norman 1998 virial mass). 1: `Mvir` is the trees' `M200c`, matching the 200 rho_crit virial radius SAGE computes (a halo with no positive `M200c` keeps `mvir`; without an `M200c` column a warning is printed and `mvir` is used). The other readers already give M200c, so it changes nothing there. On microUchuu, 1 lowers halo masses by 0.06 dex at z = 0 and 0.02-0.03 dex at z >= 1, and the cosmic SFR density by 0.02-0.05 dex. |

---

## Simulation

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `TreeType` | string | yes | — | Merger tree format: `lhalo_binary`, `mimic_lhalo_binary` (L-Halo header with Mimic's 88-byte record), `lhalo_hdf5`, `consistent_trees_ascii`, `consistent_trees_hdf5`, `genesis_hdf5`, `gadget4_hdf5`. |
| `TreeName` | string | yes | — | Tree file basename (files are named `TreeName.N`). |
| `SimulationDir` | string | yes | — | Directory containing tree files. |
| `FileWithSnapList` | string | yes | — | File listing snapshot scale factors, one per line. |
| `FirstFile` | int | yes | — | First tree file index to process. |
| `LastFile` | int | yes | — | Last tree file index to process (inclusive). |
| `NumSimulationTreeFiles` | int | yes | — | Total number of tree files (may differ from FirstFile–LastFile range). |
| `LastSnapshotNr` | int | yes | — | Index of the final snapshot in the tree files. |
| `Omega` | double | yes | — | Matter density parameter Ω_m. |
| `OmegaLambda` | double | yes | — | Dark energy density parameter Ω_Λ. |
| `BaryonFrac` | double | yes | — | Universal baryon fraction f_b = Ω_b / Ω_m. |
| `Hubble_h` | double | yes | — | Dimensionless Hubble parameter h (H₀ = 100 h km/s/Mpc). |
| `PartMass` | double | yes | — | N-body particle mass in 10¹⁰ M_sun/h. |
| `BoxSize` | double | yes | — | Simulation box side length in Mpc/h. |

---

## Units

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `UnitLength_in_cm` | double | yes | — | 1 internal length unit in cm. Typically `3.08568e+24` (= Mpc/h). |
| `UnitMass_in_g` | double | yes | — | 1 internal mass unit in g. Typically `1.989e+43` (= 10¹⁰ M_sun). |
| `UnitVelocity_in_cm_per_s` | double | yes | — | 1 internal velocity unit in cm/s. Typically `100000` (= km/s). |

---

## Physics switches

| Parameter | Type | No | Default | Values and meaning |
|-----------|------|----|---------|-------------------|
| `SFprescription` | int | no | `1` | Star formation prescription: 0=Croton+06; 1=Blitz & Rosolowsky 06 H₂; 2=Somerville+25 SFR; 3=Somerville+25 SFR+H₂; 4=Krumholz & Dekel 12; 5=KMT 09; 6=Krumholz 13; 7=Gnedin & Draine 14; 8=Leroy+08 H₂. |
| `AGNrecipeOn` | int | no | `2` | AGN feedback: 0=off; 1=empirical; 2=Bondi-Hoyle; 3=cold cloud accretion. |
| `SupernovaRecipeOn` | 0/1 | no | `1` | SN feedback: 0=off; 1=Croton+16 reheating/ejection (FIRE scaling with FIREmodeOn; per annulus in DarkSAGEMode). |
| `ReionizationOn` | 0/1 | no | `1` | Reionization suppression of infall: 0=off; 1=Kravtsov+04 analytic fit. |
| `DiskInstabilityOn` | 0/1 | no | `1` | Disk instability: 0=off; 1=Toomre criterion drives bulge and BH growth. |
| `CGMrecipeOn` | 0/1 | no | `1` | Two-regime CGM model: 0=off (classical C16 cooling only, including its rapid cold-accretion branch at `r_cool > R_vir`); 1=on. |
| `KarpovModeOn` | 0/1 | no | `0` | 0: off. 1: with `SupernovaRecipeOn 1`, the supernova feedback of Karpov et al. (2020): the reheated mass is the per-SN cooling mass and the ejected mass the per-SN momentum over `Vvir`, both from the disc gas density and metallicity (floored at `Z/Z_sun = 0.01`). The form of their Eq. 5 in the code is a placeholder, not yet checked against the paper. |
| `FIREmodeOn` | 0/1 | no | `1` | FIRE stellar feedback: 0=off; 1=on. |
| `EnhancedStarFormationOn` | int | no | `1` | Feedback-free burst (FFB) galaxies: 0=off; 1=Li+24 mass threshold with their eq. 3 sigmoid, so a halo is FFB with probability `f_ffb(Mvir, z)`; 2=Boylan-Kolchin (2025) acceleration threshold `g_max > g_crit`, with log-normal scatter applied to the halo concentration. Both apply to centrals regardless of the halo's CGM/hot regime, and both take a fresh draw each snapshot from a hash of the halo's MostBoundID and the snapshot, so classifications are reproducible run to run. See [Star formation and feedback](physics/starformation_and_feedback.md). |
| `ConcentrationOn` | int | no | `3` | Halo concentration method: 0=off; 1=Ishiyama+21 table; 2=V_max/V_vir; 3=V_max/V_vir with infall freeze for satellites; 4=DarkSAGE (Dutton & Macciò 2014 with the Di Cintio et al. 2014 baryonic factor; the DarkSAGEMode disc always uses this). |
| `BulgeSizeOn` | int | no | `3` | Bulge radius model: 0=off; 1=Shen+2003 eq.33; 2=Shen+2003 eq.32; 3=Tonini+2016 (separate merger and instability channels, mass-weighted average). |
| `StarburstColdGasOn` | 0/1 | no | `1` | Include cold gas contribution during merger starbursts. |
| `H2DepletionMode` | 0-6 | no | `0` | Cold-gas fixes (see `investigation/gas_metals/README.md`). 0: off. 1-6: every H2 prescription (SFprescription 1, 3-8) forms stars at SFR = M_mol / t_dep (M_mol = H2gas / 0.74, helium included) instead of its efficiency x H2 / t_dyn law; nothing else changes. t_dep is: 1: t_dep = 1 Gyr (Lagos+18 Table 3 default nu_SF = 1 Gyr^-1). 2: Krumholz, McKee & Tumlinson (2009) eq. 10, t_dep = 2.6 Gyr (Sigma_gas/85 Msun pc^-2)^(+-0.33). 3: Krumholz (2013) eqs. 15-16, t_dep = t_ff/eps_ff, t_ff = pi^(1/4)/sqrt(8) sigma_g/(G (Sigma_GMC^3 Sigma_gas)^(1/4)), sigma_g = 8 km/s, Sigma_GMC = 85 Msun pc^-2, eps_ff = 0.01. 4: Krumholz, Dekel & McKee (2012) eqs. 2, 4, 8, 9, t_dep = min(t_ff,GMC, t_ff,T)/eps_ff with t_ff,GMC as in 3 and t_ff,T = sqrt(3 pi^2 Q^2 / (32 (beta+1) phi_P)) / Omega, Q = 1, beta = 0, phi_P = 3, Omega = Vmax/r. 5: DarkSage (Stevens et al. 2024 eq. 63), SFR = M_H2 / 2.30 Gyr (the DarkSage source value of eps_H2, after Bigiel et al. 2011). 6: Leroy et al. (2008) sec. 6, SFE(H2) = 5.25e-10 yr^-1, t_dep = 1.9 Gyr. Modes 1, 5 and 6 are constants; modes 2-4 are evaluated per annulus and need H2RadialIntegrationOn = 1 (also in DarkSAGEMode 1-2, which run the bulk recipes), except in DarkSAGEMode 3, where the disc annuli are used instead. |
| `DarkSAGEMode` | 0-3 | no | `0` | Radially resolved discs on top of the SAGE26 recipes (DarkSage structure: 30 annuli in specific angular momentum mapped through the rotation curve, gas and stellar spins, precession, merger gas placed by j, radial intrahalo stars). 0: off, output identical to SAGE26. 1: SAGE26's bulk recipes run unchanged and are shared over the annuli (star formation and H2 by the same law evaluated per annulus, the instability's gas and stars taken from the annuli the Toomre Q marks unstable, and gas and stars still unstable after that moved to the neighbouring annuli with the disc's angular momentum kept, as in DarkSage; cooling by j); the annuli sum to the bulk, and `DiskScaleRadius` stays at SAGE26's halo-spin value, so every shared output is identical to SAGE26 and the annuli only resolve it. 2: as 1, but `DiskScaleRadius` is measured from the annuli, J_disc / (2 M_disc V_disc) with V_disc the disc's own rotation speed, i.e. half the mass-weighted mean radius of gas and disc stars; this is the one change to SAGE26's physics. 3: as 2, and the star-formation law is evaluated on each annulus's own surface density, the galaxy totals being the sums. In all, SAGE26 sets the instability, cooling, merger and feedback-free-burst masses. See [Outputs](outputs.md#darksagemode-annuli-darksagemode--1) and [the physics notes](physics/darksage_and_dust.md). |
| `DustySAGEMode` | 0-2 | no | `0` | Dust in the cold, hot, CGM and ejected gas, following Dusty-SAGE (Triani et al. 2020): production by AGB stars and SNII from delayed element yields (Karakas 2010; Woosley & Weaver 1995 or Nomoto et al. 2006; SNIa from Iwamoto et al. 1999 or Seitenzahl et al. 2013) with Popping et al. (2017) condensation, grain growth in molecular gas and SN destruction (Asano et al. 2013), and thermal sputtering in the hot gas of centrals and satellites (Popping et al. 2017). Grain growth needs H2, so it is off with `SFprescription` 0 or 2, which do not track H2. With `DarkSAGEMode` on, the cold dust is carried by the annuli (`DiscDust`): it moves with the annulus gas, the yields go where stars are forming, and grain growth and SN destruction follow each annulus's gas, metals, H2 and star formation (DarkSAGEMode 1-2 share SAGE26's galaxy-wide rates over the annuli; mode 3 sums the annuli's own). Dust moves with the gas everywhere SAGE26 moves gas. 0: off, output identical to SAGE26. 1: passive -- SAGE26's metals are unchanged (every other output identical to mode 0), dust is part of them, and its production is capped by the metals SAGE26 made. 2: Dusty-SAGE's delayed yields replace SAGE26's metal production (`Yield` is not used) and dust is held outside `MetalsColdGas`; the cooling metallicity includes the halo's dust. |
| `DustSNIIYields` | 0/1 | no | `0` | DustySAGEMode SNII yields: 0 = Woosley & Weaver (1995); 1 = Nomoto et al. (2006). |
| `DustSNIaYields` | 0/1 | no | `0` | DustySAGEMode SNIa yields: 0 = Iwamoto et al. (1999); 1 = Seitenzahl et al. (2013). |
| `DustGrowthMaxDtoZ` | float | no | `0.5` | DustySAGEMode: grain growth stops at this dust-to-metals ratio, dD/dt = (1 - D / (f Z_metals)) f_H2 D / tau_acc. 0.5 is where the Dusty-SAGE source's growth stops (it limits growth by the gas-phase metals); 1 is Asano et al. (2013) as written, which takes the dust towards all the metals above ~Zsun (dust-to-metals 0.8-0.9). Must be in (0, 1]. |
| `DustGrowthTimescale` | float | no | `100` | DustySAGEMode: the grain-growth time tau_0 [Myr] at Z = 0.02, tau_acc = tau_0 x 0.02 / Z (Asano et al. 2013 eq. 20; Triani et al. 2020 eq. 13). Asano et al. and Triani et al. use 20 Myr (0.1 micron grains in clouds of 100 cm^-3 at 50 K), which saturates SAGE26's dust-to-metals ratio at the ceiling; 100 brings the z = 0 dust masses, dust mass function and dust-to-metal ratios to the observations Triani et al. compare with (Remy-Ruyer et al. 2014; Santini et al. 2014; Nersesian et al. 2019; Vlahakis et al. 2005; Dunne et al. 2011). Must be > 0. |
| `DustBinaryFraction` | float | no | `0.1` | DustySAGEMode: fraction of 3-16 Msun stars in binaries that end as SNIa (Dusty-SAGE). |

---


## FFB parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `EnhancedSFEfficiency` | double | no | `0.2` | Maximum star formation efficiency during FFB bursts. `0.2` matches observations; `1.0` is the theoretical maximum. |
| `ConcentrationScatter` | double | no | `0.2` | Log-normal scatter σ in ln(c) applied to each halo's Ishiyama+21 concentration for the BK25 threshold (`EnhancedStarFormationOn = 2`); sets the width of the transition. `0.2` is the spread for relaxed haloes (Jing 2000); `0` gives a sharp threshold. |

---

## H₂ star formation parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `H2DiskAreaOption` | int | no | `1` | Disk area for H₂ surface density: 0=π r_s²; 1=π (3 r_s)²; 2=2π r_s² (central Σ₀). |
| `H2RadialIntegrationOn` | 0/1 | no | `1` | Use radial ring integration for H₂ fraction (more accurate, slower). |
| `H2RadialNBins` | int | no | `25` | Number of radial bins for the ring integration. |
| `H2RadialRMaxFactor` | double | no | `5.0` | Outer integration radius as a multiple of the disk scale radius. |

---

## Model parameters

### Star formation

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `SfrEfficiency` | dimensionless | `0.05` | Cold/H2 gas consumption efficiency per dynamical time. Used by SFprescription 0, 1, 4, 5, 7, 8 unconditionally, and by 6 (K13) only in the single-slab path (`H2RadialIntegrationOn=0`). Unused by 2 and 3 (Somerville+25 use their own density-modulated `epsilon_cl`) and by 6 in the radial path (uses the K13 local depletion time natively). |
| `RecycleFraction` | dimensionless | `0.43` | Fraction of stellar mass instantaneously recycled to cold gas. |
| `Yield` | dimensionless | `0.025` | Fraction of stellar mass returned as metals. |
| `FracZleaveDisk` | dimensionless | `0.0` | Fraction of newly produced metals transferred directly to hot gas. |

### Supernova feedback

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `FeedbackReheatingEpsilon` | dimensionless | `2.9` | Mass of cold gas reheated per unit of stellar mass formed (Martin 1999). |
| `FeedbackEjectionEfficiency` | dimensionless | `0.3` | Fraction of SN energy deposited into hot gas for ejection. |
| `EnergySN` | erg | `1.0e51` | Energy per supernova event. |
| `EtaSN` | M_sun⁻¹ | `5.0e-3` | Number of supernovae per solar mass of stars formed. |

### AGN feedback

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `RadioModeEfficiency` | dimensionless | `0.08` | AGN radio-mode efficiency. With `AGNrecipeOn = 2` it scales the Bondi-Hoyle accretion rate, which after v1.0.1 carries the factor `1/h` its units require; the shipped `input/millennium.par` therefore uses `0.0584 = 0.08 * 0.73`, which reproduces the earlier calibration. A Bondi run with another parameter file needs `0.08 * h` for the same behaviour: each box uses `0.08` times its own `h`, e.g. `0.0584` for Millennium (h = 0.73) and `0.0542` for the Uchuu boxes (h = 0.6774); boxes are not calibrated separately. With `AGNrecipeOn = 1` (no h factor involved) the default `0.08` applies unchanged. |
| `QuasarModeEfficiency` | dimensionless | `0.005` | AGN quasar-mode wind heating efficiency (AGNrecipeOn > 0). |
| `BlackHoleGrowthRate` | dimensionless | `0.015` | Fraction of cold gas accreted onto the BH during mergers (AGNrecipeOn > 0). |

### Mergers

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `ThreshMajorMerger` | dimensionless | `0.3` | Mass ratio above which a merger is classified as major. |
| `ThresholdSatDisruption` | dimensionless | `1.0` | M_vir-to-baryonic mass ratio below which a satellite is disrupted rather than merged. |
| `MergerTimeFactor` | dimensionless | `2.0` (the published value) | Scales the Binney & Tremaine (1987) dynamical-friction merger timescale. It also sets how accreted stellar mass splits between the intracluster component and the BCG: when a satellite's subhalo is lost from the tree, its stars go to the ICS if the clock is still running (`MergTime > 0`) and onto the central if it has expired. |

### Gas cycling

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `ReIncorporationFactor` | dimensionless | `0.19` | Scales the reincorporation velocity threshold: `Vcrit = 354.53 km/s * ReIncorporationFactor`, so it is not a mass fraction despite the name. Reincorporation runs only where `Vvir > Vcrit`, at a rate `(Vvir/Vcrit - 1) * EjectedMass / t_dyn`. The `354.53 = V_SN/sqrt(2)` follows from `V_SN = sqrt(eta_SN * E_SN) = 501.38 km/s` with `eta_SN = 5e-3 Msun^-1` and `E_SN = 1e51 erg` (Paper I eq. 11, which quotes it as 501 km/s). An earlier version used `V_SN = 630 km/s`, giving `445.48`, and `0.15` was fitted against that; `0.19` restores the same effective threshold (`445.48*0.15 = 66.8` vs `354.53*0.19 = 67.4 km/s`) with the correct `V_SN`. |

### Cooling and cold streams

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `MShockMsun` | Msun | `6.0e11` | Dekel & Birnboim (2006) virial-shock stability mass. Used twice: it sets the CGM/hot regime classification in `determine_and_store_regime()`, and it sets the cold-stream criterion in `cooling_recipe_hot()`. Both must see the same value, so change it here rather than in either site. |

### Reionization

| Parameter | — | Default | Description |
|-----------|---|---------|-------------|
| `Reionization_z0` | — | `8.0` | Characteristic redshift for reionization suppression (Kravtsov+04). |
| `Reionization_zr` | — | `7.0` | Width parameter for reionization suppression. |

See the **FFB parameters** section above for `EnhancedSFEfficiency`.

---

## Numerical time resolution

The per-snapshot physics loop (cooling, star formation, feedback) is integrated
with an *adaptive* number of sub-timesteps: the count scales with `deltaT / t_dyn`,
so a snapshot interval spanning several halo dynamical times is resolved with more
substeps (bounded by a `STEPS` floor and a `MAX_STEPS` cap). Tying the effective
resolution to `t_dyn` rather than the raw snapshot cadence is what lets one
calibration transfer across simulations with different output spacing.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `SubstepResolution` | double | `1.0` | Runtime multiplier on the adaptive-substep floor **and** cap. **Calibration-locked numerical knob, not a physics choice** — the model is calibrated at `1.0`; do not change it for science runs without recalibrating. Coarse steps over-cool (cooling outruns the AGN `r_heat` response before it can react), so raising the resolution lowers the massive-end SMF and total stellar mass. The shift from `1.0` to fully converged is only **~0.1 dex** at the massive end (within typical observational SMF scatter), but runtime grows **~linearly** with the substep count. Use higher values only for deliberate convergence / resolution studies. Note that the reported `SfrDisk`/`SfrBulge` are normalised by the substep count actually integrated (`SubstepsUsed`), not by `STEPS`; before September 2026 they were divided by `STEPS`, which scaled the reported SFR by `effective_steps/STEPS` and made this knob useless for convergence testing. The CGM/hot and FFB draws are keyed on the halo and snapshot, so changing the substep count does not change which haloes are classified as hot or FFB. |

**Convergence note.** The substep dependence is a long-standing property of SAGE's
cooling/feedback operator-splitting (it is present, and slightly *stronger*, with
the classic `CGMrecipeOn=0` cooling), not something introduced by the two-regime
CGM physics. Because the effect is only ~0.1 dex on the SMF, the calibrated `1.0` model
sits within observational constraints; a converged model would need at most a light
retune and would show more simulation-consistent behaviour, at higher compute cost.

---

## MPI forest distribution

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `ForestDistributionScheme` | string | no | `generic_power_in_nhalos` | How forests are distributed over MPI tasks: `uniform_in_forests`, `linear_in_nhalos`, `quadratic_in_nhalos`, `exponent_in_nhalos`, `generic_power_in_nhalos`. |
| `ExponentForestDistributionScheme` | double | no | `0.7` | Exponent for `exponent_in_nhalos` or `generic_power_in_nhalos` schemes. |

---

## Removed parameters

SAGE26 was developed with a wide set of switches so alternative prescriptions
could be compared. For release, the prescriptions the papers use are the only
ones the code carries, and their parameters are gone.

**An unrecognised tag is a startup error, not a warning.** A parameter file
written against an earlier version will abort with
`Tag 'X' not allowed or multiply defined` until the lines below are deleted.

Values that are still meaningful physical constants now live as named
constants in the source, cited at their definition. They are listed here so a
reader who goes looking for a knob can find where it went.

| Removed parameter | Fate |
|---|---|
| `ColdStreamCeilingOn` | Dekel & Birnboim (2006) eq. 39 (the former mode 1) is the only cold-stream prescription. |
| `StreamMassFactor` | `DB06_STREAM_MASS_FACTOR = 3.0` in [`src/model_cooling_heating.c`](../src/model_cooling_heating.c). |
| `StreamThresholdWidthDex` | `STREAM_THRESHOLD_WIDTH_DEX = 0.15` in [`src/model_cooling_heating.c`](../src/model_cooling_heating.c). |
| `StreamZCritWidth` | Removed with the smoothed-gate modes. |
| `TrackICSAssembly` | Always on: `ICS_disrupt`, `ICS_accrete` and `ICS_sum_mt` are always accumulated. |
| `GasDiskRadiusFactor` | `GAS_DISK_RADIUS_FACTOR = 1.0` in [`src/model_starformation_and_feedback.c`](../src/model_starformation_and_feedback.c). |
| `FeedbackFreeModeOn` | Renamed `EnhancedStarFormationOn`, with modes reduced to 0/1/2. The old mode 4 (BK25 with log-normal concentration scatter) is now mode 2; old modes 2, 3, 5, 6, 7 and 8-11 are gone. |
| `FFBMaxEfficiency` | Renamed `EnhancedSFEfficiency`. Still tunable. |
| `FFBConcSigma` | `FFB_CONC_SIGMA = 0.2` in [`src/model_regimes.c`](../src/model_regimes.c). |
| `FFBThresholdSlope` | `FFB_THRESHOLD_SLOPE = -6.2` in [`src/model_regimes.c`](../src/model_regimes.c). |
| `FFBIgnoreRegime` | Always on: the FFB criteria apply whatever the halo's CGM/hot regime. |
| `FFBRandomMode` | Always one draw per galaxy, set when it forms (since v0.98.1; a fresh draw each snapshot before). |
| `RegimeRandomMode` | Always one draw per galaxy, set when it forms (since v0.98.1; a fresh draw each snapshot before). |
| `RegimeDrawFixed`, `FFBDrawFixed` | Removed in v0.98.1: their setting 1, one draw per galaxy, is now the only behaviour. |
| `FFBFeedbackDelayMyr`, `FFBCloudClumping`, `FFBCloudClumpingDisk`, `FFBStreamRadiusFraction`, `FFBShellSoundSpeedKms`, `FFBToomreQ`, `FFBSigmaCritMsunPc2` | Removed with the Dekel+23 shell and disc criteria (old FFB modes 8-11). |
| `SNEnergyConservationOn` | Always on: both the reheating and the ejection term are bounded by the supernova energy available. |
| `MaxSNEnergyCoupling` | `MAX_SN_ENERGY_COUPLING = 2.0` in [`src/model_misc.h`](../src/model_misc.h). |
| `RedshiftPowerLawExponent` | `FIRE_REDSHIFT_EXPONENT = 1.25`, defined in both [`src/model_starformation_and_feedback.c`](../src/model_starformation_and_feedback.c) and [`src/model_mergers.c`](../src/model_mergers.c). |

The same names are also gone from the `Header/Runtime` attributes of the HDF5
output, which records tunable parameters. Analysis scripts that read them
should use the constants above instead.
