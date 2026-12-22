#!/usr/bin/env python3
"""
mentari_sed.py -- the light of SAGE26 galaxies, by Mentari's method.

Post-processing for MentariSEDOn: reads a SAGE26 HDF5 output file
(model_N.hdf5) and writes the galaxies' magnitudes to a new file beside it
(model_sed_N.hdf5), the same Snap_N groups in the same row order.

The method is Mentari's (Triani, Croton & Sinha 2020, Proc. IAU Symp. 341,
119; Triani et al. 2023, MNRAS 519, 2500), taken from its code:

  stars      Bruzual & Charlot (2003) populations, Chabrier IMF, from each
             galaxy's cumulative mass formed and metals interpolated onto
             BC03's 221 ages (generate_SED)
  dust       Charlot & Fall (2000): stars younger than 10 Myr behind their
             birth clouds (Lagos et al. 2019) and all stars behind the
             diffuse ISM, its depth and slope from Trayford et al. (2020)
             with their scatter (compute_attenuation_parameters,
             prescription 0), from the run's ColdDust (DustySAGEMode)
  dust glow  the absorbed light re-emitted as a Dale et al. (2014) template
             (Marcillac et al. 2006 choice) and, in the far-infrared, a
             Safarzadeh et al. (2016) template (combine_Dale_SUNRISE)
  magnitudes AB, photon counting (compute_mab): absolute at 10 pc, and
             apparent at the snapshot's redshift

Where SAGE26 departs from Mentari's code:
  - Ages from the run's own snapshot list and cosmology, the stars' ages
    counted from the snapshot (Mentari: 13.6098 Gyr, from z = 0).
  - Histories from SAGE26's SFH bins (SFHMass*, MHMetals*), the mass that
    survives recycling turned back into mass formed (/ (1 - R)), from the
    Big Bang so the first bin is kept.
  - Stars have the metallicity they formed with, interpolated between BC03's 6
    (Mentari: the galaxy's mean so far, at the nearest of the 6, which made
    colours too blue and jump where the nearest one changes).
  - Apparent magnitudes divide the flux by (1 + z) and use the run's
    cosmology.
  - eta_ISM_up's lost minus signs restored (0.91 -> -0.91, ...).
  - The Dale et al. (2014) templates are lambda L_lambda: divided by lambda
    before they are scaled to L_IR (Mentari uses them as L_lambda).
  - Each galaxy's random draws (Mentari's dust scatter and inclinations)
    come from its GalaxyIndex, so they do not depend on how a run is split.
  - The tables are packed once by make_mentari_tables.py (float32 BC03;
    the GALEX NUV, WFC3IR F110W and WFPC2 F300W filter rows corrected).

Method 2 (MentariSEDOn = 2) changes one thing: the diffuse ISM's dust surface
density is computed as Trayford et al. (2020, eq. 4) define it for the tau and eta
relations Mentari takes from them, the dust within the stellar half-mass radius
R_e over 2 pi R_e^2 (R_e = 1.68 R_d for an exponential disc, holding half its
dust), seen at Mentari's random inclination.  Mentari puts all the dust within
0.5 R_d (Triani et al. 2023), ~20 times Trayford's surface density.  Method 2
also re-emits the absorbed light as a Dale et al. (2014) template over the whole
infrared (Mentari's add_IR_Dale, its model 2), where method 1 switches to a
Safarzadeh et al. (2016) template beyond 30 micron (its model 1).

Run: python sed/mentari_sed.py output/millennium/model_0.hdf5
     [--level 0|1|2] [--bands Sdss_r,TwoMass_Ks] [--alist file]

SAGE26 -- released under MIT (see LICENSE).
"""

import argparse
import functools
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# SAGE26 runs one of these per MPI task, so each keeps to one CPU: left alone,
# OpenBLAS starts a thread per core in every task.  Set before numpy loads;
# a value already set is kept.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import h5py
import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "data" / "mentari_tables.hdf5"

TIME_BC = 1e7          # yr: stars younger than this are in their birth clouds
L_SUN = 3.839e33       # erg/s, Mentari's
C_ANG = 2.9979e18      # A/s, Mentari's
PC_CM = 3.0856e18      # cm, Mentari's
GYR_H = 9.7779222      # Gyr: 1/H0 for H0 = 100 km/s/Mpc
CHUNK = 256            # galaxies at a time: bounds the (n, 7000) spectra
SPEC_ROWS = 32         # galaxies per HDF5 chunk of the spectra (CHUNK is a multiple)
# Apple's BLAS raises divide/overflow/invalid flags in matrix products of
# finite numbers whose results are finite (and equal einsum's); the products
# below are done without those warnings.
QUIET = dict(divide="ignore", over="ignore", invalid="ignore")
GZIP_LEVEL = 4         # as SAGE26's own output with CompressOutputOn

DEFAULT_BANDS = (
    "GALEX_FUV", "GALEX_NUV",
    "Sdss_u", "Sdss_g", "Sdss_r", "Sdss_i", "Sdss_z",
    "TwoMass_J", "TwoMass_H", "TwoMass_Ks",
    "WISE_W1", "WISE_W2", "WISE_W3", "WISE_W4",
    "PACS_70um", "PACS_100um", "PACS_160um",
    "SPIRE_250um", "SPIRE_350um", "SPIRE_500um",
)

# Mentari's dust (compute_tauBC_Trayford, compute_tauISM_Trayford,
# compute_etaISM_Trayford): Lagos et al. (2019) birth clouds, Trayford et
# al. (2020) ISM depth and slope ranges against log dust surface density.
FDUST_MW, Z_SUN, SIGMA_MW = 0.33, 0.0189, 85.0   # -, -, Msun/pc^2
ETA_BC = -1.3
EDGE_ON = 7.3                                      # disc radius / thickness
SIGMA_TAU = np.array([4.088, 4.351, 4.579, 4.823, 5.057, 5.292, 5.528, 5.765,
                      6.001, 6.234, 6.470, 6.704, 6.941, 7.177, 7.416])
TAU_UP = np.array([0.06, 0.105, 0.132, 0.211, 0.29, 0.435, 0.607, 0.805,
                   1.003, 1.241, 1.426, 1.664, 1.849, 1.967, 2.099])
TAU_DOWN = np.array([0.013, 0.026, 0.052, 0.092, 0.145, 0.237, 0.356, 0.528,
                     0.699, 0.898, 1.056, 1.162, 1.281, 1.347, 1.598])
SIGMA_ETA = np.array([4.116, 4.354, 4.588, 4.822, 5.061, 5.293, 5.533, 5.763,
                      6.003, 6.236, 6.469, 6.706, 6.943, 7.181, 7.411])
ETA_ISM_DOWN = np.array([-2.12, -1.96, -1.71, -1.64, -1.5, -1.32, -1.16, -0.99,
                         -0.84, -0.74, -0.68, -0.606, -0.5, -0.42, -0.4])
ETA_ISM_UP = np.array([-1.08, -1.049, -1.016, -0.96, -0.91, -0.803, -0.696,
                       -0.58, -0.508, -0.41, -0.37, -0.327, -0.237, -0.172,
                       -0.196])  # Mentari has 0.91 ... 0.196: lost minus signs

# Where the diffuse ISM's dust sits: Mentari spreads all of it within 0.5 R_d (Triani et al. 2023,
# r_0.5,dust = 0.16 x 3 R_d); method 2 takes Trayford et al.'s (2020) surface density, the dust
# within the stellar half-mass radius R_e, which for an exponential disc is 1.68 R_d and holds
# half of it.
R_DUST_MENTARI = 0.5
R_E_OVER_R_D = 1.68
DUST_INSIDE_RE = 0.5

# Each galaxy's draws, in Mentari's order: the birth clouds' inclination,
# the ISM's inclination (for its depth), the depth, the inclination again
# (for the slope), the slope.
N_DRAWS = 5


# -- Tables -----------------------------------------------------------------

@functools.cache
def tables():
    """Mentari's tables, as packed by make_mentari_tables.py."""
    with h5py.File(TABLES, "r") as f:
        b, d, s = f["bc03"], f["dale"], f["safarzadeh"]
        dale_lam = d["wave_micron"][:] * 1e4
        dale_spec = 10.0 ** d["log_spec"][:]  # lambda L_lambda
        t = SimpleNamespace(
            age=b["age_yr"][:], wave=b["wave_A"][:], lum=b["lum"][:].astype(np.float64),
            z=b["Z"][:],
            filters={k: (g["wave_A"][:], g["response"][:]) for k, g in f["filters"].items()},
            dale_lam=dale_lam, dale_llambda=dale_spec / dale_lam, log_fnu=d["log_fnu_60_100"][:],
            sun_lir=s["log_lir"][:], sun_md=s["log_mdust"][:], sun_sed=s["sed"][:],
            sun_lam=s["wave_micron"][:] * 1e4,
        )
    return t


# -- Cosmology ----------------------------------------------------------------

def _e(a, om, ol):
    return np.sqrt(om / a**3 + (1.0 - om - ol) / a**2 + ol)


def age_gyr(a, h, om, ol):
    """Age of the universe (Gyr) at each scale factor a."""
    f = lambda x: 1.0 / (x * _e(x, om, ol))  # noqa: E731
    return np.array([integrate.quad(f, 0.0, ai, epsabs=0, epsrel=1e-10)[0]
                     for ai in np.atleast_1d(a)]) * GYR_H / h


def luminosity_distance_pc(z, h, om, ol):
    """Mentari's luminosity_distance (pc), in the run's cosmology."""
    dh = C_ANG / 1.0e13 / (100.0 * h) * 1.0e6
    ok = 1.0 - om - ol
    dc = dh * integrate.quad(lambda x: (om * (1 + x)**3 + ok * (1 + x)**2 + ol)**-0.5,
                             0.0, z, epsrel=1e-4)[0]
    if ok > 0:
        dm = dh * np.sinh(dc / dh * np.sqrt(ok)) / np.sqrt(ok)
    elif ok < 0:
        dm = dh * np.sin(dc / dh * np.sqrt(-ok)) / np.sqrt(-ok)
    else:
        dm = dc
    return dm * (1 + z)


# -- Stars ------------------------------------------------------------------

def histories(sfh, mh, a_list, snap, h, om, ol):
    """Lookback times (yr, the Big Bang first), cumulative mass formed and
    cumulative metallicity (n, snap + 2) at a snapshot, from SFH bins of
    mass formed (n, >= snap + 1) and their metals.  Bin k holds the stars
    formed in the step ending at snapshot k."""
    t = age_gyr(a_list[: snap + 1], h, om, ol)
    mass = np.cumsum(sfh[:, : snap + 1], axis=1)
    metals = np.cumsum(mh[:, : snap + 1], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(mass > 0, metals / mass, 0.0)
    lookback = np.r_[t[-1], t[-1] - t] * 1e9
    return lookback, np.c_[np.zeros(len(mass)), mass], np.c_[z[:, :1], z]


def _interp_rows(x, xp, fp):
    """np.interp(x, xp, row) for every row of fp (n, len(xp))."""
    a = np.array([np.interp(x, xp, e) for e in np.eye(len(xp))])
    with np.errstate(**QUIET):
        return fp @ a


def bc03_steps(lookback, mass, metal):
    """Mass formed between each pair of BC03 ages (n, 220) and the
    metallicity it formed with, from the cumulative mass formed and its mean
    metallicity."""
    t = tables()
    order = np.argsort(lookback, kind="stable")
    xp = np.asarray(lookback, float)[order]
    m = _interp_rows(t.age, xp, np.asarray(mass, float)[:, order])
    mz = _interp_rows(t.age, xp, (np.asarray(mass, float) * metal)[:, order])
    # The cumulative mass never falls, so no step forms negative mass: where
    # it is flat the matrix interpolation leaves ~1e-16 of rounding either way.
    dm = np.maximum(m[:, :-1] - m[:, 1:], 0.0)
    return dm, np.maximum(mz[:, :-1] - mz[:, 1:], 0.0) / np.where(dm > 0, dm, 1.0)


def stellar(lookback, mass, metal):
    """generate_SED's starlight (L_sun / A), split into the stars in their
    birth clouds (younger than TIME_BC) and the rest: (young, old)."""
    t = tables()
    dm, z = bc03_steps(lookback, mass, metal)
    # Each step's place on BC03's metallicities, in log Z (held at the ends)
    pos = np.interp(np.log10(np.maximum(z, t.z[0])), np.log10(t.z), np.arange(len(t.z)))
    young = t.age[:-1] < TIME_BC
    out = [np.zeros((len(dm), len(t.wave))) for _ in range(2)]
    for j in range(t.lum.shape[0]):
        w = dm * np.maximum(1.0 - np.abs(pos - j), 0.0)
        if w.any():
            with np.errstate(**QUIET):
                out[0] += w[:, young] @ t.lum[j][:-1][young]
                out[1] += w[:, ~young] @ t.lum[j][:-1][~young]
    return out[0], out[1]


# -- Dust -------------------------------------------------------------------

def _splitmix(x):
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & mask
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask
    return x ^ (x >> np.uint64(31))


def uniforms(keys, n_draws):
    """(n, n_draws) uniform draws in [0, 1), each galaxy's own from its key."""
    k = np.asarray(keys).astype(np.uint64)
    with np.errstate(over="ignore"):
        cols = [_splitmix(_splitmix(k) + np.uint64(c + 1)) for c in range(n_draws)]
    return (np.stack(cols, 1) >> np.uint64(11)).astype(float) / 2.0**53


def _area(rad, u):
    """Mentari's compute_area: the disc seen at inclination u * pi / 2."""
    edge = rad / EDGE_ON
    return 2 * np.pi * rad * (np.sin(u * np.pi / 2) * (rad - edge) + edge)


def attenuation(dust, gas, radius_mpc, keys, method=1):
    """Mentari's compute_attenuation_parameters, prescription 0:
    (tau_BC, eta_BC, tau_ISM, eta_ISM) of each galaxy, from its cold dust
    and gas (Msun) and disc scale radius (Mpc).  No dust, no attenuation.
    method 2: the ISM's dust surface density as Trayford et al. (2020) define it."""
    dust, gas, rad = (np.asarray(x, float) for x in (dust, gas, radius_mpc))
    n = len(dust)
    tau_bc, tau_ism, eta_ism = np.zeros(n), np.zeros(n), np.zeros(n)
    eta_bc = np.full(n, ETA_BC)
    w = (dust > 0) & (gas > 0) & (rad > 0)
    if not w.any():
        return tau_bc, eta_bc, tau_ism, eta_ism
    u = uniforms(np.asarray(keys)[w], N_DRAWS)
    d, g, r = dust[w], gas[w], rad[w]
    # Birth clouds (pc): Sigma_gas at least the Milky Way's clouds'.
    sigma_gas = np.maximum(g / _area(0.5 * r * 1e6, u[:, 0]), SIGMA_MW)
    tau_bc[w] = (d / g) * sigma_gas / (FDUST_MW * Z_SUN * SIGMA_MW)
    # Diffuse ISM (kpc): depth and slope drawn within Trayford's ranges.
    r_ism, d_ism = (R_E_OVER_R_D * r, DUST_INSIDE_RE * d) if method == 2 else (R_DUST_MENTARI * r, d)
    sig = np.log10(d_ism / _area(r_ism * 1e3, u[:, 1]))
    lo, hi = np.interp(sig, SIGMA_TAU, TAU_DOWN), np.interp(sig, SIGMA_TAU, TAU_UP)
    tau_ism[w] = lo + (hi - lo) * u[:, 2]
    sig = np.log10(d_ism / _area(r_ism * 1e3, u[:, 3]))
    up, dn = np.interp(sig, SIGMA_ETA, ETA_ISM_UP), np.interp(sig, SIGMA_ETA, ETA_ISM_DOWN)
    lo, hi = np.minimum(up, dn), np.maximum(up, dn)
    eta_ism[w] = lo + (hi - lo) * u[:, 4]
    return tau_bc, eta_bc, tau_ism, eta_ism


def _tau(tau_v, eta, wave):
    """Mentari's compute_tau: tau_V (lambda / 5500 A)^eta, (n, n_wave)."""
    return np.asarray(tau_v, float)[:, None] * (wave[None, :] / 5500.0) ** np.asarray(eta, float)[:, None]


def dimmed(wave, young, old, tau_bc, eta_bc, tau_ism, eta_ism):
    """The starlight through the dust: the young stars behind their clouds
    and the ISM, the rest behind the ISM."""
    t_ism = _tau(tau_ism, eta_ism, wave)
    return young * np.exp(-(t_ism + _tau(tau_bc, eta_bc, wave))) + old * np.exp(-t_ism)


# -- Dust glow --------------------------------------------------------------

def _interp_many(x, xp, fp):
    """np.interp(x, xp, row) for each row of fp (n, len(xp))."""
    i = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    t = np.clip((x - xp[i]) / (xp[i + 1] - xp[i]), 0.0, 1.0)
    return fp[:, i] * (1 - t) + fp[:, i + 1] * t


def l_ir(wave, intrinsic, dusty):
    """Mentari's compute_LIR (L_sun): the light absorbed longward of 912 A."""
    i0 = np.flatnonzero(wave < 912)[-1]
    return np.trapezoid((intrinsic - dusty)[:, i0:-1], wave[i0:-1], axis=1)


@functools.cache
def _ir_grids(n_wave):
    t = tables()
    dale_wave = np.unique(np.concatenate((t.wave, t.dale_lam)))
    all_wave = np.unique(np.concatenate((dale_wave[dale_wave < t.sun_lam[0]], t.sun_lam)))
    return dale_wave, all_wave


def infrared_dale(wave, intrinsic, dusty):
    """Mentari's add_IR_Dale (its model 2; method 2 here): the dusty light with
    the absorbed light re-emitted as the Dale et al. (2014) template the
    Marcillac et al. (2006) relation picks, scaled to L_IR, over the whole
    infrared: (dale_wave, spectra (n, len(dale_wave)), L_IR)."""
    t = tables()
    dale_wave, _ = _ir_grids(len(wave))
    lir = l_ir(wave, intrinsic, dusty)
    # add_IR_Dale: the template the Marcillac et al. (2006) relation picks,
    # scaled to L_IR.
    dale = t.dale_llambda
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.argmin(np.abs(t.log_fnu[None, :] - (0.128 * np.log10(lir) - 1.611)[:, None]), axis=1)
        ir = dale[idx] * (lir / np.trapezoid(dale, t.dale_lam, axis=1)[idx])[:, None]
    uvir = np.zeros((len(lir), len(dale_wave)))
    wa = dale_wave <= wave[-1]
    uvir[:, wa] += _interp_many(dale_wave[wa], wave, dusty)
    we = dale_wave >= t.dale_lam[0]
    uvir[:, we] += _interp_many(dale_wave[we], t.dale_lam, ir)
    return dale_wave, uvir, lir


def infrared(wave, intrinsic, dusty, dust):
    """Mentari's combine_Dale_SUNRISE (its model 1; method 1 here): the Dale
    light below 30 micron, a Safarzadeh et al. (2016) template beyond, on
    Mentari's UV to far-infrared grid: (all_wave, spectra (n, len(all_wave)), L_IR)."""
    t = tables()
    dale_wave, all_wave = _ir_grids(len(wave))
    _, uvir, lir = infrared_dale(wave, intrinsic, dusty)
    # find_template_SUNRISE: the template nearest in (L_IR, M_dust), else
    # nearest in L_IR / M_dust, else none.
    dust = np.asarray(dust, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(dust > 0, np.log10(lir), 0.0)
        md = np.where(dust > 0, np.log10(np.where(dust > 0, dust, 1.0)), 0.0)
        dist = np.nan_to_num(np.hypot(t.sun_lir[None] - lg[:, None], t.sun_md[None] - md[:, None]), nan=np.inf)
        ratio = np.nan_to_num(np.abs((lg - md)[:, None] - (t.sun_lir - t.sun_md)[None]), nan=np.inf)
    near, by_ratio = dist.argmin(1), ratio.argmin(1)
    rows = np.arange(len(lir))
    close = dist[rows, near] < 0.5
    pick = np.where(close, near, by_ratio)
    use = close | (ratio[rows, by_ratio] < 0.5)
    with np.errstate(over="ignore", invalid="ignore"):
        far = t.sun_sed[pick] * np.where(use, 10.0**lg, 0.0)[:, None] / t.sun_lam[None, :]
    out = np.zeros((len(lir), len(all_wave)))
    wa = all_wave <= t.sun_lam[0]
    out[:, wa] = _interp_many(all_wave[wa], dale_wave, uvir)
    wb = all_wave > t.sun_lam[0]
    out[:, wb] += _interp_many(all_wave[wb], t.sun_lam, far)
    return all_wave, out, lir


# -- Magnitudes ---------------------------------------------------------------

def _trapz_weights(x):
    w = np.zeros_like(x)
    w[1:-1] = (x[2:] - x[:-2]) / 2
    w[0], w[-1] = (x[1] - x[0]) / 2, (x[-1] - x[-2]) / 2
    return w


def ab_mags(wave, spec, band, z, h, om, ol):
    """Mentari's compute_individual_mab for spectra (n, n_wave; L_sun / A):
    absolute (10 pc) at z = 0, else apparent at redshift z."""
    fw, fr = tables().filters[band]
    fr = fr.copy()
    fr[0] = fr[-1] = 0.0
    if z > 0:
        w = wave * (1 + z)
        d_cm = luminosity_distance_pc(z, h, om, ol) * PC_CM
    else:
        w = wave
        d_cm = 10 * PC_CM
    scale = L_SUN / (4 * np.pi * d_cm**2) / (1 + z)
    tr = np.interp(w, fw, fr)
    with np.errstate(**QUIET):
        fnu = (spec @ (tr * w * _trapz_weights(w))) * scale / np.trapezoid(tr / w, w) / C_ANG
        m = -2.5 * np.log10(fnu) - 48.6
    return np.where(np.isfinite(m), m, np.nan)


# -- One snapshot -------------------------------------------------------------

def light(sfh, mh, a_list, snap, h, om, ol, bands=DEFAULT_BANDS, dust=None, z=0.0, level=0, tick=None, method=1,
          spectra=None, spec_keep=None, spec_win=None):
    """The light of galaxies at a snapshot, from SFH bins of mass formed and
    their metals (Msun, (n, >= snap + 1)), and with dust = (ColdDust,
    ColdGas (Msun), DiskRadius (Mpc), GalaxyIndex) Mentari's dust.  A dict
    of (n,) arrays; NaN where there is no light.  tick(k) is called as k
    more galaxies are done.  With level 2 the spectra go into spectra
    (Spectrum, SpectrumYoung, SpectrumOld: (n, n_wave) arrays or HDF5
    datasets, on spectrum_grid's wavelengths) a chunk at a time, so they
    are never all in memory; without it they are made and returned.  Only
    the spectra in spectra are written (Spectrum alone with MentariSpectra 1),
    with spec_win (a mask on spectrum_grid's wavelengths) only that window,
    and with spec_keep (n,) NaN rows for the galaxies it leaves out."""
    n = len(sfh)
    lookback, mass, metal = histories(sfh, mh, a_list, snap, h, om, ol)
    out = {k: np.full(n, np.nan) for b in bands for k in (f"Mag_{b}", f"MagNoDust_{b}")}
    if level >= 1:
        out.update({k: np.full(n, np.nan) for b in bands for k in (f"MagApp_{b}", f"MagAppNoDust_{b}")})
    for k in ("LIR", "TauV_ISM", "TauV_BC", "EtaISM"):
        out[k] = np.zeros(n)
    wave_bc = tables().wave
    if level >= 2 and spectra is None:
        spectra = _empty_spectra(n, spectrum_grid(dust is not None, method))
        out.update(spectra)
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        rows = lo + np.flatnonzero(mass[lo:hi, -1] > 0)  # no stars, no light: nothing to do
        if len(rows) == 0:
            if tick is not None:
                tick(hi - lo)
            continue
        young, old = stellar(lookback, mass[rows], metal[rows])
        intrinsic = young + old
        if dust is not None:
            d = [np.asarray(x)[rows] for x in dust]
            tb, eb, ti, ei = attenuation(*d, method=method)
            seen = dimmed(wave_bc, young, old, tb, eb, ti, ei)
            if method == 2:
                wave, spec, lir = infrared_dale(wave_bc, intrinsic, seen)
            else:
                wave, spec, lir = infrared(wave_bc, intrinsic, seen, d[0])
            out["LIR"][rows], out["TauV_ISM"][rows], out["TauV_BC"][rows], out["EtaISM"][rows] = lir, ti, tb, ei
        else:
            wave, spec = wave_bc, intrinsic
        for b in bands:
            out[f"Mag_{b}"][rows] = ab_mags(wave, spec, b, 0.0, h, om, ol)
            out[f"MagNoDust_{b}"][rows] = ab_mags(wave_bc, intrinsic, b, 0.0, h, om, ol)
            if level >= 1 and z > 0:
                out[f"MagApp_{b}"][rows] = ab_mags(wave, spec, b, z, h, om, ol)
                out[f"MagAppNoDust_{b}"][rows] = ab_mags(wave_bc, intrinsic, b, z, h, om, ol)
        if level >= 2:
            parts = {"Spectrum": spec}
            if "SpectrumYoung" in spectra:
                parts.update(SpectrumYoung=_on_grid(wave, wave_bc, young), SpectrumOld=_on_grid(wave, wave_bc, old))
            for k, s in parts.items():
                if spec_win is not None:
                    s = s[:, spec_win]
                block = np.zeros((hi - lo, s.shape[1]), np.float32)
                block[rows - lo] = s
                if spec_keep is not None:
                    block[~spec_keep[lo:hi]] = np.nan
                spectra[k][lo:hi] = block
        if tick is not None:
            tick(hi - lo)
    return out


SPECTRA = ("Spectrum", "SpectrumYoung", "SpectrumOld")


def spectrum_grid(dusty, method):
    """The wavelengths of the level 2 spectra: BC03's without dust, else
    Mentari's infrared grid for the method."""
    wave_bc = tables().wave
    return _ir_grids(len(wave_bc))[0 if method == 2 else 1] if dusty else wave_bc


def _empty_spectra(n, wave):
    return {"Wavelength": wave, **{k: np.zeros((n, len(wave)), np.float32) for k in SPECTRA}}


def _on_grid(wave, wave_bc, spec):
    """Starlight on BC03's grid moved onto the output grid; zero beyond
    BC03's last wavelength, as Mentari adds the starlight."""
    if len(wave) == len(wave_bc):
        return spec
    out = np.zeros((len(spec), len(wave)))
    inside = wave <= wave_bc[-1]
    out[:, inside] = _interp_many(wave[inside], wave_bc, spec)
    return out


# -- A model file -------------------------------------------------------------

UNITS = {"LIR": "L_sun", "TauV_ISM": "-", "TauV_BC": "-", "EtaISM": "-",
         "Spectrum": "L_sun / A (rest frame)", "SpectrumYoung": "L_sun / A (rest frame)",
         "SpectrumOld": "L_sun / A (rest frame)", "Wavelength": "A (rest frame)"}
DESCRIPTIONS = {
    "Mag": "Absolute AB magnitude (10 pc, rest frame), through the dust with its emission",
    "MagNoDust": "Absolute AB magnitude (10 pc, rest frame), the stars alone",
    "MagApp": "Apparent AB magnitude at the snapshot's redshift, through the dust with its emission",
    "MagAppNoDust": "Apparent AB magnitude at the snapshot's redshift, the stars alone",
    "LIR": "Infrared luminosity: the starlight the dust absorbed (Mentari's compute_LIR)",
    "TauV_ISM": "V-band optical depth of the diffuse ISM",
    "TauV_BC": "V-band optical depth of the birth clouds (stars younger than 10 Myr)",
    "EtaISM": "Slope of the diffuse ISM's attenuation curve, tau ~ lambda^eta",
    "Spectrum": "Rest-frame spectrum through the dust with its emission",
    "SpectrumYoung": "Rest-frame light of the stars younger than 10 Myr, no dust "
                     "(behind the birth clouds and the ISM in Spectrum)",
    "SpectrumOld": "Rest-frame light of the older stars, no dust (behind the ISM in Spectrum)",
    "Wavelength": "Wavelengths of Spectrum",
    "GalaxyIndex": "As in the model file, row for row",
    "MagICS": "Absolute AB magnitude (10 pc, rest frame) of the intracluster stars, no dust (MentariICSOn)",
    "MagAppICS": "Apparent AB magnitude at the snapshot's redshift of the intracluster stars, no dust (MentariICSOn)",
}


def _snap_list(path, given):
    """The run's scale factors: --alist, else FileWithSnapList as written
    (relative to here, then to the SAGE26 folder)."""
    for p in ([Path(given)] if given else []):
        if p.is_file():
            return np.loadtxt(p)
    with h5py.File(path, "r") as f:
        rec = f["Header/Simulation"].attrs["FileWithSnapList"]
    rec = Path(rec.decode() if isinstance(rec, bytes) else str(rec))
    for p in (rec, ROOT.parent / rec):
        if p.is_file():
            return np.loadtxt(p)
    raise FileNotFoundError(f"snapshot list {rec} not found; pass --alist")


def out_path(path):
    """model_3.hdf5 -> model_sed_3.hdf5 (model.hdf5 -> model_sed.hdf5)."""
    stem, _, rank = path.stem.rpartition("_")
    name = f"{stem}_sed_{rank}" if stem and rank.isdigit() else f"{path.stem}_sed"
    return path.with_name(name + path.suffix)


def _spectra_datasets(group, n, wave, compress, kinds=SPECTRA, fill=0.0):
    """The level 2 spectra (kinds) of a snapshot as empty gzip datasets that
    light() fills a chunk at a time, and their wavelengths.  Rows light()
    leaves alone (no stars) hold fill: 0, or NaN under a mass cut."""
    _write(group, "Wavelength", wave, compress)
    out = {}
    for k in kinds:
        kw = dict(chunks=(min(SPEC_ROWS, n), len(wave)), compression="gzip", compression_opts=GZIP_LEVEL,
                  shuffle=True) if n > 0 else {}
        out[k] = group.create_dataset(k, shape=(n, len(wave)), dtype=np.float32, fillvalue=fill, **kw)
    for k in ("Wavelength",) + tuple(kinds):
        group[k].attrs["Units"] = UNITS[k]
        group[k].attrs["Description"] = DESCRIPTIONS[k]
    return out


def _write(group, name, data, compress):
    """A dataset, gzip + shuffle compressed when asked (the spectra always)."""
    pack = (compress or name in SPECTRA) and np.size(data) > 0
    kw = dict(compression="gzip", compression_opts=GZIP_LEVEL, shuffle=True) if pack else {}
    return group.create_dataset(name, data=data, **kw)


class Progress:
    """A progress bar for the galaxies of a file, as SAGE26 draws its own:
    redrawn in place on a terminal, a line every 10% otherwise."""

    WIDTH = 40

    def __init__(self, total, show):
        self.total, self.show, self.done = max(total, 1), show, 0
        self.start, self.shown = time.time(), -1
        self.tty = sys.stdout.isatty()

    def __call__(self, k):
        self.done += k
        if not self.show:
            return
        pct = int(100 * self.done / self.total)
        if not self.tty and pct // 10 == self.shown // 10 and pct < 100:
            return
        if pct == self.shown:
            return
        self.shown = pct
        pos = self.WIDTH * self.done // self.total
        bar = "*" * pos + (">" if pos < self.WIDTH else "") + " " * (self.WIDTH - pos - 1)
        left = (time.time() - self.start) * (self.total - self.done) / max(self.done, 1)
        eta = time.strftime("%H:%M:%S", time.gmtime(left))
        line = f"  Mentari SED [{bar[:self.WIDTH]}] {pct:3d}% | ETA: {eta}"
        print(("\r" + line) if self.tty else line, end="" if self.tty and pct < 100 else "\n", flush=True)


def _history(g, hg, name, path):
    """A history dataset of snapshot group g, or, when the model file leaves it out (SaveFull*
    toggles), of the same group hg of the histories side file."""
    if name in g:
        return g[name][:]
    if hg is not None and name in hg:
        return hg[name][:]
    raise KeyError(f"{path}:{g.name} has no {name}: the run must track it (MentariSEDOn does)")


def process_file(path, level=0, bands=DEFAULT_BANDS, alist=None, out=None, compress=False, progress=False, method=1,
                 ics=False, history_file=None, spectra_set=0, spectra_min_logmass=0.0, wave_min=0.0, wave_max=0.0):
    """Write the light of every galaxy in a SAGE26 model file to a new file
    beside it, gzip compressed with compress (CompressOutputOn); returns its
    path.  Prints a line as it starts and ends, and with progress a bar.
    The level 2 spectra: spectra_set 0 writes Spectrum, SpectrumYoung and
    SpectrumOld, 1 Spectrum alone (MentariSpectra); spectra_min_logmass > 0
    leaves NaN for galaxies below 10^spectra_min_logmass Msun of stars, the
    sum of their SFH bins, which is StellarMass (MentariSpectraMinLogMass);
    wave_min, wave_max > 0 keep only that rest-frame window [A]
    (MentariSpectraWaveMin, MentariSpectraWaveMax)."""
    path = Path(path)
    out = Path(out) if out else out_path(path)
    a_list = _snap_list(path, alist)
    bad = [b for b in bands if b not in tables().filters]
    if bad:
        raise ValueError(f"unknown bands {bad}; see the filters in {TABLES}")
    hist = h5py.File(history_file, "r") if history_file else None
    with h5py.File(path, "r") as f, h5py.File(out, "w") as o:
        sim, run = f["Header/Simulation"].attrs, f["Header/Runtime"].attrs
        h, om, ol = float(sim["hubble_h"]), float(sim["omega_matter"]), float(sim["omega_lambda"])
        recycle = float(run["RecycleFraction"])
        mfac = 1e10 / h
        hd = o.create_group("Header")
        hd.attrs.update({
            "Description": "Galaxy light by Mentari's method (Triani et al. 2020, 2023); see sed/mentari_sed.py",
            "ModelFile": path.name, "MentariSEDOn": method, "MentariOutput": level, "Bands": ",".join(bands),
            "RecycleFraction": recycle, "hubble_h": h, "omega_matter": om, "omega_lambda": ol,
            "Compressed": int(compress), "MentariICSOn": int(ics),
            "MentariSpectra": int(spectra_set), "MentariSpectraMinLogMass": float(spectra_min_logmass),
            "MentariSpectraWaveMin": float(wave_min), "MentariSpectraWaveMax": float(wave_max),
            "DustFrom": "ColdDust" if any("ColdDust" in f[s] for s in f if s.startswith("Snap_")) else "none",
        })
        with h5py.File(TABLES, "r") as t:
            hd.attrs["MentariCommit"] = t.attrs["MentariCommit"]
        snaps = sorted((s for s in f if s.startswith("Snap_")), key=lambda s: int(s[5:]))
        n_gal = sum(len(f[s]["GalaxyIndex"]) for s in snaps)
        print(f"Mentari SED: {path} -> {out.name}: {len(snaps)} snapshots, {n_gal} galaxies, "
              f"{len(bands)} bands, MentariOutput {level}", flush=True)
        tick = Progress(n_gal, progress)
        for name in snaps:
            g, snap = f[name], int(name[5:])
            hg = hist[name] if hist is not None and name in hist else None
            hd = lambda k: _history(g, hg, k, path).astype(float)
            sfh = (hd("SFHMassDisk") + hd("SFHMassBulge")) * mfac / (1 - recycle)
            mh = (hd("MHMetalsDisk") + hd("MHMetalsBulge")) * mfac / (1 - recycle)
            dust = None
            if "ColdDust" in g:
                dust = (g["ColdDust"][:] * mfac, g["ColdGas"][:] * mfac,
                        g["DiskRadius"][:].astype(float) / h, g["GalaxyIndex"][:])
            z = float(g.attrs["redshift"])
            og = o.create_group(name)
            og.attrs.update(redshift=z, num_gals=len(sfh))
            spectra = keep = win = None
            if level >= 2:
                grid = spectrum_grid(dust is not None, method)
                win = np.ones(len(grid), bool)
                if wave_min > 0:
                    win &= grid >= wave_min
                if wave_max > 0:
                    win &= grid <= wave_max
                if not win.any():
                    raise ValueError(f"no spectrum wavelength in [{wave_min}, {wave_max}] A "
                                     f"(the grid spans {grid[0]:.3g} to {grid[-1]:.3g} A)")
                if spectra_min_logmass > 0:
                    keep = sfh.sum(1) * (1 - recycle) >= 10.0**spectra_min_logmass
                kinds = SPECTRA if spectra_set == 0 else ("Spectrum",)
                spectra = _spectra_datasets(og, len(sfh), grid[win], compress, kinds,
                                            np.nan if keep is not None else 0.0)
                win = None if win.all() else win
            res = light(sfh, mh, a_list, snap, h, om, ol, bands, dust, z, level, tick, method, spectra, keep, win)
            _write(og, "GalaxyIndex", g["GalaxyIndex"][:], compress)
            for k, v in res.items():
                ds = _write(og, k, np.asarray(v, np.float32) if k != "Wavelength" else v, compress)
                kind = k.split("_")[0] if k.startswith("Mag") else k
                ds.attrs["Units"] = UNITS.get(k, "AB mag")
                ds.attrs["Description"] = DESCRIPTIONS[kind]
            og["GalaxyIndex"].attrs["Description"] = DESCRIPTIONS["GalaxyIndex"]
            if ics:
                # The intracluster stars: their own history bins, no dust (they lie outside the gas)
                sfh_ics = (hd("SFHMassICSDisrupt") + hd("SFHMassICSAccrete")) * mfac / (1 - recycle)
                mh_ics = (hd("MHMetalsICSDisrupt") + hd("MHMetalsICSAccrete")) * mfac / (1 - recycle)
                res = light(sfh_ics, mh_ics, a_list, snap, h, om, ol, bands, None, z, min(level, 1))
                for b in bands:
                    for k, kind in ((f"Mag_{b}", "MagICS"), (f"MagApp_{b}", "MagAppICS")):
                        if k in res:
                            ds = _write(og, f"{kind}_{b}", np.asarray(res[k], np.float32), compress)
                            ds.attrs["Units"] = "AB mag"
                            ds.attrs["Description"] = DESCRIPTIONS[kind]
    if hist is not None:
        hist.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAGE26 SED post-processing by Mentari's method")
    ap.add_argument("model", nargs="*", type=Path, help="SAGE26 HDF5 model file(s), e.g. model_0.hdf5")
    ap.add_argument("--check", action="store_true",
                    help="only check the tables and bands (SAGE26 runs this before a run starts)")
    ap.add_argument("--method", type=int, default=1, choices=(1, 2),
                    help="1: Mentari's method; 2: the ISM's dust surface density as Trayford et al. (2020) define it")
    ap.add_argument("--level", type=int, default=0, choices=(0, 1, 2),
                    help="0: absolute mags, L_IR, dust; 1: also apparent mags; 2: also spectra")
    ap.add_argument("--bands", default=",".join(DEFAULT_BANDS), help="comma-separated filter names")
    ap.add_argument("--alist", help="the run's snapshot scale-factor list")
    ap.add_argument("--compress", action="store_true", help="gzip + shuffle every dataset (CompressOutputOn)")
    ap.add_argument("--spectra-set", type=int, default=0, choices=(0, 1),
                    help="level 2: 0 Spectrum, SpectrumYoung and SpectrumOld; 1 Spectrum alone (MentariSpectra)")
    ap.add_argument("--spectra-min-logmass", type=float, default=0.0,
                    help="level 2: NaN spectra below 10^x Msun of stars; 0 all (MentariSpectraMinLogMass)")
    ap.add_argument("--spectra-wave-min", type=float, default=0.0,
                    help="level 2: shortest rest-frame wavelength kept [A]; 0 no limit (MentariSpectraWaveMin)")
    ap.add_argument("--spectra-wave-max", type=float, default=0.0,
                    help="level 2: longest rest-frame wavelength kept [A]; 0 no limit (MentariSpectraWaveMax)")
    ap.add_argument("--progress", action="store_true", help="draw a progress bar (SAGE26: task 0)")
    ap.add_argument("--ics", action="store_true", help="also the light of the intracluster stars (MentariICSOn)")
    ap.add_argument("--histories", type=Path,
                    help="the run's histories side file: the history bins the model file leaves out")
    args = ap.parse_args(argv)
    bands = tuple(b.strip() for b in args.bands.split(",") if b.strip())
    bad = [b for b in bands if b not in tables().filters]
    if bad or not bands:
        print(f"Mentari SED: unknown bands {bad}; the filters are the groups of {TABLES}",
              file=sys.stderr)
        return 1
    if args.spectra_wave_min > 0 or args.spectra_wave_max > 0:
        top = args.spectra_wave_max if args.spectra_wave_max > 0 else np.inf
        for dusty in (False, True):
            grid = spectrum_grid(dusty, args.method)
            if not np.any((grid >= args.spectra_wave_min) & (grid <= top)):
                print(f"Mentari SED: no spectra wavelength in [{args.spectra_wave_min}, {args.spectra_wave_max}] A "
                      f"(the grid {'with' if dusty else 'without'} dust spans {grid[0]:.3g} to {grid[-1]:.3g} A)",
                      file=sys.stderr)
                return 1
    if args.check:
        return 0
    for m in args.model:
        start = time.time()
        out = process_file(m, args.level, bands, args.alist, compress=args.compress, progress=args.progress,
                           method=args.method, ics=args.ics, history_file=args.histories,
                           spectra_set=args.spectra_set, spectra_min_logmass=args.spectra_min_logmass,
                           wave_min=args.spectra_wave_min, wave_max=args.spectra_wave_max)
        print(f"Mentari SED: {out} written in {time.time() - start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
