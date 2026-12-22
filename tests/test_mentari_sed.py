"""
test_mentari_sed.py -- tests for SAGE26's SED post-processing (sed/mentari_sed.py).

Validates: the packed tables; mass formed is conserved from SFH bins onto
BC03's ages; light scales with mass; dust only dims, and its draws are each
galaxy's own; ISM slopes are negative; AB magnitudes against the analytic
flat-f_nu answer; a whole model file end to end.  Where Mentari itself is
here (MENTARI_DIR, default ~/Documents/PhD/mentari), the port against
Mentari's own generate_SED, compute_attenuation_parameters,
combine_Dale_SUNRISE and compute_mab.

Run: from the SAGE26 folder, `python -m pytest tests/test_mentari_sed.py`.

SAGE26 -- released under MIT (see LICENSE).
"""

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sed"))
import mentari_sed as ms  # noqa: E402

MENTARI = Path(os.environ.get("MENTARI_DIR", Path.home() / "Documents" / "PhD" / "mentari"))
HAVE_MENTARI = (MENTARI / "mentari_v2.py").is_file()
needs_mentari = pytest.mark.skipif(not HAVE_MENTARI, reason="Mentari source not here")

RTOL_FLOAT32 = 1e-6     # the packed BC03 tables are float32
MAG_TOL = 1e-6          # mag
MENTARI_TIME_BC = 10**7  # yr: Mentari's save_spectra
H, OM, OL = 0.73, 0.25, 0.75


def millennium_alist():
    return np.loadtxt(ROOT / "input" / "millennium" / "trees" / "millennium.a_list")


def histories(n=8, seed=3):
    """Cumulative mass formed (Msun) and metallicity at ages of the
    universe (Gyr, ascending), as Mentari takes them."""
    rng = np.random.default_rng(seed)
    age = np.r_[0.001, np.linspace(0.3, 13.6098, 40)]  # to today: young stars too
    rate = rng.uniform(0, 1, (n, len(age))) * rng.uniform(1e8, 1e10, (n, 1))
    rate[:, -3:] *= rng.uniform(0, 3, (n, 1))
    mass = np.cumsum(rate, 1)
    metal = np.cumsum(rate * rng.uniform(0.0001, 0.04, (n, len(age))), 1) / mass
    return age, mass, metal


@contextlib.contextmanager
def in_mentari():
    """Mentari's functions read their files relative to its folder."""
    here = os.getcwd()
    os.chdir(MENTARI)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        os.chdir(here)


def mentari():
    spec = importlib.util.spec_from_file_location("mentari_v2", MENTARI / "mentari_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- Tables -----------------------------------------------------------------

def test_tables_hold_bc03_and_every_default_band():
    t = ms.tables()
    assert t.lum.shape == (6, 221, 6900)
    assert t.lum.min() >= 0
    for band in ms.DEFAULT_BANDS:
        w, r = t.filters[band]
        if band != "TwoMass_J":  # one reversed point, as FSPS publishes it
            assert np.all(np.diff(w) > 0), band
        assert r.max() > 0, band
    assert t.filters["GALEX_NUV"][0][0] == 1680.0  # not FUV's first row


# -- Stars ------------------------------------------------------------------

def test_mass_formed_is_conserved_onto_bc03_ages():
    """Every solar mass formed in the SFH bins, the first bin included,
    lands on one of BC03's ages."""
    a = millennium_alist()
    rng = np.random.default_rng(1)
    snap = 50
    sfh = rng.uniform(0, 1, (5, snap + 1)) * 1e9
    sfh[:, 0] = 1e9  # stars in the very first bin
    mh = sfh * 0.01
    lookback, mass, metal = ms.histories(sfh, mh, a, snap, H, OM, OL)
    dm, _ = ms.bc03_steps(lookback, mass, metal)
    np.testing.assert_allclose(dm.sum(1), sfh.sum(1), rtol=1e-10)


def test_light_scales_with_mass_formed():
    a = millennium_alist()
    sfh = np.outer([1.0, 2.0], np.linspace(1, 2, 64)) * 1e8
    out = ms.light(sfh, sfh * 0.02, a, 63, H, OM, OL, bands=("Sdss_r", "TwoMass_Ks"))
    for band in ("Sdss_r", "TwoMass_Ks"):
        m = out["MagNoDust_" + band]
        assert m[1] - m[0] == pytest.approx(-2.5 * np.log10(2.0), abs=MAG_TOL)


def colour(sfh, metallicity):
    """g - r of the stars alone, for histories of mass formed and its metallicity."""
    out = ms.light(sfh, sfh * metallicity, millennium_alist(), 63, H, OM, OL, bands=("Sdss_g", "Sdss_r"))
    return out["MagNoDust_Sdss_g"] - out["MagNoDust_Sdss_r"]


def test_colours_follow_metallicity_without_jumps():
    """Old galaxies redden smoothly with metallicity: no jump where the nearest
    BC03 metallicity changes, no flat stretch between."""
    z = np.geomspace(0.0005, 0.045, 200)[:, None]
    sfh = np.zeros((200, 64))
    sfh[:, 5:20] = 1e9
    step = np.diff(colour(sfh, z))
    assert step.min() > 0 and step.max() < 0.01, (step.min(), step.max())


def test_stars_keep_the_metallicity_they_formed_with():
    """The light of metal-poor old stars and metal-rich young ones together is
    the light of each population on its own, added."""
    a = millennium_alist()
    old, young = np.zeros((2, 1, 64))
    old[:, 5:15], young[:, 50:60] = 1e9, 1e9
    metals = old * 0.001, young * 0.03
    both, one, two = (ms.stellar(*ms.histories(s, m, a, 63, H, OM, OL))[1]
                      for s, m in ((old + young, metals[0] + metals[1]), (old, metals[0]), (young, metals[1])))
    np.testing.assert_allclose(both, one + two, rtol=1e-6)


# -- Dust -------------------------------------------------------------------

def dusty_sample(n=200, seed=7):
    rng = np.random.default_rng(seed)
    dust = 10 ** rng.uniform(4, 9, n)
    gas = dust / 10 ** rng.uniform(-4, -1.5, n)
    rad = 10 ** rng.uniform(-3.5, -2, n)  # Mpc
    keys = rng.integers(0, 2**62, n).astype(np.uint64)
    return dust, gas, rad, keys


def test_dust_draws_are_each_galaxys_own():
    dust, gas, rad, keys = dusty_sample()
    full = ms.attenuation(dust, gas, rad, keys)
    pick = np.arange(len(dust))[::-3]
    part = ms.attenuation(dust[pick], gas[pick], rad[pick], keys[pick])
    for a_full, a_part in zip(full, part):
        np.testing.assert_array_equal(np.asarray(a_full)[pick], a_part)


def test_no_dust_means_no_attenuation():
    dust, gas, rad, keys = dusty_sample(n=10)
    dust[:4] = 0.0
    tau_bc, _, tau_ism, eta_ism = ms.attenuation(dust, gas, rad, keys)
    assert np.all(tau_bc[:4] == 0) and np.all(tau_ism[:4] == 0)
    assert np.all(tau_bc[4:] > 0) and np.all(tau_ism[4:] > 0)


def test_ism_slopes_are_negative():
    """Trayford et al. (2020): the diffuse ISM always dims blue light more."""
    dust, gas, rad, keys = dusty_sample(n=2000)
    _, _, _, eta_ism = ms.attenuation(dust, gas, rad, keys)
    assert np.all(eta_ism < 0)


def test_dust_glow_has_the_observed_ir8():
    """Star-forming galaxies have IR8 = L_IR / nu L_nu(8 micron) ~ 4.9 with
    ~0.2 dex scatter (Elbaz et al. 2011).  The Dale et al. (2014) columns are
    lambda L_lambda; used as L_lambda (as Mentari does) IR8 comes out 20-55."""
    age, mass, metal = histories(n=8, seed=5)
    young, old = ms.stellar((13.6098 - age) * 1e9, mass, metal)
    w = ms.tables().wave
    n = len(mass)
    rng = np.random.default_rng(2)
    dusty = ms.dimmed(w, young, old, rng.uniform(0.5, 2, n), np.full(n, -1.3),
                      rng.uniform(0.3, 1, n), rng.uniform(-1.2, -0.5, n))
    wave, spec, lir = ms.infrared(w, young + old, dusty, 10 ** rng.uniform(6, 8, n))
    i8 = np.argmin(np.abs(wave - 8e4))
    ir8 = lir / (wave[i8] * spec[:, i8])
    assert np.all((ir8 > 2) & (ir8 < 15)), ir8


def test_dust_only_dims_starlight():
    """Below 1 micron dust only absorbs; from ~2 micron the Dale templates'
    hot dust and PAH emission (0.5% of the peak at 2.2 micron) can add more
    than a nearly dust-free galaxy absorbs, so the test stops at z."""
    a = millennium_alist()
    rng = np.random.default_rng(2)
    sfh = rng.uniform(0, 1, (20, 64)) * 1e8
    dust, gas, rad, keys = dusty_sample(n=20)
    bands = ("GALEX_FUV", "Sdss_u", "Sdss_r", "Sdss_z")
    out = ms.light(sfh, sfh * 0.02, a, 63, H, OM, OL, bands=bands,
                   dust=(dust, gas, rad, keys))
    for band in bands:
        assert np.all(out["Mag_" + band] >= out["MagNoDust_" + band] - MAG_TOL), band
    assert np.all(out["LIR"] > 0)


# -- Magnitudes ---------------------------------------------------------------

@pytest.mark.parametrize("z", [0.0, 1.0, 2.5])
def test_flat_fnu_source_has_the_analytic_ab_magnitude(z):
    """A flat-f_nu source: m = -2.5 log10[(1+z) L_nu / (4 pi D_L^2)] - 48.6
    (D_L = 10 pc for absolute magnitudes)."""
    wave = np.logspace(2.5, 7.0, 40000)
    l_nu = 1e-5  # L_sun / Hz
    spec = (l_nu * ms.C_ANG / wave**2)[None, :]
    d_cm = 10 * ms.PC_CM if z == 0 else ms.luminosity_distance_pc(z, H, OM, OL) * ms.PC_CM
    want = -2.5 * np.log10((1 + z) * l_nu * ms.L_SUN / (4 * np.pi * d_cm**2)) - 48.6
    for band in ("GALEX_NUV", "Sdss_r", "WISE_W2"):
        got = ms.ab_mags(wave, spec, band, z, H, OM, OL)[0]
        assert got == pytest.approx(want, abs=1e-4), band


# -- A model file, end to end -----------------------------------------------

def write_model(path, n_snapmax=64, snaps=(63, 32), dusty=True, n=5):
    rng = np.random.default_rng(4)
    with h5py.File(path, "w") as f:
        sim = f.create_group("Header/Simulation")
        sim.attrs.update(hubble_h=H, omega_matter=OM, omega_lambda=OL,
                         FileWithSnapList=np.bytes_(str(ROOT / "input/millennium/trees/millennium.a_list")))
        f.create_group("Header/Runtime").attrs["RecycleFraction"] = 0.43
        for s in snaps:
            g = f.create_group(f"Snap_{s}")
            g.attrs["redshift"] = np.float32(1 / millennium_alist()[s] - 1)
            sfh = np.zeros((n, n_snapmax), np.float32)
            sfh[:, : s + 1] = rng.uniform(0, 1e-3, (n, s + 1))
            sfh[0] = 0  # a galaxy without stars
            g["SFHMassDisk"] = sfh * 0.7
            g["SFHMassBulge"] = sfh * 0.3
            g["MHMetalsDisk"] = sfh * 0.7 * 0.02
            g["MHMetalsBulge"] = sfh * 0.3 * 0.02
            g["StellarMass"] = sfh.sum(1)
            g["GalaxyIndex"] = np.arange(n, dtype=np.uint64) + 1000 * s
            g["ColdGas"] = np.resize(np.float32([0, 0.1, 0.2, 0.0, 0.3]), n)
            if dusty:
                g["ColdDust"] = np.resize(np.float32([0, 1e-3, 2e-3, 0.0, 0.0]), n)
            g["DiskRadius"] = np.resize(np.float32([0, 3e-3, 4e-3, 2e-3, 5e-3]), n)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_model_file_end_to_end(tmp_path, level):
    model = tmp_path / "model_3.hdf5"
    write_model(model)
    out = ms.process_file(model, level=level, bands=("Sdss_r", "SPIRE_250um"))
    assert out == tmp_path / "model_sed_3.hdf5"
    with h5py.File(model, "r") as m, h5py.File(out, "r") as f:
        assert f["Header"].attrs["MentariOutput"] == level
        for snap in ("Snap_63", "Snap_32"):
            g = f[snap]
            np.testing.assert_array_equal(g["GalaxyIndex"][:], m[snap]["GalaxyIndex"][:])
            assert np.isnan(g["Mag_Sdss_r"][0])            # no stars, no light
            assert np.all(np.isfinite(g["Mag_Sdss_r"][1:]))
            assert g["LIR"][1] > 0 and g["LIR"][3] == 0     # dust / no dust
            assert ("MagApp_Sdss_r" in g) == (level >= 1)
            assert ("Spectrum" in g) == (level >= 2)
            if snap == "Snap_63":                          # z = 0: no apparent magnitude
                if level >= 1:
                    assert np.all(np.isnan(g["MagApp_Sdss_r"][:]))


def _add_ics(path):
    """ICS history bins for the galaxies of a write_model file: galaxy 2 has none."""
    with h5py.File(path, "a") as f:
        for name in (k for k in f if k.startswith("Snap_")):
            g = f[name]
            sfh = g["SFHMassDisk"][:] * 0.5
            sfh[2] = 0
            g["SFHMassICSDisrupt"], g["SFHMassICSAccrete"] = sfh * 0.6, sfh * 0.4
            g["MHMetalsICSDisrupt"], g["MHMetalsICSAccrete"] = sfh * 0.6 * 0.01, sfh * 0.4 * 0.01


def test_histories_from_the_side_file(tmp_path):
    """The same SED file whether the history bins are in the model file or in the side file."""
    HIST = ("SFHMassDisk", "SFHMassBulge", "MHMetalsDisk", "MHMetalsBulge",
            "SFHMassICSDisrupt", "SFHMassICSAccrete", "MHMetalsICSDisrupt", "MHMetalsICSAccrete")
    full, lean, side = tmp_path / "full" / "model_0.hdf5", tmp_path / "lean" / "model_0.hdf5", tmp_path / "side.hdf5"
    full.parent.mkdir(); lean.parent.mkdir()
    write_model(full); _add_ics(full)
    with h5py.File(full, "r") as f, h5py.File(lean, "w") as l, h5py.File(side, "w") as h:
        for k in f:
            if not k.startswith("Snap_"):
                f.copy(k, l)
                continue
            gl, gh = l.create_group(k), h.create_group(k)
            gl.attrs.update(f[k].attrs)
            for d in f[k]:
                f.copy(f"{k}/{d}", gh if d in HIST else gl)
    a = ms.process_file(full, level=1, bands=("Sdss_r",), ics=True)
    with pytest.raises(KeyError):
        ms.process_file(lean, level=1, bands=("Sdss_r",), ics=True)
    b = ms.process_file(lean, level=1, bands=("Sdss_r",), ics=True, history_file=side)
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        for snap in ("Snap_63", "Snap_32"):
            assert sorted(fa[snap]) == sorted(fb[snap])
            for k in fa[snap]:
                np.testing.assert_array_equal(fa[snap][k][:], fb[snap][k][:])


def test_ics_light_is_its_history_bins_without_dust(tmp_path):
    model = tmp_path / "model_0.hdf5"
    write_model(model); _add_ics(model)
    out = ms.process_file(model, level=1, bands=("Sdss_r",), ics=True)
    with h5py.File(model, "r") as m, h5py.File(out, "r") as f:
        assert f["Header"].attrs["MentariICSOn"] == 1
        g, mg = f["Snap_32"], m["Snap_32"]
        assert f["Snap_32"]["MagICS_Sdss_r"].attrs["Description"].startswith("Absolute")
        sfh = (mg["SFHMassICSDisrupt"][:].astype(float) + mg["SFHMassICSAccrete"][:]) * 1e10 / H / 0.57
        mh = (mg["MHMetalsICSDisrupt"][:].astype(float) + mg["MHMetalsICSAccrete"][:]) * 1e10 / H / 0.57
        want = ms.light(sfh, mh, millennium_alist(), 32, H, OM, OL, ("Sdss_r",), None,
                        float(g.attrs["redshift"]), 1)
        np.testing.assert_allclose(g["MagICS_Sdss_r"][:], want["Mag_Sdss_r"].astype(np.float32), equal_nan=True)
        np.testing.assert_allclose(g["MagAppICS_Sdss_r"][:], want["MagApp_Sdss_r"].astype(np.float32), equal_nan=True)
        assert np.isnan(g["MagICS_Sdss_r"][2]) and np.isfinite(g["MagICS_Sdss_r"][1])
        # the galaxy columns are the same with and without the ICS
    plain = ms.process_file(model, level=1, bands=("Sdss_r",), out=tmp_path / "plain.hdf5")
    with h5py.File(out, "r") as f, h5py.File(plain, "r") as p:
        assert "MagICS_Sdss_r" not in p["Snap_32"]
        for k in p["Snap_32"]:
            np.testing.assert_array_equal(f["Snap_32"][k][:], p["Snap_32"][k][:])


def test_model_file_without_dust(tmp_path):
    model = tmp_path / "model_0.hdf5"
    write_model(model, dusty=False)
    out = ms.process_file(model, bands=("Sdss_r",))
    with h5py.File(out, "r") as f:
        g = f["Snap_32"]
        np.testing.assert_array_equal(g["Mag_Sdss_r"][1:], g["MagNoDust_Sdss_r"][1:])
        assert np.all(g["LIR"][:] == 0)


# -- Against Mentari's own functions -----------------------------------------

@needs_mentari
def test_stars_and_dust_screens_match_generate_SED():
    """At one of BC03's own metallicities, where Mentari's nearest one and the
    port's interpolation are the same."""
    mtr = mentari()
    age, mass, metal = histories()
    n = len(mass)
    metal = np.resize(ms.tables().z, n)[:, None] * np.ones_like(metal)
    rng = np.random.default_rng(1)
    tb, ti = rng.uniform(0, 2, n), rng.uniform(0, 1, n)
    eb, ei = np.full(n, -1.3), rng.uniform(-1.4, -0.3, n)
    with in_mentari():
        w, intr, dusty = mtr.generate_SED(0, age, mass, metal, tb, ti, eb, ei, MENTARI_TIME_BC)
    lookback = (13.6098 - age) * 1e9  # Mentari's age_to_lookback
    young, old = ms.stellar(lookback, mass, metal)
    np.testing.assert_allclose(w, ms.tables().wave)
    np.testing.assert_allclose(young + old, intr, rtol=RTOL_FLOAT32, atol=1e-30)
    np.testing.assert_allclose(ms.dimmed(w, young, old, tb, eb, ti, ei), dusty,
                               rtol=RTOL_FLOAT32, atol=1e-30)


class _Draws:
    """Stands in for Mentari's generator, handing out the draws in the
    order Mentari makes them (see ms.attenuation)."""

    def __init__(self, u):
        self.u, self.col, self.k = u, 0, 0

    def uniform(self, low, high, size=None):
        if size is not None:
            v = low + (high - low) * self.u[:, self.col]
            self.col += 1
            return v
        v = low + (high - low) * self.u[self.k, self.col]
        self.k += 1
        if self.k == len(self.u):
            self.k, self.col = 0, self.col + 1
        return v


@needs_mentari
def test_dust_matches_compute_attenuation_parameters(monkeypatch):
    """Mentari's dust from the same draws.  Mentari's eta_ISM_up has lost
    its minus signs (0.91 for -0.91, ...); the port restores them, so this
    compares with Mentari's table put back."""
    mtr = mentari()
    dust, gas, rad, keys = dusty_sample()
    monkeypatch.setattr(ms, "ETA_ISM_UP", np.array([-1.08, -1.049, -1.016, -0.96, 0.91, 0.803, 0.696,
                                                    0.58, 0.508, 0.41, 0.37, 0.327, 0.237, 0.172, 0.196]))
    want = ms.attenuation(dust, gas, rad, keys)
    mtr._rng = _Draws(ms.uniforms(keys, ms.N_DRAWS))
    got = mtr.compute_attenuation_parameters(0, dust, gas, rad)[:4]
    for a_port, a_mentari in zip(want, got):
        np.testing.assert_allclose(a_port, np.asarray(a_mentari, float), rtol=1e-12)


@needs_mentari
def test_dust_glow_matches_combine_Dale_SUNRISE(monkeypatch):
    """Mentari's dust glow.  Mentari uses the Dale et al. (2014) templates
    (lambda L_lambda) as L_lambda; the port divides them by lambda, so this
    compares with Mentari's reading put back."""
    mtr = mentari()
    t = ms.tables()
    monkeypatch.setattr(t, "dale_llambda", t.dale_llambda * t.dale_lam)
    age, mass, metal = histories(seed=5)
    n = len(mass)
    rng = np.random.default_rng(2)
    young, old = ms.stellar((13.6098 - age) * 1e9, mass, metal)
    w = ms.tables().wave
    dusty = ms.dimmed(w, young, old, rng.uniform(0, 2, n), np.full(n, -1.3),
                      rng.uniform(0, 1, n), rng.uniform(-1.4, -0.3, n))
    dust = np.r_[0.0, 10 ** rng.uniform(5, 9, n - 1)]
    with in_mentari():
        want_w, want = mtr.combine_Dale_SUNRISE(dust, w, young + old, dusty)
    got_w, got, lir = ms.infrared(w, young + old, dusty, dust)
    np.testing.assert_allclose(got_w, want_w)
    np.testing.assert_allclose(got, want, rtol=RTOL_FLOAT32, atol=1e-30)


@needs_mentari
@pytest.mark.parametrize("z", [0.0, 1.5])
def test_magnitudes_match_compute_mab(z):
    mtr = mentari()
    if z > 0 and "h0" not in mtr.compute_mab.__code__.co_varnames:
        pytest.skip("this Mentari has no (1 + z) / cosmology fix in compute_mab")
    age, mass, metal = histories(n=3, seed=9)
    young, old = ms.stellar((13.6098 - age) * 1e9, mass, metal)
    w, spec = ms.tables().wave, young + old
    bands = list(ms.DEFAULT_BANDS[:13])  # UV to near-IR: BC03 covers them
    with in_mentari():
        kw = dict(h0=100 * H, omega_m=OM, omega_l=OL) if z > 0 else {}
        want = np.array([mtr.compute_mab(w, s, bands, z, **kw) for s in spec])
    got = np.array([ms.ab_mags(w, spec, b, z, H, OM, OL) for b in bands]).T
    np.testing.assert_allclose(got, want, atol=1e-5)


# -- The start-up check SAGE26 runs ------------------------------------------

def test_check_accepts_good_bands_and_refuses_unknown_ones(capsys):
    assert ms.main(["--check", "--bands", "Sdss_r,GALEX_NUV"]) == 0
    assert ms.main(["--check"]) == 0                      # the default bands
    assert ms.main(["--check", "--bands", "Sdss_r,NoSuchBand"]) != 0
    assert "NoSuchBand" in capsys.readouterr().err


def test_compressed_sed_file_holds_the_same_values(tmp_path):
    """--compress (CompressOutputOn): gzip + shuffle, as SAGE26's own output."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    plain = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "plain.hdf5")
    packed = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "packed.hdf5", compress=True)
    with h5py.File(plain, "r") as a, h5py.File(packed, "r") as b:
        assert b["Header"].attrs["Compressed"] == 1
        for snap in ("Snap_63", "Snap_32"):
            for k in a[snap]:
                ds = b[snap][k]
                assert ds.compression == "gzip" and ds.compression_opts == ms.GZIP_LEVEL and ds.shuffle, k
                np.testing.assert_array_equal(ds[:], a[snap][k][:])


def test_level_2_spectra_let_the_dust_be_redone(tmp_path):
    """SpectrumYoung + SpectrumOld are the stars alone (they give MagNoDust),
    and with TauV_BC, TauV_ISM and EtaISM they rebuild the dusty spectrum
    (Charlot & Fall 2000) exactly below 0.36 micron, where the Dale et al.
    (2014) templates begin; up to 1 micron Spectrum adds only their small
    emission."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    out = ms.process_file(model, level=2, bands=("Sdss_r",))
    with h5py.File(out, "r") as f:
        g = f["Snap_32"]
        w = g["Wavelength"][:]
        young, old, dusty = g["SpectrumYoung"][:].astype(float), g["SpectrumOld"][:].astype(float), g["Spectrum"][:]
        lit = np.isfinite(g["MagNoDust_Sdss_r"][:])
        mags = ms.ab_mags(w, (young + old)[lit], "Sdss_r", 0.0, H, OM, OL)
        np.testing.assert_allclose(mags, g["MagNoDust_Sdss_r"][:][lit], atol=1e-4)
        redone = ms.dimmed(w, young, old, g["TauV_BC"][:], np.full(len(young), ms.ETA_BC),
                           g["TauV_ISM"][:], g["EtaISM"][:])
        uv = (w > 1000) & (w < ms.tables().dale_lam[0])
        np.testing.assert_allclose(redone[lit][:, uv], dusty[lit][:, uv], rtol=1e-5, atol=1e-30)
        opt = (w >= ms.tables().dale_lam[0]) & (w < 1e4)
        excess = dusty[lit][:, opt] / redone[lit][:, opt] - 1
        assert excess.min() > -1e-5 and excess.max() < 0.01
        assert np.all(young[:, w > ms.tables().wave[-1]] == 0)


def test_spectra_total_only_writes_spectrum_alone(tmp_path):
    """spectra_set=1 (MentariSpectra 1): only the dusty Spectrum, the same values
    as with all three; SpectrumYoung and SpectrumOld are not written."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    full = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "full.hdf5")
    total = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "total.hdf5", spectra_set=1)
    with h5py.File(full, "r") as a, h5py.File(total, "r") as b:
        assert b["Header"].attrs["MentariSpectra"] == 1
        for snap in ("Snap_63", "Snap_32"):
            assert "SpectrumYoung" not in b[snap] and "SpectrumOld" not in b[snap]
            np.testing.assert_array_equal(b[snap]["Spectrum"][:], a[snap]["Spectrum"][:])
            np.testing.assert_array_equal(b[snap]["Mag_Sdss_r"][:], a[snap]["Mag_Sdss_r"][:])


def test_spectra_mass_cut_leaves_nan_below_it(tmp_path):
    """spectra_min_logmass (MentariSpectraMinLogMass): galaxies whose stellar mass
    (the SFH bins, as StellarMass) is below 10^cut Msun get NaN spectra, the
    others the same spectra as without the cut; the magnitudes are all kept.
    The cut is set between the galaxies' masses so both sides are tested."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    with h5py.File(model, "r") as f:
        mstar = f["Snap_32/StellarMass"][:] * 1e10 / H
    cut = np.log10(np.median(mstar[mstar > 0]))
    full = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "full.hdf5")
    part = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "cut.hdf5", spectra_min_logmass=cut)
    with h5py.File(full, "r") as a, h5py.File(part, "r") as b:
        assert b["Header"].attrs["MentariSpectraMinLogMass"] == pytest.approx(cut)
        below = ~(mstar >= 10**cut)
        assert below.any() and (~below).any()
        for k in ms.SPECTRA:
            got, want = b["Snap_32"][k][:], a["Snap_32"][k][:]
            assert np.all(np.isnan(got[below])), k
            np.testing.assert_array_equal(got[~below], want[~below])
        np.testing.assert_array_equal(b["Snap_32"]["Mag_Sdss_r"][:], a["Snap_32"]["Mag_Sdss_r"][:])


def test_spectra_wavelength_window(tmp_path):
    """wave_min, wave_max (MentariSpectraWaveMin/Max, rest-frame A): Wavelength
    and the spectra keep only that window, with the values of the full grid
    there; a window with no wavelength in it is refused."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    full = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "full.hdf5")
    win = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "win.hdf5", wave_min=3000.0, wave_max=1e4)
    with h5py.File(full, "r") as a, h5py.File(win, "r") as b:
        w = a["Snap_32/Wavelength"][:]
        keep = (w >= 3000.0) & (w <= 1e4)
        np.testing.assert_array_equal(b["Snap_32/Wavelength"][:], w[keep])
        for k in ms.SPECTRA:
            np.testing.assert_array_equal(b["Snap_32"][k][:], a["Snap_32"][k][:][:, keep])
    only_max = ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "max.hdf5", wave_max=5000.0)
    with h5py.File(only_max, "r") as f:
        assert f["Snap_32/Wavelength"][:].max() <= 5000.0 and f["Snap_32/Wavelength"][:].min() == w.min()
    with pytest.raises(ValueError):
        ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "none.hdf5", wave_min=2e9)


def test_check_refuses_an_empty_spectra_window(capsys):
    """--check (run before the trees) refuses a window with no wavelength of the
    spectra grid in it, so the run does not fail only at the end."""
    assert ms.main(["--check", "--bands", "Sdss_r", "--spectra-wave-min", "3000", "--spectra-wave-max", "9000"]) == 0
    assert ms.main(["--check", "--bands", "Sdss_r", "--spectra-wave-min", "5e8"]) == 1
    assert "spectra" in capsys.readouterr().err


def test_spectra_options_from_the_command_line(tmp_path):
    """The options SAGE26 passes (--spectra-set, --spectra-min-logmass,
    --spectra-wave-min, --spectra-wave-max) reach the file."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    assert ms.main([str(model), "--level", "2", "--bands", "Sdss_r", "--spectra-set", "1",
                    "--spectra-min-logmass", "9.5", "--spectra-wave-min", "3000", "--spectra-wave-max", "9000"]) == 0
    with h5py.File(ms.out_path(model), "r") as f:
        hd = f["Header"].attrs
        assert hd["MentariSpectra"] == 1 and hd["MentariSpectraMinLogMass"] == 9.5
        assert hd["MentariSpectraWaveMin"] == 3000.0 and hd["MentariSpectraWaveMax"] == 9000.0
        w = f["Snap_32/Wavelength"][:]
        assert w.min() >= 3000.0 and w.max() <= 9000.0 and "SpectrumOld" not in f["Snap_32"]


# -- What the terminal shows ---------------------------------------------------

def test_progress_is_reported(tmp_path, capsys):
    """A start line (file, snapshots, galaxies), a progress bar when asked
    for (task 0 in a run), and a finish line with the time."""
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    assert ms.main([str(model), "--bands", "Sdss_r", "--progress"]) == 0
    out = capsys.readouterr().out
    assert "model_0.hdf5" in out and "2 snapshots" in out and "10 galaxies" in out
    assert "100%" in out
    assert "model_sed_0.hdf5" in out and " s" in out.splitlines()[-1]
    assert ms.main([str(model), "--bands", "Sdss_r"]) == 0
    assert "%" not in capsys.readouterr().out            # no bar without --progress


def test_no_negative_light_from_rounding():
    """A galaxy that formed no stars lately has a flat cumulative history;
    the mass formed in each BC03 step must come out >= 0 (not -1e-6 Msun of
    rounding on 1e10), so no spectrum goes negative."""
    a = millennium_alist()
    rng = np.random.default_rng(11)
    sfh = rng.uniform(0, 1, (300, 64)) * 10 ** rng.uniform(7, 10, (300, 1))
    sfh[:, -6:] = 0.0  # nothing formed in the last six steps
    lookback, mass, metal = ms.histories(sfh, sfh * 0.02, a, 63, H, OM, OL)
    dm, _ = ms.bc03_steps(lookback, mass, metal)
    assert dm.min() >= 0
    young, old = ms.stellar(lookback, mass, metal)
    assert young.min() >= 0 and old.min() >= 0


# -- MentariSEDOn = 2: the diffuse ISM's dust surface density as Trayford et al. (2020) define it --

def test_method_2_uses_trayfords_dust_surface_density():
    """Trayford et al. (2020) eq. 4: Sigma_dust = M_dust(< R_e) / (2 pi R_e^2), R_e the stellar
    half-mass radius (1.68 R_d for an exponential disc, holding half its dust).  Method 2's ISM
    is Mentari's recipe fed that Sigma; its birth clouds are Mentari's own."""
    dust, gas, rad, keys = dusty_sample()
    tb1, eb1, ti1, ei1 = ms.attenuation(dust, gas, rad, keys, method=1)
    tb2, eb2, ti2, ei2 = ms.attenuation(dust, gas, rad, keys, method=2)
    _, _, ti_t, ei_t = ms.attenuation(ms.DUST_INSIDE_RE * dust, gas, rad * ms.R_E_OVER_R_D / 0.5, keys, method=1)
    np.testing.assert_array_equal(tb2, tb1)          # birth clouds unchanged
    np.testing.assert_allclose(ti2, ti_t, rtol=1e-12)
    np.testing.assert_allclose(ei2, ei_t, rtol=1e-12)
    assert np.all(ti2 <= ti1 + 1e-12) and np.mean(ti2 < ti1) > 0.5   # thinner ISM


def test_method_recorded_in_the_sed_file(tmp_path):
    model = tmp_path / "model_0.hdf5"
    write_model(model)
    for method in (1, 2):
        out = ms.process_file(model, bands=("Sdss_r",), out=tmp_path / f"m{method}.hdf5", method=method)
        with h5py.File(out, "r") as f:
            assert f["Header"].attrs["MentariSEDOn"] == method
    with h5py.File(tmp_path / "m1.hdf5", "r") as a, h5py.File(tmp_path / "m2.hdf5", "r") as b:
        dusty = a["Snap_32"]["TauV_ISM"][:] > 0
        assert np.all(b["Snap_32"]["Mag_Sdss_r"][:][dusty] <= a["Snap_32"]["Mag_Sdss_r"][:][dusty] + 1e-6)


def test_method_2_dust_glow_is_dale_across_the_infrared():
    """Method 2 re-emits the absorbed light as a Dale et al. (2014) template over the whole
    infrared (Mentari's add_IR_Dale, its model 2): the template carries exactly L_IR."""
    age, mass, metal = histories(n=6, seed=5)
    young, old = ms.stellar((13.6098 - age) * 1e9, mass, metal)
    w = ms.tables().wave
    n = len(mass)
    rng = np.random.default_rng(2)
    dusty = ms.dimmed(w, young, old, rng.uniform(0.5, 2, n), np.full(n, -1.3),
                      rng.uniform(0.3, 1, n), rng.uniform(-1.2, -0.5, n))
    wave, spec, lir = ms.infrared_dale(w, young + old, dusty)
    stars = np.array([np.interp(wave, w, d, right=0.0) for d in dusty])
    np.testing.assert_allclose(np.trapezoid(spec - stars, wave, axis=1), lir, rtol=2e-3)


@needs_mentari
def test_method_2_dust_glow_matches_add_IR_Dale(monkeypatch):
    """Mentari's add_IR_Dale, with Mentari's reading of the Dale templates (as L_lambda) put back."""
    mtr = mentari()
    t = ms.tables()
    monkeypatch.setattr(t, "dale_llambda", t.dale_llambda * t.dale_lam)
    age, mass, metal = histories(seed=5)
    young, old = ms.stellar((13.6098 - age) * 1e9, mass, metal)
    w = t.wave
    n = len(mass)
    rng = np.random.default_rng(2)
    dusty = ms.dimmed(w, young, old, rng.uniform(0, 2, n), np.full(n, -1.3),
                      rng.uniform(0, 1, n), rng.uniform(-1.4, -0.3, n))
    with in_mentari():
        want_w, want = mtr.add_IR_Dale(w, young + old, dusty)
    got_w, got, _ = ms.infrared_dale(w, young + old, dusty)
    np.testing.assert_allclose(got_w, want_w)
    np.testing.assert_allclose(got, want, rtol=RTOL_FLOAT32, atol=1e-30)


# -- Running beside the other tasks (MentariSEDOn under MPI) ---------------------

def test_one_maths_thread_per_process():
    """SAGE26 runs one Mentari process per MPI task, so each must keep to one
    CPU: left alone, OpenBLAS starts a thread per core in every process."""
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS") and k != "VECLIB_MAXIMUM_THREADS"}
    code = ("import sys, os; sys.path.insert(0, sys.argv[1]); import mentari_sed; "
            "print(*(os.environ[k] for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', "
            "'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')))")
    run = lambda e: subprocess.run([sys.executable, "-c", code, str(ROOT / "sed")], env=e,  # noqa: E731
                                   capture_output=True, text=True, check=True).stdout.split()
    assert run(env) == ["1"] * 4
    assert run({**env, "OMP_NUM_THREADS": "4"})[0] == "4"   # a user's own choice is kept


def test_spectra_memory_does_not_grow_with_the_snapshot(tmp_path, monkeypatch):
    """MentariOutput 2 writes the spectra as each chunk of galaxies is done,
    so memory is set by CHUNK, not by the galaxies in a snapshot."""
    import tracemalloc
    monkeypatch.setattr(ms, "CHUNK", 4)
    model = tmp_path / "model_0.hdf5"
    write_model(model, n=200)
    ms.process_file(model, level=2, bands=("Sdss_r",), out=tmp_path / "warm.hdf5")   # tables loaded
    n_wave = len(ms._ir_grids(len(ms.tables().wave))[1])
    whole_snapshot = 3 * 200 * n_wave * 4                  # the three float32 spectra
    peak = {}
    for level in (0, 2):
        tracemalloc.start()
        ms.process_file(model, level=level, bands=("Sdss_r",), out=tmp_path / f"sed{level}.hdf5")
        peak[level] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peak[2] - peak[0] < whole_snapshot / 4, (peak, whole_snapshot)   # the spectra's own cost
