#!/usr/bin/env python3
"""Validate SAGE26 Mentari SED files and make diagnostic plots.

Usage:
    python plotting/validate_seds.py output/millennium/
    python plotting/validate_seds.py output/millennium/model_sed_*.hdf5

The script checks each SED file's schema, values, and row alignment with its
source model; plots magnitude and infrared-luminosity evolution; compares the
z=0 luminosity functions with GAMA (Driver et al. 2012: FUV to K) and
Herschel (Vaccari et al. 2010: 250, 350, 500 micron); compares the z=0 u-r
and g-r colour distributions in bins of M_r with SDSS (NYU-VAGC, Blanton et
al. 2005); and, for MentariOutput 2, plots representative rest-frame spectra.

Observations are in h units (M - 5 log10 h, (Mpc/h)^-3); the model is put on
the same footing with the run's own h.
"""

import argparse
import glob
import re
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = "./output/millennium/model_sed_*.hdf5"
# Driver et al. (2012) GAMA z = 0 LFs: M_AB - 5 log10 h, phi per (Mpc/h)^3 per 0.5 mag.
OBSERVATIONS = {
    "GALEX_FUV": ("FUV", "lf1500_z0_driver12.data"),
    "GALEX_NUV": ("NUV", "lf2300_z0_driver12.data"),
    "Sdss_u": ("u", "lfu_z0_driver12.data"),
    "Sdss_g": ("g", "lfg_z0_driver12.data"),
    "Sdss_r": ("r", "lfr_z0_driver12.data"),
    "Sdss_i": ("i", "lfi_z0_driver12.data"),
    "Sdss_z": ("z", "lfz_z0_driver12.data"),
    "TwoMass_J": ("J", "lfj_z0_driver12.data"),
    "TwoMass_H": ("H", "lfh_z0_driver12.data"),
    "TwoMass_Ks": ("K", "lfk_z0_driver12.data"),
}
BIN_WIDTH = 0.5            # mag, as Driver et al. (2012)
DRIVER_PER_MAG = 2.0       # their phi is per 0.5 mag
# Vaccari et al. (2010) HerMES z < 0.2 LFs: log nu L_nu [L_sun], log phi per Mpc^3 per dex.
VACCARI = (("SPIRE_250um", 250.0, 1), ("SPIRE_350um", 350.0, 3), ("SPIRE_500um", 500.0, 5))
# SDSS (NYU-VAGC, Blanton et al. 2005) colour distributions in bins of M_r - 5 log10 h
# (centres 0.75 apart), normalised to unit area.
COLOURS = (("Sdss_u", "Sdss_r", "u-r", "ur_colours_SDSS.data", 0.09),
           ("Sdss_g", "Sdss_r", "g-r", "gr_colours_SDSS.data", 0.05))
MR_HALF_WIDTH = 0.375
PC_CM = 3.0856e18
C_MICRON = 2.99792458e14   # micron / s


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _natural_key(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path))]


def resolve_inputs(patterns):
    """Resolve SED paths, directories, and shell-style glob patterns."""
    if not patterns:
        patterns = [DEFAULT_INPUT]
    paths = []
    for pattern in patterns:
        path = Path(pattern)
        if path.is_dir():
            matches = sorted(path.glob("model_sed_*.hdf5"))
            if not matches:
                matches = sorted(path.glob("*sed*.hdf5"))
        elif glob.has_magic(pattern):
            matches = [Path(p) for p in glob.glob(pattern)]
        elif path.is_file():
            matches = [path]
        else:
            matches = [Path(p) for p in glob.glob(pattern + "*sed*.hdf5")]
        paths.extend(p for p in matches if p.is_file())

    unique = {p.resolve(): p for p in paths}
    return sorted(unique.values(), key=_natural_key)


def _expected_datasets(level, bands):
    expected = {"GalaxyIndex", "LIR", "TauV_ISM", "TauV_BC", "EtaISM"}
    for band in bands:
        expected.update((f"Mag_{band}", f"MagNoDust_{band}"))
        if level >= 1:
            expected.update((f"MagApp_{band}", f"MagAppNoDust_{band}"))
    if level >= 2:
        expected.update(("Wavelength", "Spectrum", "SpectrumYoung", "SpectrumOld"))
    return expected


def _check_numeric_dataset(dataset, name, nrows, errors):
    if dataset.ndim == 0:
        errors.append(f"{name}: expected an array, found a scalar")
        return
    if name != "Wavelength" and dataset.shape[0] != nrows:
        errors.append(f"{name}: expected {nrows} rows, found {dataset.shape[0]}")
        return

    if name == "Wavelength":
        values = dataset[:]
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            errors.append("Wavelength: expected a finite one-dimensional array")
        elif len(values) and (np.any(values <= 0) or np.any(np.diff(values) <= 0)):
            errors.append("Wavelength: values must be positive and strictly increasing")
        return

    for start in range(0, nrows, 512):
        values = dataset[start:min(start + 512, nrows)]
        if np.any(np.isinf(values)):
            errors.append(f"{name}: contains infinite values")
            return
        if not name.startswith("Mag") and np.any(np.isnan(values)):
            errors.append(f"{name}: contains unexpected NaN values")
            return
        if name in {"LIR", "TauV_ISM", "TauV_BC", "Spectrum",
                    "SpectrumYoung", "SpectrumOld"} and np.any(values < 0):
            rows = np.unique(np.nonzero(values < 0)[0]) + start
            errors.append(f"{name}: negative values (min {values.min():.3g}, max {np.max(values):.3g}; "
                          f"first at rows {rows[:3].tolist()})")
            return
        if name == "EtaISM" and np.any(values > 0):
            errors.append(f"{name}: contains positive slopes")
            return


def _check_source_alignment(sed_path, sed_file, errors):
    model_name = _text(sed_file["Header"].attrs.get("ModelFile", ""))
    model_path = sed_path.parent / model_name
    if not model_name or not model_path.is_file():
        errors.append(f"source model not found beside SED file: {model_name or '(no ModelFile header)'}")
        return None

    try:
        with h5py.File(model_path, "r") as model:
            model_header = sed_file["Header"].attrs
            sim = model["Header/Simulation"].attrs
            runtime = model["Header/Runtime"].attrs
            for sed_key, model_value in (
                ("hubble_h", sim["hubble_h"]),
                ("omega_matter", sim["omega_matter"]),
                ("omega_lambda", sim["omega_lambda"]),
                ("RecycleFraction", runtime["RecycleFraction"]),
            ):
                if sed_key not in model_header or not np.isclose(
                    float(model_header[sed_key]), float(model_value), rtol=1e-7
                ):
                    errors.append(f"Header/{sed_key} does not match {model_path.name}")

            model_has_dust = any(
                "ColdDust" in model[snap] for snap in model
                if snap.startswith("Snap_")
            )
            expected_dust = "ColdDust" if model_has_dust else "none"
            if _text(model_header.get("DustFrom", "")) != expected_dust:
                errors.append(f"Header/DustFrom does not match {model_path.name}")

            for snap in sorted(k for k in sed_file if k.startswith("Snap_")):
                if snap not in model:
                    errors.append(f"{model_path.name}: missing {snap}")
                    continue
                sed_redshift = float(sed_file[snap].attrs.get("redshift", np.nan))
                model_redshift = float(model[snap].attrs.get("redshift", np.nan))
                if not np.isclose(sed_redshift, model_redshift, rtol=1e-7, atol=1e-9):
                    errors.append(f"{model_path.name}:{snap}: redshift does not match")
                if "GalaxyIndex" not in model[snap]:
                    errors.append(f"{model_path.name}:{snap}: missing GalaxyIndex")
                    continue
                got = sed_file[snap]["GalaxyIndex"][:]
                expected = model[snap]["GalaxyIndex"][:]
                if not np.array_equal(got, expected):
                    errors.append(f"{model_path.name}:{snap}: GalaxyIndex order or values differ")
            return model_path
    except (OSError, KeyError, ValueError) as exc:
        errors.append(f"could not cross-check {model_path}: {exc}")
        return None


def validate_file(path, check_model=True):
    """Return (errors, model path or None, level, bands) for one SED file."""
    errors = []
    model_path = None
    level = 0
    bands = ()
    try:
        with h5py.File(path, "r") as sed_file:
            if "Header" not in sed_file:
                return ["missing Header group"], None, level, bands
            header = sed_file["Header"].attrs
            if "MentariOutput" not in header or "Bands" not in header:
                errors.append("Header is missing MentariOutput or Bands")
                return errors, None, level, bands
            level = int(header["MentariOutput"])
            bands = tuple(b.strip() for b in _text(header["Bands"]).split(",") if b.strip())
            dust_from = _text(header.get("DustFrom", ""))
            if level not in (0, 1, 2):
                errors.append(f"invalid MentariOutput level: {level}")
                return errors, None, level, bands
            if not bands:
                errors.append("Header/Bands is empty")

            snapshots = sorted(k for k in sed_file if k.startswith("Snap_"))
            if not snapshots:
                errors.append("no Snap_N groups found")
            if check_model:
                model_path = _check_source_alignment(path, sed_file, errors)
            else:
                model_name = _text(header.get("ModelFile", ""))
                candidate = path.parent / model_name
                if model_name and candidate.is_file():
                    model_path = candidate

            required = _expected_datasets(level, bands)
            for snap in snapshots:
                group = sed_file[snap]
                if "GalaxyIndex" not in group:
                    errors.append(f"{snap}: missing GalaxyIndex")
                    continue
                ids = group["GalaxyIndex"][:]
                nrows = len(ids)
                if len(np.unique(ids)) != nrows:
                    errors.append(f"{snap}: GalaxyIndex contains duplicates")
                if int(group.attrs.get("num_gals", -1)) != nrows:
                    errors.append(f"{snap}: num_gals attribute does not match GalaxyIndex")
                missing = sorted(required.difference(group.keys()))
                if missing:
                    errors.append(f"{snap}: missing datasets {', '.join(missing)}")
                for name, dataset in group.items():
                    if not isinstance(dataset, h5py.Dataset):
                        errors.append(f"{snap}/{name}: expected a dataset")
                        continue
                    found = []
                    _check_numeric_dataset(dataset, name, nrows, found)
                    errors.extend(f"{snap}/{e}" for e in found)

                if level >= 1 and float(group.attrs.get("redshift", 0.0)) == 0:
                    for band in bands:
                        for prefix in ("MagApp_", "MagAppNoDust_"):
                            name = prefix + band
                            if name in group and not np.all(np.isnan(group[name][:])):
                                errors.append(f"{snap}/{name}: must be NaN at redshift zero")
                if level >= 2 and "Wavelength" in group:
                    n_wave = len(group["Wavelength"])
                    for name in ("Spectrum", "SpectrumYoung", "SpectrumOld"):
                        if name in group and group[name].shape != (nrows, n_wave):
                            errors.append(
                                f"{snap}/{name}: expected shape ({nrows}, {n_wave}), "
                                f"found {group[name].shape}"
                            )
                if dust_from.lower() == "none":
                    for name in ("LIR", "TauV_ISM", "TauV_BC", "EtaISM"):
                        if name in group and np.any(group[name][:] != 0):
                            errors.append(f"{snap}/{name}: must be zero when DustFrom is none")

        return errors, model_path, level, bands
    except (OSError, KeyError, ValueError) as exc:
        return [f"could not read {path}: {exc}"], None, level, bands


def _source_volume(model_paths):
    """Return total physical volume and h from the matching source models."""
    volumes = []
    hubbles = []
    boxes = []
    for path in model_paths:
        if path is None:
            continue
        with h5py.File(path, "r") as model:
            sim = model["Header/Simulation"].attrs
            runtime = model["Header/Runtime"].attrs
            h = float(sim["hubble_h"])
            box = float(sim["box_size"])
            fraction = float(runtime["frac_volume_processed"])
            volumes.append((box / h) ** 3 * fraction)
            hubbles.append(h)
            boxes.append(box)
    if not volumes:
        return None, None
    if not np.allclose(hubbles, hubbles[0]) or not np.allclose(boxes, boxes[0]):
        raise ValueError("input models have inconsistent Hubble_h or box_size")
    return float(sum(volumes)), hubbles[0]


def _snapshot_groups(paths, selector=None):
    """Collect (path, snap, redshift) tuples, ordered by snapshot number."""
    found = []
    for path in paths:
        with h5py.File(path, "r") as sed_file:
            for snap in sed_file:
                if not snap.startswith("Snap_"):
                    continue
                number = int(snap[5:])
                if selector is not None and number != selector:
                    continue
                found.append((path, snap, float(sed_file[snap].attrs["redshift"])))
    return sorted(found, key=lambda item: (int(item[1][5:]), _natural_key(item[0])))


def _plot_evolution(paths, output_dir, bands):
    preferred = next((b for b in ("Sdss_r", *bands) if b in bands), bands[0] if bands else None)
    if preferred is None:
        return
    no_dust = True
    for path in paths:
        with h5py.File(path, "r") as sed_file:
            no_dust &= _text(sed_file["Header"].attrs.get("DustFrom", "")).lower() == "none"
    series = {}
    for path, snap, redshift in _snapshot_groups(paths):
        with h5py.File(path, "r") as sed_file:
            group = sed_file[snap]
            mag_name = f"Mag_{preferred}"
            if mag_name not in group or "LIR" not in group:
                continue
            mags = group[mag_name][:]
            lir = group["LIR"][:]
        finite_mag = mags[np.isfinite(mags)]
        positive_lir = lir[np.isfinite(lir) & (lir > 0)]
        row = series.setdefault(int(snap[5:]), [redshift, [], []])
        row[1].extend(finite_mag.tolist())
        row[2].extend(np.log10(positive_lir).tolist())

    snaps = sorted(series, key=lambda s: series[s][0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, key, label in (
        (axes[0], 1, f"Absolute AB magnitude ({preferred})"),
        (axes[1], 2, r"$\log_{10}(L_{\rm IR}/L_\odot)$"),
    ):
        x, median, low, high = [], [], [], []
        for snap in snaps:
            z = series[snap][0]
            values = np.asarray(series[snap][key])
            if values.size:
                x.append(z)
                median.append(np.median(values))
                low.append(np.percentile(values, 16))
                high.append(np.percentile(values, 84))
        if x:
            axis.plot(x, median, marker="o", ms=3)
            axis.fill_between(x, low, high, alpha=0.2)
        else:
            message = (
                "No finite magnitudes"
                if key == 1
                else "No dust: LIR = 0" if no_dust else "No positive LIR values"
            )
            axis.text(0.5, 0.5, message, ha="center", va="center",
                      transform=axis.transAxes)
        axis.set_xlabel("Redshift")
        axis.set_ylabel(label)
        axis.invert_xaxis()
        axis.grid(alpha=0.25)
    fig.tight_layout()
    out = output_dir / "sed_evolution.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def _plot_spectra(paths, output_dir, bands):
    candidates = []
    for path, snap, redshift in _snapshot_groups(paths):
        if abs(redshift) > 0.01:
            continue
        with h5py.File(path, "r") as sed_file:
            group = sed_file[snap]
            if not all(name in group for name in ("Wavelength", "Spectrum", "SpectrumYoung", "SpectrumOld")):
                continue
            band = next((name for name in ("Sdss_r", "Sdss_i", "Sdss_g", "Sdss_u", "Sdss_z", *bands)
                         if f"MagNoDust_{name}" in group), None)
            if band is None:
                continue
            mags = group[f"MagNoDust_{band}"][:]
            for row in np.flatnonzero(np.isfinite(mags)):
                candidates.append((float(mags[row]), path, snap, int(row), int(group["GalaxyIndex"][row])))
    if not candidates:
        print("  no z=0 level-2 spectra with finite Sdss_r magnitudes; spectrum plot skipped")
        return

    candidates.sort(key=lambda item: item[0])
    chosen = list(dict.fromkeys(
        candidates[round(q * (len(candidates) - 1))] for q in (0.1, 0.5, 0.9)
    ))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for mag, path, snap, row, galaxy_id in chosen:
        with h5py.File(path, "r") as sed_file:
            group = sed_file[snap]
            wave = group["Wavelength"][:]
            dusty = group["Spectrum"][row]
            intrinsic = group["SpectrumYoung"][row] + group["SpectrumOld"][row]
        good_dust = np.isfinite(dusty) & (dusty > 0)
        good_intrinsic = np.isfinite(intrinsic) & (intrinsic > 0)
        label = f"{path.stem}, GalaxyIndex {galaxy_id}, M_r={mag:.1f}"
        ax.plot(wave[good_dust], (wave * dusty)[good_dust], label=label)
        ax.plot(wave[good_intrinsic], (wave * intrinsic)[good_intrinsic],
                ls=":", alpha=0.75)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Rest-frame wavelength [$\AA$]")
    ax.set_ylabel(r"$\lambda L_\lambda$ [$L_\odot$]")
    ax.grid(which="both", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = output_dir / "sed_spectra_z0.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def _plot_luminosity_functions(paths, output_dir, volume, h, bands):
    if volume is None or h is None:
        print("  source model volume unavailable; observational luminosity functions skipped")
        return
    z0_groups = [(p, snap) for p, snap, z in _snapshot_groups(paths) if abs(z) <= 0.01]
    if not z0_groups:
        print("  no snapshot with redshift <= 0.01; observational luminosity functions skipped")
        return

    available = [band for band in OBSERVATIONS if band in bands]
    if not available:
        print("  none of the bands have bundled Driver et al. (2012) references")
        return
    ncol = min(len(available), 5)
    nrow = -(-len(available) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), sharey=True, squeeze=False)
    for axis in axes.flat[len(available):]:
        axis.set_visible(False)
    for axis, band in zip(axes.flat, available):
        all_mags = []
        for path, snap in z0_groups:
            with h5py.File(path, "r") as sed_file:
                name = f"Mag_{band}"
                if name in sed_file[snap]:
                    all_mags.extend(sed_file[snap][name][:].tolist())
        all_mags = np.asarray(all_mags, dtype=float)
        obs_path = ROOT / "data" / "lf2" / OBSERVATIONS[band][1]
        obs = np.loadtxt(obs_path, comments="#")
        obs_mag, obs_phi, obs_err = obs[:, 0], obs[:, 1], obs[:, 2]
        good = obs_phi > 0
        obs_mag, obs_phi, obs_err = obs_mag[good], obs_phi[good], obs_err[good]
        obs_phi *= h**3 * DRIVER_PER_MAG   # per Mpc^3 per mag
        obs_err *= h**3 * DRIVER_PER_MAG
        # Error bars larger than phi reach down to the bottom of the panel.
        lower = np.log10(np.maximum(obs_phi - obs_err, obs_phi * 1e-2))
        axis.errorbar(obs_mag, np.log10(obs_phi),
                      yerr=[np.log10(obs_phi) - lower, np.log10(obs_phi + obs_err) - np.log10(obs_phi)],
                      fmt="o", ms=3, color="black", capsize=2, label="Driver+12 (GAMA)")

        lo = float(np.min(obs_mag) - 2 * BIN_WIDTH)   # where GAMA has data
        hi = float(np.max(obs_mag) + 2 * BIN_WIDTH)
        bins = np.arange(lo, hi + BIN_WIDTH * 0.5, BIN_WIDTH)
        model = all_mags[np.isfinite(all_mags)] - 5 * np.log10(h)   # M - 5 log10 h
        counts, edges = np.histogram(model, bins=bins)
        centres = 0.5 * (edges[:-1] + edges[1:])
        phi = counts / volume / BIN_WIDTH
        nonzero = phi > 0
        if np.any(nonzero):
            axis.plot(centres[nonzero], np.log10(phi[nonzero]), lw=1.8,
                      label="SAGE26 + Mentari")
        nodust = _z0_values(paths, [f"MagNoDust_{band}"])[f"MagNoDust_{band}"]
        if nodust is not None:
            counts, _ = np.histogram(nodust[np.isfinite(nodust)] - 5 * np.log10(h), bins=bins)
            phi = counts / volume / BIN_WIDTH
            axis.plot(centres[phi > 0], np.log10(phi[phi > 0]), lw=1.2, ls="--", label="no dust")
        axis.set_title(OBSERVATIONS[band][0])
        axis.set_xlabel(r"$M_{\rm AB} - 5\log_{10}h$")
        axis.set_xlim(hi, lo)
        axis.set_ylim(-6, -1)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$\log_{10}\phi$ [Mpc$^{-3}$ mag$^{-1}$]")
    fig.tight_layout()
    out = output_dir / "sed_luminosity_functions_z0.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def _z0_values(paths, names):
    """Each dataset in names, joined over the z = 0 groups of every file."""
    out = {n: [] for n in names}
    for path, snap, z in _snapshot_groups(paths):
        if abs(z) > 0.01:
            continue
        with h5py.File(path, "r") as sed_file:
            for n in names:
                if n in sed_file[snap]:
                    out[n].append(sed_file[snap][n][:].astype(float))
    return {n: np.concatenate(v) if v else None for n, v in out.items()}


def _plot_ir_luminosity_functions(paths, output_dir, volume, h, bands):
    """The 250, 350 and 500 micron LFs against Vaccari et al. (2010)."""
    available = [(b, lam, col) for b, lam, col in VACCARI if b in bands]
    if volume is None or not available:
        print("  no SPIRE bands or volume; far-infrared luminosity functions skipped")
        return
    mags = _z0_values(paths, [f"Mag_{b}" for b, _, _ in available])
    obs = np.loadtxt(ROOT / "data" / "lf2" / "lfs_SPIRE_z0_vaccari10.data")
    fig, axes = plt.subplots(1, len(available), figsize=(4.2 * len(available), 4.2), sharey=True, squeeze=False)
    for axis, (band, lam, col) in zip(axes[0], available):
        m = mags[f"Mag_{band}"]
        if m is None:
            continue
        # nu L_nu [L_sun] from the absolute AB magnitude (10 pc).
        l_nu = 4 * np.pi * (10 * PC_CM) ** 2 * 10 ** (-0.4 * (m + 48.6))       # erg/s/Hz
        nu_l = l_nu * C_MICRON / lam / 3.828e33
        logl = np.log10(nu_l[np.isfinite(nu_l) & (nu_l > 0)])
        edges = np.arange(6.0, 12.6, 0.25)
        counts, _ = np.histogram(logl, edges)
        phi = counts / volume / 0.25
        good = phi > 0
        axis.plot((0.5 * (edges[1:] + edges[:-1]))[good], np.log10(phi[good]), lw=1.8, label="SAGE26 + Mentari")
        has = obs[:, col] != 0                      # 0 marks no data
        phi_o, err_o = 10 ** obs[has, col], 10 ** obs[has, col + 1]   # columns are log10 phi, log10 error
        axis.errorbar(obs[has, 0], np.log10(phi_o),
                      yerr=[np.log10(phi_o) - np.log10(np.maximum(phi_o - err_o, 1e-30)),
                            np.log10(phi_o + err_o) - np.log10(phi_o)],
                      fmt="o", ms=3, color="black", capsize=2, label="Vaccari+10 (HerMES)")
        axis.set_title(f"{lam:.0f} micron")
        axis.set_xlabel(r"$\log_{10}(\nu L_\nu / L_\odot)$")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0, 0].set_ylabel(r"$\log_{10}\phi$ [Mpc$^{-3}$ dex$^{-1}$]")
    fig.tight_layout()
    out = output_dir / "sed_luminosity_functions_fir_z0.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def _sdss_colours(path):
    """{M_r - 5 log10 h: (colour, probability density)} from an SDSS file."""
    blocks, current = {}, None
    for line in open(path):
        if "Mr_Pet=" in line:
            current = float(line.split("Mr_Pet=")[1].split(")")[0])
            blocks[current] = []
        elif not line.startswith("#") and line.strip() and current is not None:
            blocks[current].append([float(x) for x in line.split()[:2]])
    return {k: np.array(v) for k, v in blocks.items()}


def _plot_colours(paths, output_dir, h, bands):
    """u-r and g-r distributions in bins of M_r against SDSS, with and
    without dust (Petrosian colours in SDSS, total in the model)."""
    needed = {b for c in COLOURS for b in c[:2]}
    if h is None or not needed.issubset(bands):
        print("  colours need Sdss_u, Sdss_g and Sdss_r; colour plot skipped")
        return
    names = [f"{p}_{b}" for b in needed for p in ("Mag", "MagNoDust")]
    v = _z0_values(paths, names)
    fig, axes = plt.subplots(len(COLOURS), 6, figsize=(20, 6.5), sharey="row")
    for row, (blue, red, label, fname, width) in enumerate(COLOURS):
        sdss = _sdss_colours(ROOT / "data" / "Colours" / fname)
        for axis, mr in zip(axes[row], sorted(sdss, reverse=True)):
            obs = sdss[mr]
            axis.plot(obs[:, 0], obs[:, 1], color="black", lw=1.5, label="SDSS (Blanton+05)")
            edges = np.r_[obs[:, 0] - width / 2, obs[-1, 0] + width / 2]
            for prefix, ls, lab in (("Mag", "-", "SAGE26 + Mentari"), ("MagNoDust", "--", "no dust")):
                m_r = v[f"{prefix}_{red}"] - 5 * np.log10(h)
                col = v[f"{prefix}_{blue}"] - v[f"{prefix}_{red}"]
                sel = np.isfinite(col) & (np.abs(m_r - mr) <= MR_HALF_WIDTH)
                if sel.sum() > 0:
                    dens, _ = np.histogram(col[sel], edges, density=True)
                    axis.plot(obs[:, 0], dens, ls=ls, color="tab:red", lw=1.3,
                              label=f"{lab} ({sel.sum()})" if prefix == "Mag" else lab)
            axis.set_title(rf"$M_r - 5\log h = {mr:+.2f}$", fontsize=9)
            axis.set_xlabel(label)
            axis.legend(fontsize=6)
        axes[row, 0].set_ylabel("probability density")
    fig.tight_layout()
    out = output_dir / "sed_colours_z0.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="*", help=f"SED file(s), directory, or glob (default: {DEFAULT_INPUT})")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="plot directory (default: <first SED directory>/plots/sed-validation)")
    parser.add_argument("--no-model-check", action="store_true",
                        help="skip GalaxyIndex checks against each SED file's source model")
    parser.add_argument("--no-observations", action="store_true",
                        help="skip the bundled z=0 Driver et al. luminosity-function comparison")
    parser.add_argument("--no-plots", action="store_true", help="run data checks only")
    args = parser.parse_args(argv)

    paths = resolve_inputs(args.input)
    if not paths:
        parser.error(f"no SED files found for: {' '.join(args.input) or DEFAULT_INPUT}")
    output_dir = args.output_dir or paths[0].parent / "plots" / "sed-validation"
    errors = []
    model_paths = []
    bands = ()
    level = 0
    for path in paths:
        file_errors, model_path, file_level, file_bands = validate_file(
            path, check_model=not args.no_model_check
        )
        if file_errors:
            errors.extend(f"{path}: {message}" for message in file_errors)
            print(f"FAIL {path}")
        else:
            print(f"PASS {path}")
        if model_path is not None:
            model_paths.append(model_path)
        level = max(level, file_level)
        if not bands:
            bands = file_bands
        elif file_bands != bands:
            errors.append(f"{path}: Bands differ from the first SED file")

    if errors:
        for error in errors:
            print(f"  ERROR: {error}", file=sys.stderr)
        print(f"Validation failed: {len(errors)} error(s); plots skipped.", file=sys.stderr)
        return 1
    if not args.no_plots:
        output_dir.mkdir(parents=True, exist_ok=True)
        _plot_evolution(paths, output_dir, bands)
        if level >= 2:
            _plot_spectra(paths, output_dir, bands)
        else:
            print("  MentariOutput < 2; spectrum plot skipped")
        if not args.no_observations:
            try:
                volume, h = _source_volume(model_paths)
                _plot_luminosity_functions(paths, output_dir, volume, h, bands)
                _plot_ir_luminosity_functions(paths, output_dir, volume, h, bands)
                _plot_colours(paths, output_dir, h, bands)
            except (OSError, KeyError, ValueError) as exc:
                print(f"  observational comparison skipped: {exc}", file=sys.stderr)
                errors.append(f"observational comparison failed: {exc}")
    if errors:
        print(f"Validation failed: {len(errors)} error(s).", file=sys.stderr)
        return 1
    print(f"Validation passed for {len(paths)} SED file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
