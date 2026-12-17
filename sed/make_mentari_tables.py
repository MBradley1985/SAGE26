#!/usr/bin/env python3
"""
make_mentari_tables.py -- pack Mentari's tables into one compact HDF5 file.

Reads, once, the tables Mentari (Triani, Croton & Sinha 2020; Triani et al.
2023) builds galaxy light from, with Mentari's own readers, and writes them
to sed/data/mentari_tables.hdf5 for sed/mentari_sed.py:

  bc03/        Bruzual & Charlot (2003) simple stellar populations, Chabrier
               IMF, hr resolution: luminosity (L_sun / A per Msun formed) at
               6 metallicities x 221 ages x 6900 wavelengths (float32)
  filters/     every filter curve of Mentari's read_filters (allfilters.dat,
               from FSPS), wavelength (A) and response
  dale/        Dale et al. (2014) infrared templates (spectra.0.00AGN.dat:
               wavelength in micron, log10 of each template) and the
               log f_nu(60/100) index of each (alpha.dat), for the Marcillac
               et al. (2006) choice
  safarzadeh/  Safarzadeh et al. (2016) far-infrared templates: log L_IR,
               log M_dust, lambda L_lambda / L_IR, wavelength (micron)

Run: python sed/make_mentari_tables.py /path/to/mentari

SAGE26 -- released under MIT (see LICENSE).
"""

import argparse
import importlib.util
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

BC03_FILES = (22, 32, 42, 52, 62, 72)  # Z = 0.0001 ... 0.05
BC03_Z = (0.0001, 0.0004, 0.004, 0.008, 0.02, 0.05)
N_AGE, N_WAVE = 221, 6900
OUT = Path(__file__).resolve().parent / "data" / "mentari_tables.hdf5"

# Rows of allfilters.dat that read_filters slices wrongly: NUV and F110W
# began at the first row of the filter before them (FUV, F105W), and
# WFPC2_F300W's wavelengths are named WPC2_F300W_wave.  Every other filter
# is taken as Mentari slices it.
CORRECTED_ROWS = {
    "GALEX_NUV": (336369, 337710),
    "WFC3IR_F110W": (293339, 302340),
    "WFPC2_F300W": (11788, 21788),
}


def load_mentari(src):
    """Mentari's mentari_v2 module, imported from its folder."""
    spec = importlib.util.spec_from_file_location("mentari_v2", src / "mentari_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bc03(mtr, src):
    """BC03 as generate_SED reads it: ages (yr), wavelengths (A), and
    luminosity (6, 221, 6900)."""
    lum = np.zeros((len(BC03_FILES), N_AGE, N_WAVE))
    for j, m in enumerate(BC03_FILES):
        f = mtr.open_file(str(src / "files" / f"bc2003_hr_m{m}_chab_ssp.ised_ASCII"))
        if j == 0:
            age = np.array(f[1:222])
            wave = np.array(f[236:7136])
        for i in range(N_AGE):
            start = 7137 + (N_WAVE + 54) * i
            lum[j, i] = f[start:start + N_WAVE]
    return age, wave, lum


def filters(mtr, src):
    """Every (name, wavelength, response) of Mentari's read_filters, which
    reads files/allfilters.dat relative to Mentari's folder."""
    here = os.getcwd()
    os.chdir(src)
    try:
        F = mtr.read_filters()
    finally:
        os.chdir(here)
    out = {}
    for name in sorted(vars(F)):
        if name.endswith("_wave") or name in ("wavelength", "response"):
            continue
        wave = getattr(F, name + "_wave", None)
        if wave is not None and len(wave) == len(getattr(F, name)):
            out[name] = (np.asarray(wave), np.asarray(getattr(F, name)))
    for name, (lo, hi) in CORRECTED_ROWS.items():
        out[name] = (F.wavelength[lo:hi], F.response[lo:hi])
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mentari", type=Path, help="Mentari folder (with mentari_v2.py and files/)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    src = args.mentari.resolve()
    mtr = load_mentari(src)

    age, wave, lum = bc03(mtr, src)
    curves = filters(mtr, src)
    dale = np.loadtxt(src / "files" / "spectra.0.00AGN.dat", unpack=True)
    _, log_fnu = np.loadtxt(src / "files" / "alpha.dat", unpack=True)
    here = os.getcwd()
    os.chdir(src)
    try:
        lir, mdust, sed, lam = mtr.load_templates_SUNRISE()
    finally:
        os.chdir(here)
    try:
        commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    gz = dict(compression="gzip", compression_opts=9, shuffle=True)
    with h5py.File(args.out, "w") as f:
        f.attrs["Description"] = ("Mentari's tables (Triani, Croton & Sinha 2020; Triani et al. 2023), "
                                  "packed by sed/make_mentari_tables.py")
        f.attrs["MentariCommit"] = commit
        g = f.create_group("bc03")
        g.attrs["Reference"] = "Bruzual & Charlot 2003, MNRAS 344, 1000; Chabrier IMF, hr"
        g.create_dataset("age_yr", data=age)
        g.create_dataset("wave_A", data=wave)
        g.create_dataset("Z", data=np.array(BC03_Z))
        g.create_dataset("lum", data=lum.astype(np.float32), **gz)
        g["lum"].attrs["Units"] = "L_sun / A per Msun formed; (Z, age, wave)"
        g = f.create_group("filters")
        g.attrs["Reference"] = "Mentari files/allfilters.dat (from FSPS), sliced by read_filters"
        g.attrs["CorrectedRows"] = "; ".join(f"{n} [{lo}:{hi}]" for n, (lo, hi) in CORRECTED_ROWS.items())
        for name, (w, r) in curves.items():
            h = g.create_group(name)
            h.create_dataset("wave_A", data=w)
            h.create_dataset("response", data=r)
        g = f.create_group("dale")
        g.attrs["Reference"] = "Dale et al. 2014, ApJ 784, 83; index: Marcillac et al. 2006"
        g.create_dataset("wave_micron", data=dale[0])
        g.create_dataset("log_spec", data=dale[1:], **gz)
        g.create_dataset("log_fnu_60_100", data=log_fnu)
        g = f.create_group("safarzadeh")
        g.attrs["Reference"] = "Safarzadeh, Hayward, Ferguson & Somerville 2016, ApJ 818, 62"
        g.create_dataset("log_lir", data=lir)
        g.create_dataset("log_mdust", data=mdust)
        g.create_dataset("sed", data=sed)
        g["sed"].attrs["Units"] = "lambda L_lambda / L_IR"
        g.create_dataset("wave_micron", data=lam)
    print(f"Wrote {args.out}: {len(curves)} filters, "
          f"{args.out.stat().st_size / 1e6:.1f} MB (Mentari {commit[:7]})")


if __name__ == "__main__":
    main()
