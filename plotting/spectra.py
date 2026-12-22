#!/usr/bin/env python
"""
spectra.py -- rest-frame spectra of SAGE26 galaxies.

Picks galaxies by GalaxyIndex or by type and stellar mass, at one or more
redshifts, and plots their spectra (lambda L_lambda): each galaxy, or the
median of a selection with its 16-84 per cent range (--stack).

The spectra are built by Mentari's method (sed/mentari_sed.py) from the
galaxies' star-formation and metal-history bins, so the run needs
SaveFullSFH 1 and SaveFullMH 1.  With dust (DustySAGEMode) they are seen
through it, by the run's own MentariSEDOn method.  When the run's SED files
already hold spectra (MentariOutput 2) they are read instead; --rebuild
builds them anyway.  Both give the same spectra.

Examples:
    python plotting/spectra.py output/millennium/ --select starforming --mstar 10 10.5 --n 5
    python plotting/spectra.py output/millennium/ --select quiescent --mstar 11 12 --stack --z 0 1 2
    python plotting/spectra.py output/millennium/ --galaxy 1000000000123 --z 0 0.5 1 2
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sed"))
import mentari_sed as ms  # noqa: E402

SSFR_CUT = -11.0  # log10 sSFR [yr^-1] dividing quiescent from star-forming, as allresults
HISTORIES = ("SFHMassDisk", "SFHMassBulge", "MHMetalsDisk", "MHMetalsBulge")


def model_files(path):
    """model_N.hdf5 files of a run directory (or a single file / glob)."""
    if os.path.isdir(path):
        path = os.path.join(path, "model_*.hdf5")
    files = [f for f in sorted(glob.glob(path)) if "_sed_" not in f and "_histories_" not in f]
    files = [f for f in files if os.path.basename(f).rpartition("_")[2][:-5].isdigit()]
    if not files:
        sys.exit(f"No model_N.hdf5 files in {path}")
    return sorted(files, key=lambda f: int(os.path.basename(f).rpartition("_")[2][:-5]))


def sed_file(model):
    path = str(ms.out_path(Path(model)))
    return path if os.path.isfile(path) else None


def pick_snaps(files, snaps, zs):
    with h5py.File(files[0], "r") as f:
        have = sorted(int(k[5:]) for k in f if k.startswith("Snap_"))
        z_of = {s: float(f[f"Snap_{s}"].attrs["redshift"]) for s in have}
    if snaps:
        bad = [s for s in snaps if s not in have]
        if bad:
            sys.exit(f"Snapshots {bad} not in the output (it has {have})")
        return snaps, z_of
    if zs:
        picked = []
        for z in zs:
            s = min(have, key=lambda s: abs(z_of[s] - z))
            print(f"z = {z:g}: Snap_{s} (z = {z_of[s]:.2f})" + (", already chosen" if s in picked else ""))
            if s not in picked:
                picked.append(s)
        return picked, z_of
    return [max(have)], z_of


def select(files, snap, args, h):
    """[(file index, row, GalaxyIndex, log10 M*)] of the chosen galaxies at snap."""
    rows = []
    for i, path in enumerate(files):
        with h5py.File(path, "r") as f:
            g = f[f"Snap_{snap}"]
            if len(g["GalaxyIndex"]) == 0:
                continue
            ids = g["GalaxyIndex"][:]
            if args.galaxy:
                keep = np.isin(ids, args.galaxy)
            else:
                need = ["StellarMass"] + (["Type"] if args.select in ("central", "satellite") else []) + \
                       (["SfrDisk", "SfrBulge"] if args.select in ("starforming", "quiescent") else [])
                missing = [k for k in need if k not in g]
                if missing:
                    sys.exit(f"--select {args.select} needs {missing}, which this output leaves out (OutputFields)")
                mstar = g["StellarMass"][:] * 1e10 / h
                keep = (mstar > 10 ** args.mstar[0]) & (mstar < 10 ** args.mstar[1])
                if args.select == "central":
                    keep &= g["Type"][:] == 0
                elif args.select == "satellite":
                    keep &= g["Type"][:] > 0
                elif args.select in ("starforming", "quiescent"):
                    ssfr = np.log10(np.maximum(g["SfrDisk"][:] + g["SfrBulge"][:], 1e-30) / np.maximum(mstar, 1e-30))
                    keep &= (ssfr > SSFR_CUT) if args.select == "starforming" else (ssfr <= SSFR_CUT)
            logm = np.log10(np.maximum(g["StellarMass"][:] * 1e10 / h, 1e-30)) if "StellarMass" in g else np.full(len(ids), np.nan)
            rows += [(i, int(r), int(ids[r]), float(logm[r])) for r in np.flatnonzero(keep)]
    if args.galaxy:
        return rows
    limit = args.max_stack if args.stack else args.n
    if len(rows) > limit:
        pick = np.random.default_rng(args.seed).choice(len(rows), limit, replace=False)
        rows = [rows[k] for k in sorted(pick)]
    return rows


def spectra(files, snap, chosen, rebuild, method_arg, no_dust=False):
    """Wavelength, and the spectra through the dust and of the stars alone, of the chosen
    galaxies (in their order).  Read from the SED files when they hold spectra (and, with
    no_dust, the stars-alone ones), else built."""
    wave, dusty, stars, source = None, {}, {}, set()
    for i, path in enumerate(files):
        rows = sorted(r for fi, r, _, _ in chosen if fi == i)
        if not rows:
            continue
        sed = sed_file(path)
        with h5py.File(path, "r") as f:
            g = f[f"Snap_{snap}"]
            stored = False
            if sed and not rebuild:
                with h5py.File(sed, "r") as s:
                    sg = s[f"Snap_{snap}"] if f"Snap_{snap}" in s else None
                    # MentariSpectra 1 stores Spectrum alone (no stars-alone line), and
                    # MentariSpectraMinLogMass leaves NaN rows: those are built instead
                    both = sg is not None and "SpectrumYoung" in sg
                    if sg is not None and "Spectrum" in sg and (both or not no_dust):
                        d = sg["Spectrum"][rows]
                        if not np.isnan(d).all(axis=1).any():
                            wave = sg["Wavelength"][:]
                            y, o = (sg["SpectrumYoung"][rows], sg["SpectrumOld"][rows]) if both else (d * np.nan, d * 0)
                            for k, r in enumerate(rows):
                                dusty[(i, r)], stars[(i, r)] = d[k].astype(float), (y[k] + o[k]).astype(float)
                            stored = True
                            source.add("read from the SED files (MentariOutput 2)")
            if stored:
                continue
            missing = [k for k in HISTORIES if k not in g]
            if missing:
                sys.exit(f"{path}: no {missing}. Building spectra needs SaveFullSFH 1 and SaveFullMH 1 "
                         f"(or SED files written with MentariOutput 2).")
            sim, run = f["Header/Simulation"].attrs, f["Header/Runtime"].attrs
            h, om, ol = float(sim["hubble_h"]), float(sim["omega_matter"]), float(sim["omega_lambda"])
            R, mf = float(run["RecycleFraction"]), 1e10 / h
            method = method_arg or int(run.get("MentariSEDOn", 0)) or 1
            sfh = (g["SFHMassDisk"][rows].astype(float) + g["SFHMassBulge"][rows]) * mf / (1 - R)
            mh = (g["MHMetalsDisk"][rows].astype(float) + g["MHMetalsBulge"][rows]) * mf / (1 - R)
            dust = None
            if "ColdDust" in g:
                dust = (g["ColdDust"][rows] * mf, g["ColdGas"][rows] * mf,
                        g["DiskRadius"][rows].astype(float) / h, g["GalaxyIndex"][rows])
            out = ms.light(sfh, mh, ms._snap_list(path, None), snap, h, om, ol, bands=("Sdss_r",), dust=dust,
                           z=float(g.attrs["redshift"]), level=2, method=method)
            wave = out["Wavelength"]
            for k, r in enumerate(rows):
                dusty[(i, r)] = out["Spectrum"][k].astype(float)
                stars[(i, r)] = (out["SpectrumYoung"][k] + out["SpectrumOld"][k]).astype(float)
            source.add(f"built from the history bins (method {method}, " + ("with dust" if dust else "no dust in the run") + ")")
    keys = [(fi, r) for fi, r, _, _ in chosen]
    return wave, np.array([dusty[k] for k in keys]), np.array([stars[k] for k in keys]), source


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run directory (or model_N.hdf5 file / glob)")
    ap.add_argument("--z", type=float, nargs="+", help="redshifts: the nearest output snapshots (default: the latest)")
    ap.add_argument("--snap", type=int, nargs="+", help="snapshot numbers instead of --z")
    ap.add_argument("--galaxy", type=int, nargs="+", help="GalaxyIndex values (a galaxy keeps it through time)")
    ap.add_argument("--select", default="all", choices=("all", "central", "satellite", "starforming", "quiescent"),
                    help=f"type of galaxy (star-forming: log sSFR > {SSFR_CUT})")
    ap.add_argument("--mstar", type=float, nargs=2, default=(10.0, 11.0), metavar=("LO", "HI"),
                    help="log10 stellar mass range [Msun] (default 10 11)")
    ap.add_argument("--n", type=int, default=5, help="galaxies drawn from the selection (default 5)")
    ap.add_argument("--stack", action="store_true", help="the median spectrum of the selection, with 16-84%%")
    ap.add_argument("--max-stack", type=int, default=2000, help="galaxies drawn for --stack (default 2000)")
    ap.add_argument("--no-dust", action="store_true", help="the stars alone")
    ap.add_argument("--rebuild", action="store_true", help="build the spectra even when the SED files hold them")
    ap.add_argument("--method", type=int, choices=(1, 2), help="Mentari method (default: the run's MentariSEDOn, else 1)")
    ap.add_argument("--seed", type=int, default=2222)
    ap.add_argument("-o", "--output", help="figure file (default <run>/plots/spectra_<...>.png)")
    args = ap.parse_args(argv)

    files = model_files(args.run)
    with h5py.File(files[0], "r") as f:
        h = float(f["Header/Simulation"].attrs["hubble_h"])
    snaps, z_of = pick_snaps(files, args.snap, args.z)

    fig, ax = plt.subplots(figsize=(9, 6))
    colours = plt.cm.viridis(np.linspace(0, 0.85, max(len(snaps), 1))) if (args.stack or len(snaps) > 1) else None
    sources, drawn = set(), 0
    for k, snap in enumerate(snaps):
        chosen = select(files, snap, args, h)
        if not chosen:
            print(f"Snap_{snap} (z = {z_of[snap]:.2f}): no galaxies selected")
            continue
        wave, dusty, stars, source = spectra(files, snap, chosen, args.rebuild, args.method, args.no_dust)
        sources |= source
        spec = stars if args.no_dust else dusty
        lam_l = wave * spec
        zlabel = f"z = {z_of[snap]:.2f}"
        if args.stack:
            pos = np.where(lam_l > 0, lam_l, np.nan)
            lo, med, hi = np.nanpercentile(pos, (16, 50, 84), axis=0)
            ax.fill_between(wave, lo, hi, color=colours[k], alpha=0.2, lw=0)
            ax.plot(wave, med, color=colours[k], lw=1.5, label=f"{zlabel}: median of {len(chosen)}")
        else:
            for j, (_, _, gid, logm) in enumerate(chosen):
                c = colours[k] if colours is not None and not args.galaxy else None
                label = f"{zlabel}, GalaxyIndex {gid}, log M* = {logm:.2f}"
                w = lam_l[j] > 0
                line, = ax.plot(wave[w], lam_l[j][w], lw=1, color=c, label=label)
                if not args.no_dust:
                    ws = stars[j] > 0
                    ax.plot(wave[ws], (wave * stars[j])[ws], lw=0.8, ls=":", color=line.get_color())
        drawn += len(chosen)
        print(f"Snap_{snap} (z = {z_of[snap]:.2f}): {len(chosen)} galaxies, spectra {', '.join(sorted(source))}")
    if drawn == 0:
        sys.exit("No galaxies to plot")
    if not args.no_dust and not args.stack:
        ax.plot([], [], ls=":", color="grey", label="stars alone (no dust)")
    top = ax.get_ylim()[1]
    ax.set(xscale="log", yscale="log", ylim=(top * 1e-7, top * 2), xlim=(900, 2e7 if not args.no_dust else 1e6))
    ax.set_xlabel(r"Rest-frame wavelength ($\AA$)")
    ax.set_ylabel(r"$\lambda L_\lambda\ (L_\odot)$")
    what = f"GalaxyIndex {', '.join(map(str, args.galaxy))}" if args.galaxy else \
        f"{args.select}, {args.mstar[0]:g} < log M* < {args.mstar[1]:g}"
    ax.set_title(f"{what}" + (" (stars alone)" if args.no_dust else ""), fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout()

    out = args.output
    if out is None:
        tag = "galaxies" if args.galaxy else f"{args.select}_{args.mstar[0]:g}-{args.mstar[1]:g}"
        tag += "_stack" if args.stack else ""
        tag += "_z" + "-".join(f"{z_of[s]:.1f}" for s in snaps)
        plots = os.path.join(os.path.dirname(os.path.abspath(files[0])), "plots")
        os.makedirs(plots, exist_ok=True)
        out = os.path.join(plots, f"spectra_{tag}.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
