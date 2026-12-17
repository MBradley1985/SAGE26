#!/usr/bin/env bash
# MentariSEDOn validation: runs mini-Millennium with the SED post-processing on
# (MentariOutput 1, DustySAGEMode 1, the history toggles off so MentariSEDOn has
# to switch them on itself) and checks that
#   - an unknown band in MentariBands stops SAGE26 before any trees are read,
#   - the run writes model_sed_0.hdf5 and plotting/validate_seds.py passes it
#     (datasets, values, rows matching the model file),
#   - at z = 0 the stars alone (MagNoDust) give r- and K-band luminosity
#     functions that agree with GAMA (Driver et al. 2012) where the box samples
#     them well, the dust only dims the starlight from FUV to r, and the
#     250 micron luminosity function agrees with HerMES (Vaccari et al. 2010).
#     (With dust the bright end falls below GAMA: Mentari's dust over-attenuates
#     SAGE26's dusty galaxies, see docs/outputs.md.)
#     KNOWN FAILURE: with DustGrowthTimescale 100 (the default), which gives the
#     observed dust masses, the 250 micron check fails (median ~0.23 dex): less
#     dust absorbs less starlight, so the bright far-infrared end falls short.
#     The tolerance is left as it is until the far-infrared is resolved.
# Outputs go to tests/test_output/mentari_sed and are deleted at the end
# (KEEP_OUTPUT=1 keeps them).
#
# Usage: tests/test_mentari_sed.sh   (needs ./sage built, the mini-Millennium
#        trees, and python3 with numpy, h5py and scipy)

set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK="tests/test_output/mentari_sed"
rm -rf "$WORK"
mkdir -p "$WORK/run"

# The Python the post-processing itself would use.
PY=""
for py in $(which -a python3 python 2>/dev/null); do
    if "$py" -c "import numpy, h5py, scipy" >/dev/null 2>&1; then PY="$py"; break; fi
done
[ -n "$PY" ] || { echo "FAIL: no python3 with numpy, h5py and scipy on the PATH"; exit 1; }

# $1 = par name, $2 = MentariBands ("" for the default set)
make_par() {
    sed -e "s|^OutputDir .*|OutputDir          $WORK/run/|" \
        -e "s|^NumOutputs .*|NumOutputs 8|" \
        -e "s|^SaveFullSFH .*|SaveFullSFH 0|" \
        -e "s|^SaveFullMH .*|SaveFullMH 0|" \
        -e "s|^SaveFullICS .*|SaveFullICS 0|" \
        -e "s|^DarkSAGEMode .*|DarkSAGEMode 0|" \
        -e "s|^DustySAGEMode .*|DustySAGEMode 1|" \
        -e "s|^MentariSEDOn .*|MentariSEDOn 1|" \
        -e "s|^MentariOutput .*|MentariOutput 1|" \
        -e "s|^MentariBands .*||" \
        -e "s|^CompressOutputOn .*|CompressOutputOn 0|" \
        input/millennium.par > "$WORK/$1.par"
    [ -z "$2" ] || printf '\nMentariBands %s\n' "$2" >> "$WORK/$1.par"   # the .par may not end in a newline
    grep -q "^MentariSEDOn 1\$" "$WORK/$1.par" || { echo "FAIL: could not set MentariSEDOn in $WORK/$1.par"; exit 1; }
}

fail=0

# 1. An unknown band is refused at start-up, before any output is written.
make_par badband "Sdss_r,NoSuchBand"
if ./sage "$WORK/badband.par" > "$WORK/badband.log" 2>&1; then
    echo "FAIL: an unknown band in MentariBands was accepted"; fail=1
elif ls "$WORK"/run/model*.hdf5 >/dev/null 2>&1; then
    echo "FAIL: the run wrote output before refusing the unknown band"; fail=1
else
    echo "PASS: unknown band refused at start-up"
fi

# 2. The run, with the SED post-processing.
make_par on ""
start=$(date +%s)
./sage "$WORK/on.par" > "$WORK/on.log" 2>&1 || { echo "FAIL: MentariSEDOn = 1 run failed (see $WORK/on.log)"; exit 1; }
echo "      run + SED post-processing: $(( $(date +%s) - start )) s"
grep -q "writing the SFH and metal-history bins" "$WORK/on.log" \
    || { echo "FAIL: MentariSEDOn did not switch the history bins on"; fail=1; }
[ -f "$WORK/run/model_sed_0.hdf5" ] || { echo "FAIL: no model_sed_0.hdf5"; exit 1; }

# 3. The file's datasets, values and rows (plotting/validate_seds.py).
if "$PY" plotting/validate_seds.py "$WORK/run" --no-plots > "$WORK/validate.log" 2>&1; then
    echo "PASS: validate_seds.py"
else
    echo "FAIL: validate_seds.py (see $WORK/validate.log)"; fail=1
fi

# 4. z = 0: the stars against GAMA, the dust only dims, 250 micron against HerMES.
"$PY" - "$WORK/run" <<'EOF' || fail=1
import sys
import h5py, numpy as np

run = sys.argv[1]
MIN_GALAXIES = 20                  # model galaxies a bin needs to count
STARS_TOL = (0.15, 0.35)           # dex, median and max: MagNoDust against GAMA
FIR_TOL = (0.20, 0.35)             # dex: 250 micron against Vaccari et al. (2010)
DIMS_TOL = 1e-3                    # mag: float32 rounding
PC_CM, C_MICRON, L_SUN = 3.0856e18, 2.99792458e14, 3.828e33


def report(label, dlog, tol):
    med, worst = np.median(np.abs(dlog)), np.max(np.abs(dlog))
    ok = med < tol[0] and worst < tol[1]
    print(f"{'PASS' if ok else 'FAIL'}: {label} over {len(dlog)} bins: median |dlog phi| {med:.2f} dex "
          f"(< {tol[0]}), max {worst:.2f} (< {tol[1]})")
    return ok


with h5py.File(f"{run}/model_0.hdf5", "r") as m, h5py.File(f"{run}/model_sed_0.hdf5", "r") as s:
    sim = m["Header/Simulation"].attrs
    h, volume = float(sim["hubble_h"]), (float(sim["box_size"]) / float(sim["hubble_h"])) ** 3
    g = s["Snap_63"]
    bad = False
    for band, obs in (("Sdss_r", "lfr"), ("TwoMass_Ks", "lfk")):
        mag = g[f"MagNoDust_{band}"][:].astype(float)
        mag = mag[np.isfinite(mag)] - 5 * np.log10(h)
        d = np.loadtxt(f"data/lf2/{obs}_z0_driver12.data")
        d = d[d[:, 1] > 0]
        phi_obs = d[:, 1] * h**3 * 2                # per Mpc^3 per mag (data: (Mpc/h)^-3 per 0.5 mag)
        edges = np.r_[d[:, 0] - 0.25, d[-1, 0] + 0.25]
        n, _ = np.histogram(mag, edges)
        use = n >= MIN_GALAXIES
        dlog = np.log10(n[use] / volume / 0.5) - np.log10(phi_obs[use])
        bad |= not report(f"{band} LF of the stars (MagNoDust) vs GAMA", dlog, STARS_TOL)

    worst = min(np.nanmin(g[f"Mag_{b}"][:] - g[f"MagNoDust_{b}"][:])
                for b in ("GALEX_FUV", "GALEX_NUV", "Sdss_u", "Sdss_g", "Sdss_r"))
    ok = worst > -DIMS_TOL
    bad |= not ok
    print(f"{'PASS' if ok else 'FAIL'}: dust only dims FUV to r (min Mag - MagNoDust {worst:+.1e} mag)")

    mag = g["Mag_SPIRE_250um"][:].astype(float)
    mag = mag[np.isfinite(mag)]
    nu_l = 4 * np.pi * (10 * PC_CM) ** 2 * 10 ** (-0.4 * (mag + 48.6)) * C_MICRON / 250.0 / L_SUN
    o = np.loadtxt("data/lf2/lfs_SPIRE_z0_vaccari10.data")
    o = o[o[:, 1] != 0]                     # log L, log phi per Mpc^3 per dex
    n, _ = np.histogram(np.log10(nu_l[nu_l > 0]), np.r_[o[:, 0] - 0.25, o[-1, 0] + 0.25])
    use = n >= MIN_GALAXIES
    bad |= not report("250 micron LF vs HerMES", np.log10(n[use] / volume / 0.5) - o[use, 1], FIR_TOL)
sys.exit(1 if bad else 0)
EOF

if [ "${KEEP_OUTPUT:-0}" = "1" ]; then
    echo "      outputs kept in $WORK"
else
    rm -rf "$WORK"
fi
if [ "$fail" = "0" ]; then echo "test_mentari_sed: PASS"; else echo "test_mentari_sed: FAIL"; exit 1; fi
