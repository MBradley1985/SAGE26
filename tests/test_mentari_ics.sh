#!/usr/bin/env bash
# MentariICSOn and the history toggles: runs mini-Millennium (two snapshots)
# with MentariSEDOn 1, MentariICSOn 1 and Dusty-SAGE dust, once with every
# SaveFull* toggle off ("lean") and once with all on ("full"), and checks that
#   - lean: the model files hold no history bins (SFHMass*, MHMetals*) and no
#     ICS_disrupt/ICS_accrete/ICS_sum_mt, and no side file is left behind,
#   - full: the model files hold them all,
#   - both: the SED files hold MagICS_<band> and MagAppICS_<band>, and are the
#     same, value for value,
#   - the ICS magnitudes are the dust-free light of the ICS history bins
#     (sed/mentari_sed.py light() on SFHMassICSDisrupt + SFHMassICSAccrete),
#     and galaxies without ICS have NaN,
#   - MentariICSOn without MentariSEDOn, and SaveFullMH or SaveFullICS without
#     SaveFullSFH (with Mentari on too), stop the run.
# Outputs go to tests/test_output/mentari_ics and are deleted at the end.
#
# Usage: tests/test_mentari_ics.sh   (needs ./sage built and python3 with h5py, scipy)

set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK="tests/test_output/mentari_ics"
rm -rf "$WORK"
mkdir -p "$WORK"

# $1 = run name, $2 = SaveFullSFH, $3 = SaveFullMH, $4 = SaveFullICS, $5 = MentariSEDOn, $6 = MentariICSOn
make_par() {
    mkdir -p "$WORK/$1"
    sed -e "s|^OutputDir .*|OutputDir          $WORK/$1/|" \
        -e "s|^NumOutputs .*|NumOutputs 2|" \
        -e "s|^-> .*|-> 63 32|" \
        -e "s|^SaveFullSFH .*|SaveFullSFH $2|" \
        -e "s|^SaveFullMH .*|SaveFullMH $3|" \
        -e "s|^SaveFullICS .*|SaveFullICS $4|" \
        -e "s|^DustySAGEMode .*|DustySAGEMode 1|" \
        -e "s|^DarkSAGEMode .*|DarkSAGEMode 0|" \
        -e "s|^MentariSEDOn .*|MentariSEDOn $5|" \
        -e "s|^MentariOutput .*|MentariOutput 1|" \
        -e "s|^CompressOutputOn .*|CompressOutputOn 0|" \
        -e "/^MentariICSOn/d" -e "/^OutputFields/d" \
        input/millennium.par > "$WORK/$1.par"
    printf "\nMentariICSOn %s\n" "$6" >> "$WORK/$1.par"
}

fail=0

make_par lean 0 0 0 1 1
make_par full 1 1 1 1 1
./sage "$WORK/lean.par" > "$WORK/lean.log" 2>&1 || { echo "FAIL: lean run failed (see $WORK/lean.log)"; exit 1; }
./sage "$WORK/full.par" > "$WORK/full.log" 2>&1 || { echo "FAIL: full run failed (see $WORK/full.log)"; exit 1; }

python3 - "$WORK" <<'EOF' || fail=1
import sys, glob, os
import h5py, numpy as np
sys.path.insert(0, "sed")
import mentari_sed as m

work = sys.argv[1]
bad = []
HIST = ("SFHMassDisk", "SFHMassBulge", "MHMetalsDisk", "MHMetalsBulge",
        "SFHMassICSDisrupt", "SFHMassICSAccrete", "MHMetalsICSDisrupt", "MHMetalsICSAccrete",
        "ICS_disrupt", "ICS_accrete", "ICS_sum_mt")

if glob.glob(f"{work}/lean/*histories*") or glob.glob(f"{work}/full/*histories*"):
    bad.append("a histories side file was left behind")
with h5py.File(f"{work}/lean/model_0.hdf5") as f:
    for s in ("Snap_63", "Snap_32"):
        extra = [k for k in HIST if k in f[s]]
        if extra:
            bad.append(f"lean model file {s} holds {extra}")
with h5py.File(f"{work}/full/model_0.hdf5") as f:
    for s in ("Snap_63", "Snap_32"):
        missing = [k for k in HIST if k not in f[s]]
        if missing:
            bad.append(f"full model file {s} lacks {missing}")

with h5py.File(f"{work}/lean/model_sed_0.hdf5") as a, h5py.File(f"{work}/full/model_sed_0.hdf5") as b, \
     h5py.File(f"{work}/full/model_0.hdf5") as mf:
    h = float(mf["Header/Simulation"].attrs["hubble_h"]); om = float(mf["Header/Simulation"].attrs["omega_matter"])
    ol = float(mf["Header/Simulation"].attrs["omega_lambda"]); R = float(mf["Header/Runtime"].attrs["RecycleFraction"])
    alist = m._snap_list(f"{work}/full/model_0.hdf5", None)
    for s in ("Snap_63", "Snap_32"):
        if sorted(a[s]) != sorted(b[s]):
            bad.append(f"{s}: lean and full SED files hold different datasets")
        for k in a[s]:
            if k in b[s] and not np.array_equal(a[s][k][:], b[s][k][:], equal_nan=True):
                bad.append(f"{s}/{k}: lean and full SED files differ")
        ics = [k for k in a[s] if k.startswith("MagICS_")]
        if not ics or not [k for k in a[s] if k.startswith("MagAppICS_")]:
            bad.append(f"{s}: no MagICS_/MagAppICS_ columns")
            continue
        g = mf[s]
        mass = g["ICS_disrupt"][:] + g["ICS_accrete"][:]
        rows = np.flatnonzero(mass > 0)[:40]
        none = np.flatnonzero(mass == 0)
        if len(rows) == 0:
            bad.append(f"{s}: no galaxies with ICS to check")
            continue
        sfh = (g["SFHMassICSDisrupt"][:][rows].astype(float) + g["SFHMassICSAccrete"][:][rows]) * 1e10 / h / (1 - R)
        mh = (g["MHMetalsICSDisrupt"][:][rows].astype(float) + g["MHMetalsICSAccrete"][:][rows]) * 1e10 / h / (1 - R)
        z = float(g.attrs["redshift"])
        out = m.light(sfh, mh, alist, int(s[5:]), h, om, ol, dust=None, z=z, level=1)
        for k in ics:
            band = k[len("MagICS_"):]
            if not np.allclose(a[s][k][:][rows], out[f"Mag_{band}"].astype(np.float32), equal_nan=True, atol=1e-5):
                bad.append(f"{s}/{k}: not the dust-free light of the ICS bins")
            if len(none) and not np.all(np.isnan(a[s][k][:][none])):
                bad.append(f"{s}/{k}: galaxies without ICS are not NaN")
        print(f"  {s}: {len(ics)} ICS bands, {np.sum(mass > 0)} galaxies with ICS, {len(rows)} checked")
for b in bad:
    print("FAIL:", b)
if not bad:
    print("PASS: histories only in the model files when asked for; ICS light as its history bins give")
sys.exit(1 if bad else 0)
EOF

# Runs that must stop: $1 = name, $2-$6 as make_par, $7 = text the error must hold
must_fail() {
    make_par "$1" "$2" "$3" "$4" "$5" "$6"
    if ./sage "$WORK/$1.par" > "$WORK/$1.log" 2>&1; then
        echo "FAIL: $1 ran but should have stopped"; fail=1
    elif ! grep -q "$7" "$WORK/$1.log"; then
        echo "FAIL: $1 stopped without naming '$7' (see $WORK/$1.log)"; fail=1
    else
        echo "PASS: $1 stops ($7)"
    fi
}
must_fail ics_no_sed 0 0 0 0 1 "MentariICSOn"
must_fail mh_no_sfh 0 1 0 1 0 "SaveFullMH"
must_fail ics_no_sfh 0 0 1 1 0 "SaveFullICS"

if [ "$fail" -eq 0 ]; then
    rm -rf "$WORK"
    echo "MentariICSOn test passed."
else
    echo "MentariICSOn test FAILED (outputs kept in $WORK)."
fi
exit "$fail"
