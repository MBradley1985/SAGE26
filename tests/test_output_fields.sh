#!/usr/bin/env bash
# OutputFields test: runs mini-Millennium (two snapshots) with every galaxy
# field (OutputFields empty) and with a short list, and checks that
#   - the list writes only the listed galaxy fields plus GalaxyIndex, with the
#     same values and rows as the full run, and leaves the other outputs (SFH
#     bins, dust) as they were,
#   - with MentariSEDOn on, ColdGas and DiskRadius are kept for Mentari and the
#     SED file is written,
#   - an unknown field, spaces in the list, and OutputFields with binary output
#     stop the run.
# Outputs go to tests/test_output/output_fields and are deleted at the end.
#
# Usage: tests/test_output_fields.sh   (needs ./sage built and python3 with h5py)

set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK="tests/test_output/output_fields"
rm -rf "$WORK"
mkdir -p "$WORK"

# $1 = run name, $2 = OutputFields ("" for none), $3 = MentariSEDOn, $4 = OutputFormat
make_par() {
    mkdir -p "$WORK/$1"
    sed -e "s|^OutputDir .*|OutputDir          $WORK/$1/|" \
        -e "s|^NumOutputs .*|NumOutputs 2|" \
        -e "s|^-> .*|-> 63 32|" \
        -e "s|^SaveFullSFH .*|SaveFullSFH 1|" \
        -e "s|^DustySAGEMode .*|DustySAGEMode 1|" \
        -e "s|^DarkSAGEMode .*|DarkSAGEMode 0|" \
        -e "s|^MentariSEDOn .*|MentariSEDOn $3|" \
        -e "s|^MentariOutput .*|MentariOutput 0|" \
        -e "s|^OutputFormat .*|OutputFormat $4|" \
        -e "s|^CompressOutputOn .*|CompressOutputOn 0|" \
        -e "/^OutputFields/d" \
        input/millennium.par > "$WORK/$1.par"
    if [ -n "$2" ]; then printf "\nOutputFields %s\n" "$2" >> "$WORK/$1.par"; fi
}

fail=0

make_par all "" 0 sage_hdf5
make_par some "StellarMass,Mvir,Type" 0 sage_hdf5
make_par sed "StellarMass" 1 sage_hdf5
./sage "$WORK/all.par"  > "$WORK/all.log" 2>&1  || { echo "FAIL: full run failed (see $WORK/all.log)"; exit 1; }
./sage "$WORK/some.par" > "$WORK/some.log" 2>&1 || { echo "FAIL: OutputFields run failed (see $WORK/some.log)"; exit 1; }
./sage "$WORK/sed.par"  > "$WORK/sed.log" 2>&1  || { echo "FAIL: OutputFields + MentariSEDOn run failed (see $WORK/sed.log)"; exit 1; }

python3 - "$WORK" <<'EOF' || fail=1
import sys, glob, os
import h5py, numpy as np

work = sys.argv[1]
bad = []
names = sorted(os.path.basename(p) for p in glob.glob(f"{work}/all/model_*.hdf5"))
assert names, "no output files"
with h5py.File(f"{work}/all/{names[0]}") as f:
    base = set(f["Snap_63"].keys())
for name in names:
    with h5py.File(f"{work}/all/{name}") as a, h5py.File(f"{work}/some/{name}") as b:
        for snap in ("Snap_63", "Snap_32"):
            kept = set(b[snap].keys())
            extra = {k for k in base if a[snap][k].ndim == 2 or k.startswith(("SFH", "MH"))} | \
                    {k for k in base if "Dust" in k}
            want = {"StellarMass", "Mvir", "Type", "GalaxyIndex"} | extra
            if kept != want:
                bad.append(f"{name}:{snap}: has {sorted(kept ^ want)} wrong (extra or missing)")
            for k in kept:
                if not np.array_equal(a[snap][k][:], b[snap][k][:]):
                    bad.append(f"{name}:{snap}/{k}: values differ from the full run")
with h5py.File(f"{work}/sed/model_0.hdf5") as m:
    for k in ("StellarMass", "GalaxyIndex", "ColdGas", "DiskRadius", "SFHMassDisk", "ColdDust"):
        if k not in m["Snap_63"]:
            bad.append(f"sed run: {k} missing")
    if "Mvir" in m["Snap_63"]:
        bad.append("sed run: Mvir written but not listed")
if not os.path.exists(f"{work}/sed/model_sed_0.hdf5"):
    bad.append("sed run: no SED file")
for b in bad:
    print("FAIL:", b)
print("PASS: OutputFields writes the listed fields (+ GalaxyIndex), same values" if not bad else "")
sys.exit(1 if bad else 0)
EOF

# Runs that must stop: $1 = name, $2 = OutputFields, $3 = OutputFormat, $4 = text the error must hold
must_fail() {
    make_par "$1" "$2" 0 "$3"
    if ./sage "$WORK/$1.par" > "$WORK/$1.log" 2>&1; then
        echo "FAIL: $1 ran but should have stopped"; fail=1
    elif ! grep -q "$4" "$WORK/$1.log"; then
        echo "FAIL: $1 stopped without naming '$4' (see $WORK/$1.log)"; fail=1
    else
        echo "PASS: $1 stops ($4)"
    fi
}
must_fail unknown "StellarMass,NoSuchField" sage_hdf5 "NoSuchField"
must_fail spaces "StellarMass, Mvir" sage_hdf5 "OutputFields"
must_fail binary "StellarMass" sage_binary "OutputFields"

if [ "$fail" -eq 0 ]; then
    rm -rf "$WORK"
    echo "OutputFields test passed."
else
    echo "OutputFields test FAILED (outputs kept in $WORK)."
fi
exit "$fail"
