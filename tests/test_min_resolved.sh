#!/usr/bin/env bash
# MinResolvedParticles test: runs mini-Millennium (two snapshots) with
# MinResolvedParticles 0 (every galaxy) and 100, and checks that
#   - the cut run writes a subset of the full run's galaxies (by GalaxyIndex),
#     with the same values in every field: the cut changes the output only,
#     not the model,
#   - every galaxy whose halo has 100 particles or more now is kept, and every
#     galaxy left out has fewer than 100 now (its halo never reached 100),
#   - some kept galaxies have fewer than 100 particles now: satellites whose
#     halo reached 100 earlier and was stripped, which a cut on the current
#     Len would lose,
#   - mergeIntoID still names the same galaxy as in the full run, or -1 when
#     that galaxy is left out, and TreeInfo counts the rows written,
#   - a negative MinResolvedParticles stops the run.
# Outputs go to tests/test_output/min_resolved and are deleted at the end.
#
# Usage: tests/test_min_resolved.sh   (needs ./sage built and python3 with h5py)

set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK="tests/test_output/min_resolved"
rm -rf "$WORK"
mkdir -p "$WORK"

# $1 = run name, $2 = MinResolvedParticles
make_par() {
    mkdir -p "$WORK/$1"
    sed -e "s|^OutputDir .*|OutputDir          $WORK/$1/|" \
        -e "s|^NumOutputs .*|NumOutputs 2|" \
        -e "s|^-> .*|-> 63 32|" \
        -e "s|^MentariSEDOn .*|MentariSEDOn 0|" \
        -e "s|^MentariICSOn .*|MentariICSOn 0|" \
        -e "/^MinResolvedParticles/d" \
        input/millennium.par > "$WORK/$1.par"
    printf "\nMinResolvedParticles %s\n" "$2" >> "$WORK/$1.par"
}

fail=0
make_par all 0
make_par cut 100
./sage "$WORK/all.par" > "$WORK/all.log" 2>&1 || { echo "FAIL: MinResolvedParticles 0 run failed (see $WORK/all.log)"; exit 1; }
./sage "$WORK/cut.par" > "$WORK/cut.log" 2>&1 || { echo "FAIL: MinResolvedParticles 100 run failed (see $WORK/cut.log)"; exit 1; }

python3 - "$WORK" 100 <<'EOF' || fail=1
import sys, glob, os
import h5py, numpy as np

work, nmin = sys.argv[1], int(sys.argv[2])
bad = []
stripped = 0
for path in sorted(glob.glob(f"{work}/all/model_[0-9]*.hdf5")):
    name = os.path.basename(path)
    with h5py.File(path) as a, h5py.File(f"{work}/cut/{name}") as b:
        for snap in ("Snap_63", "Snap_32"):
            ga, gb = a[snap]["GalaxyIndex"][:], b[snap]["GalaxyIndex"][:]
            keep = np.isin(ga, gb)
            if keep.sum() != len(gb):
                bad.append(f"{name}:{snap}: cut run has galaxies the full run lacks")
                continue
            la = a[snap]["Len"][:]
            if np.any(~keep & (la >= nmin)):
                bad.append(f"{name}:{snap}: {np.sum(~keep & (la >= nmin))} galaxies with Len >= {nmin} left out")
            stripped += int(np.sum(keep & (la < nmin)))
            for k in a[snap]:
                if k == "mergeIntoID":
                    continue
                if not np.array_equal(a[snap][k][:][keep], b[snap][k][:]):
                    bad.append(f"{name}:{snap}/{k}: values differ from the full run")
            # mergeIntoID: a row index in the same snapshot group; compare the galaxies it names
            ma, mb = a[snap]["mergeIntoID"][:][keep], b[snap]["mergeIntoID"][:]
            want = np.where(ma >= 0, ga[np.clip(ma, 0, None)], -1)
            want = np.where(np.isin(want, gb), want, -1)
            got = np.where(mb >= 0, gb[np.clip(mb, 0, None)], -1)
            if not np.array_equal(want, got):
                bad.append(f"{name}:{snap}: mergeIntoID names other galaxies than the full run")
            if b[f"TreeInfo/{snap}/NumGalsPerTreePerSnap"][:].sum() != len(gb):
                bad.append(f"{name}:{snap}: TreeInfo does not count the rows written")
if stripped == 0:
    bad.append(f"no kept galaxy has Len < {nmin}: the cut is not on the halo's history")
for b in bad:
    print("FAIL:", b)
if not bad:
    print(f"PASS: MinResolvedParticles {nmin} keeps the galaxies whose halo reached {nmin} particles "
          f"({stripped} of them below it now), same values, mergeIntoID and TreeInfo consistent")
sys.exit(1 if bad else 0)
EOF

make_par negative -5
if ./sage "$WORK/negative.par" > "$WORK/negative.log" 2>&1; then
    echo "FAIL: MinResolvedParticles -5 ran but should have stopped"; fail=1
elif ! grep -q "MinResolvedParticles" "$WORK/negative.log"; then
    echo "FAIL: MinResolvedParticles -5 stopped without naming the parameter (see $WORK/negative.log)"; fail=1
else
    echo "PASS: MinResolvedParticles -5 stops"
fi

if [ "$fail" -eq 0 ]; then
    rm -rf "$WORK"
    echo "MinResolvedParticles test passed."
else
    echo "MinResolvedParticles test FAILED (outputs kept in $WORK)."
fi
exit "$fail"
