#!/usr/bin/env bash
# CompressOutputOn test: runs mini-Millennium with every history and the
# DarkSAGE and Dusty-SAGE outputs on, once with CompressOutputOn = 0 and once
# with 1, and checks that
#   - the two runs hold the same groups, datasets, shapes, dtypes, values and
#     attributes,
#   - every dataset is gzip + shuffle compressed with 1 and uncompressed with 0,
#   - the compressed file is smaller,
#   - CompressOutputOn = 2 and CompressOutputOn = 1 with binary output are rejected.
# Outputs go to tests/test_output/compression and are deleted at the end.
#
# Usage: tests/test_compression.sh   (needs ./sage built and python3 with h5py)

set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WORK="tests/test_output/compression"
rm -rf "$WORK"
mkdir -p "$WORK"

# $1 = run name, $2 = CompressOutputOn, $3 = OutputFormat
make_par() {
    mkdir -p "$WORK/$1"
    sed -e "s|^OutputDir .*|OutputDir          $WORK/$1/|" \
        -e "s|^SaveFullSFH .*|SaveFullSFH 1|" \
        -e "s|^SaveFullMH .*|SaveFullMH 1|" \
        -e "s|^SaveFullICS .*|SaveFullICS 1|" \
        -e "s|^DarkSAGEMode .*|DarkSAGEMode 1|" \
        -e "s|^DustySAGEMode .*|DustySAGEMode 1|" \
        -e "s|^OutputFormat .*|OutputFormat $3|" \
        -e "s|^CompressOutputOn .*|CompressOutputOn $2|" \
        input/millennium.par > "$WORK/$1.par"
    grep -q "^CompressOutputOn $2\$" "$WORK/$1.par" || { echo "FAIL: could not set CompressOutputOn in $WORK/$1.par"; exit 1; }
}

fail=0

make_par off 0 sage_hdf5
make_par on 1 sage_hdf5
./sage "$WORK/off.par" > "$WORK/off.log" 2>&1 || { echo "FAIL: CompressOutputOn = 0 run failed (see $WORK/off.log)"; exit 1; }
./sage "$WORK/on.par"  > "$WORK/on.log"  2>&1 || { echo "FAIL: CompressOutputOn = 1 run failed (see $WORK/on.log)"; exit 1; }

python3 - "$WORK/off" "$WORK/on" <<'EOF' || fail=1
import sys, glob, os
import h5py, numpy as np

off_dir, on_dir = sys.argv[1], sys.argv[2]
names = sorted(os.path.basename(p) for p in glob.glob(off_dir + "/model*.hdf5"))
assert names, "no output files"
assert names == sorted(os.path.basename(p) for p in glob.glob(on_dir + "/model*.hdf5")), "different file sets"
bad = []

def attrs_equal(a, b):
    if sorted(a.keys()) != sorted(b.keys()):
        return False
    # Header/Runtime/OutputDir names each run's own folder, and the SED file's Header/Compressed
    # records the setting under test (0 or 1)
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a.keys() if k not in ("OutputDir", "Compressed"))

size_off = size_on = 0
n_checked = 0
for name in names:
    fo, fn = h5py.File(f"{off_dir}/{name}"), h5py.File(f"{on_dir}/{name}")
    po, pn = [], []
    fo.visit(po.append)
    fn.visit(pn.append)
    if sorted(po) != sorted(pn):
        bad.append(f"{name}: object lists differ")
        continue
    if not attrs_equal(fo.attrs, fn.attrs):
        bad.append(f"{name}: root attributes differ")
    for p in po:
        o, n = fo[p], fn[p]
        if not attrs_equal(o.attrs, n.attrs):
            bad.append(f"{name}:{p}: attributes differ")
        if not isinstance(o, h5py.Dataset):
            continue
        if o.shape != n.shape or o.dtype != n.dtype:
            bad.append(f"{name}:{p}: shape/dtype differ")
            continue
        if not np.array_equal(o[()], n[()], equal_nan=o.dtype.kind == "f"):
            bad.append(f"{name}:{p}: values differ")
        if o.compression is not None:
            bad.append(f"{name}:{p}: compressed with CompressOutputOn = 0")
        # Galaxy datasets live in the Snap_N groups and are chunked; the
        # small fixed-size Header/TreeInfo datasets are contiguous and stay so.
        if p.startswith("Snap_"):
            if n.compression != "gzip" or n.compression_opts != 4 or not n.shuffle:
                bad.append(f"{name}:{p}: not gzip-4 + shuffle with CompressOutputOn = 1")
            n_checked += 1
            size_off += o.id.get_storage_size()
            size_on += n.id.get_storage_size()
    fo.close(); fn.close()

print(f"checked {n_checked} galaxy datasets in {len(names)} files; "
      f"galaxy data {size_off/1e6:.1f} MB -> {size_on/1e6:.1f} MB")
for f in names:
    print(f"  {f}: {os.path.getsize(f'{off_dir}/{f}')/1e6:.1f} MB -> {os.path.getsize(f'{on_dir}/{f}')/1e6:.1f} MB")
if n_checked == 0:
    bad.append("no galaxy datasets checked")
if not size_on < size_off:
    bad.append("compressed galaxy data is not smaller")
for b in bad[:20]:
    print("FAIL:", b)
sys.exit(1 if bad else 0)
EOF

# Invalid settings must stop the run before any galaxy is built.
make_par badvalue 2 sage_hdf5
if ./sage "$WORK/badvalue.par" > "$WORK/badvalue.log" 2>&1; then
    echo "FAIL: CompressOutputOn = 2 was accepted"; fail=1
elif ! grep -q "CompressOutputOn" "$WORK/badvalue.log"; then
    echo "FAIL: CompressOutputOn = 2 failed without naming CompressOutputOn"; fail=1
fi
make_par binary 1 sage_binary
if ./sage "$WORK/binary.par" > "$WORK/binary.log" 2>&1; then
    echo "FAIL: CompressOutputOn = 1 with sage_binary output was accepted"; fail=1
elif ! grep -q "CompressOutputOn" "$WORK/binary.log"; then
    echo "FAIL: CompressOutputOn = 1 with sage_binary failed without naming CompressOutputOn"; fail=1
fi

if [ "$fail" -eq 0 ]; then
    rm -rf "$WORK"
    echo "PASS: CompressOutputOn"
else
    echo "Outputs kept in $WORK"
fi
exit "$fail"
