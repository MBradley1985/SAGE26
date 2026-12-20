#!/usr/bin/env python3
"""Check SED files (MentariSEDOn): datasets, values, and rows against the model files.

Usage: python tests/check_sed_files.py <OutputDir or SED files>   (used by test_mentari_sed.sh)
"""

import glob
import re
import sys
from pathlib import Path

import h5py
import numpy as np

DEFAULT_INPUT = "./output/millennium/model_sed_*.hdf5"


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


def _expected_datasets(level, bands, ics=False):
    expected = {"GalaxyIndex", "LIR", "TauV_ISM", "TauV_BC", "EtaISM"}
    for band in bands:
        expected.update((f"Mag_{band}", f"MagNoDust_{band}"))
        if level >= 1:
            expected.update((f"MagApp_{band}", f"MagAppNoDust_{band}"))
        if ics:
            expected.add(f"MagICS_{band}")
            if level >= 1:
                expected.add(f"MagAppICS_{band}")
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

            required = _expected_datasets(level, bands, bool(int(header.get("MentariICSOn", 0))))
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
                        for prefix in ("MagApp_", "MagAppNoDust_", "MagAppICS_"):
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


def main():
    paths = resolve_inputs(sys.argv[1:])
    if not paths:
        print("FAIL: no SED files found")
        return 1
    errors, bands = 0, None
    for path in paths:
        found, _, _, file_bands = validate_file(path)
        if bands is not None and file_bands != bands:
            found.append("Bands differ from the first SED file")
        bands = file_bands if bands is None else bands
        print(f"{'FAIL' if found else 'PASS'} {path}")
        for message in found:
            print(f"  ERROR: {message}")
        errors += len(found)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
