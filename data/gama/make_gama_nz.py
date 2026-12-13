"""The GAMA III main-survey redshift distribution, from the DR4 catalogue.

Reads gkvScienceCatv02.fits (GAMA DR4, Driver et al. 2022, MNRAS 513, 439)
and writes gama_dr4_nz_r1965.ecsv: galaxies per deg^2 per unit redshift in
the equatorial fields G09, G12 and G15.

The catalogue (581 MB) is too big for git and is not committed: it is
downloaded from GAMA's DR4 site (URL below) when it is not here, and its
size and SHA-256 are written into the table, so a rebuilt table can be
checked against the one in git.

Selection, as the catalogue's notes define the GAMA III Main Survey:
SC >= 7, i.e. r < 19.65 with r = 8.9 - 2.5 log10(flux_rt) (AB, corrected
for Galactic extinction; Driver et al. 2022 sec. 1), unique galaxies in
good regions; redshifts with NQ > 2.

Area: each field's rectangle (G09 RA 129-141, Dec -2..3; G12 RA 174-186,
Dec -3..2; G15 RA 211.5-223.5, Dec -2..3; 59.98 deg^2 each) less its
star-masked share, measured as the fraction of r < 19.65 galaxies flagged
by `starmask` (the same within 0.003 for r < 18).

Columns: n_z counts the NQ > 2 redshifts; n_z_complete scales each field by
its main-survey galaxies over those with NQ > 2 (all of them assumed to
follow the same n(z)), with its Poisson error.

    python make_gama_nz.py
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).parent
CATALOGUE = HERE / "gkvScienceCatv02.fits"
URL = (
    "https://gama-survey.org/dr4/data/cat/gkvInputCat/v02/"
    "gkvScienceCatv02.fits"
)
FIELDS = {
    "G09": (129.0, 141.0, -2.0, 3.0),
    "G12": (174.0, 186.0, -3.0, 2.0),
    "G15": (211.5, 223.5, -2.0, 3.0),
}
EDGES = np.round(np.arange(0.0, 0.62, 0.02), 2)


def fetch() -> Path:
    """The catalogue: downloaded once if it is not here."""
    if CATALOGUE.exists():
        return CATALOGUE
    import urllib.request

    part = CATALOGUE.with_suffix(".part")
    print(f"Downloading {URL} (581 MB) ...")
    urllib.request.urlretrieve(URL, part)
    part.replace(CATALOGUE)
    return CATALOGUE


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    cat = fetch()
    d = fits.open(cat, memmap=True)[1].data
    ra, dec = d["RAcen"], d["Deccen"]
    sc, uc, nq, z = d["SC"], d["uberclass"], d["NQ"], d["Z"]
    r = 8.9 - 2.5 * np.log10(np.clip(d["flux_rt"], 1e-30, None))
    star = d["starmask"] > 0

    n = np.zeros(len(EDGES) - 1)
    n_complete = np.zeros(len(EDGES) - 1)
    var_complete = np.zeros(len(EDGES) - 1)
    area_total, lines = 0.0, []
    for name, (r0, r1, d0, d1) in FIELDS.items():
        box = (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
        nominal = (
            np.radians(r1 - r0)
            * (np.sin(np.radians(d1)) - np.sin(np.radians(d0)))
            * (180.0 / np.pi) ** 2
        )
        bright = box & (sc >= 1) & (uc == 1) & (r < 19.65)
        masked = float(np.mean(star[bright]))
        area = nominal * (1.0 - masked)
        main_survey = box & (sc >= 7)
        good = main_survey & (nq > 2)
        scale = main_survey.sum() / good.sum()
        counts = np.histogram(z[good], EDGES)[0]
        n += counts
        n_complete += counts * scale
        var_complete += counts * scale**2
        area_total += area
        lines.append(
            f"# {name}: {nominal:.2f} deg2 nominal, star-masked share "
            f"{masked:.4f}, effective {area:.2f} deg2; main survey "
            f"{main_survey.sum()} galaxies, {good.sum()} with NQ > 2 "
            f"({good.sum() / main_survey.sum():.4f})"
        )
    dz = np.diff(EDGES)
    per = area_total * dz
    out = HERE / "gama_dr4_nz_r1965.ecsv"
    with open(out, "w") as fh:
        fh.write(
            "# %ECSV 1.0\n# ---\n# datatype:\n"
            "# - {name: z_lo, datatype: float64}\n"
            "# - {name: z_hi, datatype: float64}\n"
            "# - {name: n_z, unit: deg-2, datatype: float64}\n"
            "# - {name: n_z_complete, unit: deg-2, datatype: float64}\n"
            "# - {name: n_z_complete_err, unit: deg-2, datatype: float64}\n"
            "# meta:\n"
            "#   source: GAMA DR4 gkvScienceCatv02 (Driver et al. 2022, "
            "MNRAS 513, 439)\n"
            "#   selection: SC >= 7 (r < 19.65, GAMA III Main Survey), "
            "NQ > 2, fields G09 G12 G15\n"
            f"#   area_deg2: {area_total:.2f}\n"
            "#   units: galaxies per deg^2 per unit redshift\n"
            "#   made_by: make_gama_nz.py\n"
            f"#   catalogue_url: {URL}\n"
            f"#   catalogue_bytes: {cat.stat().st_size}\n"
            f"#   catalogue_sha256: {sha256(cat)}\n"
        )
        for line in lines:
            fh.write(line + "\n")
        fh.write("z_lo z_hi n_z n_z_complete n_z_complete_err\n")
        for i in range(len(dz)):
            fh.write(
                f"{EDGES[i]:.2f} {EDGES[i + 1]:.2f} {n[i] / per[i]:.4f} "
                f"{n_complete[i] / per[i]:.4f} "
                f"{np.sqrt(var_complete[i]) / per[i]:.4f}\n"
            )
    print(f"{out}: {n.sum():.0f} redshifts over {area_total:.2f} deg2")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
