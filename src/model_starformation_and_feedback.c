/*
 * model_starformation_and_feedback.c -- Star formation and supernova feedback.
 *
 * Implements multiple star formation prescriptions (SFprescription 0-8),
 * FIRE stellar feedback, and the feedback-free burst (FFB) mode. Updates cold
 * gas, stellar mass, metals, and reheated/ejected gas reservoirs each substep.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "core_allvars.h"

#include "model_starformation_and_feedback.h"
#include "model_misc.h"
#include "model_disk_instability.h"
#include "model_darksage_sf.h"
#include "model_darksage_instability.h"
#include "model_darksage_disc.h"

/* -------------------------------------------------------------------------
 * File-scope empirical constants (lifted per STYLE_C.md SS8).
 * -------------------------------------------------------------------------*/

/* -------------------------------------------------------------------------
 * Silent-clamp diagnostics.
 *
 * The physics deliberately clamps in a few places (H2 capped at the cold-gas
 * hydrogen budget, negative HI zeroed, reheated mass capped at the available
 * cold gas).  The clamps are part of the calibrated behaviour and must stay;
 * these counters only make them observable, so an upstream bug that floods a
 * clamp cannot hide.  Totals are printed by report_sf_clamp_counts() from
 * finalize_sage() in VERBOSE builds.  The post-depletion H2/H1 resync clamps
 * in update_from_star_formation()/update_from_feedback() fire routinely by
 * construction (H2 is computed before SF debits ColdGas) and are not counted.
 * -------------------------------------------------------------------------*/
// static int64_t clamp_count_h2_cap = 0;         /* H2 fit exceeded ColdGas * HYDROGEN_MASS_FRAC */
// static int64_t clamp_count_h1_negative = 0;    /* HI went negative after ionisation/H2 subtraction */
// static int64_t clamp_count_reheat_coldgas = 0; /* reheated mass exceeded available ColdGas */

/* Print the silent-clamp totals accumulated over the run (VERBOSE builds
 * call this from finalize_sage()). Quiet when nothing fired -- the report
 * exists to flag anomalies, and all-zero is the expected healthy state. */
// void report_sf_clamp_counts(void)
// {
//     if(clamp_count_h2_cap == 0 && clamp_count_h1_negative == 0 && clamp_count_reheat_coldgas == 0) {
//         return;
//     }
//     printf("SF/feedback clamp totals: H2 capped to hydrogen budget = %" PRId64
//            ", negative HI zeroed = %" PRId64
//            ", reheated mass capped to ColdGas = %" PRId64 "\n",
//            clamp_count_h2_cap, clamp_count_h1_negative, clamp_count_reheat_coldgas);
// }

/* SF disk effective radius: reff = SF_DISK_RADIUS_FRAC * r_s, calibrated to
 * the Milky Way disk.  Used for both the dynamical time and disk area in all
 * SF prescriptions. */
static const double SF_DISK_RADIUS_FRAC = 3.0;


/* Kauffmann (1996) eq. 7 cold-gas surface density threshold coefficient.
 * cold_crit = KAUFFMANN96_SF_THRESHOLD * Vvir * reff in code units
 * (Vvir in km/s, reff in Mpc/h, cold_crit in 10^10 Msun/h). */
static const double KAUFFMANN96_SF_THRESHOLD = 0.19;

/* Somerville et al. (2025) eq. 2: critical gas surface density below which
 * cloud formation is inefficient.  30/(pi*G) where G = 4.302e-3 pc (km/s)^2 Msun^-1.
 * Evaluates to ~2217 Msun/pc^2. */
static const double SOMERVILLE25_SIGMA_CRIT = 30.0 / (M_PI * 4.302e-3);  /* Msun/pc^2 */

/* FIRE (Muratov et al. 2015) critical circular velocity separating the
 * two power-law slopes of the wind loading factor (their eq. 11, Table 1). */
static const double FIRE_V_CRIT_KMS = 60.0;  /* km/s */

/* FIRE (Muratov et al. 2015) redshift scaling of the wind loading factor:
 * eta ~ (1+z)^alpha with alpha = 1.25 (their eq. 8). */
static const double FIRE_REDSHIFT_EXPONENT = 1.25;

/* Krumholz & Dekel (2011) eq. 22 characteristic halo mass for metal enrichment.
 * FracZleaveDisk ~ exp(-Mvir / KD11_METAL_HALO_MASS) in code units (10^10 Msun/h).
 * Same constant used in model_mergers.c. */
static const double KD11_METAL_HALO_MASS = 30.0;  /* 10^10 Msun/h */

/* Somerville et al. (2025) Equation 8: fraction of gas in dense clouds. */
static const double SOMERVILLE25_F_DENSE = 0.5;

/* Solar metallicity (Asplund et al. 2009): used to normalise Z' in K13 and KMT09.
 * Z' = Z_gas / Z_SOLAR_ASPLUND09.
 * Also the canonical definition in model_misc.c (calculate_H2_fraction_K13). */
static const double Z_SOLAR_ASPLUND09 = 0.014;

/* Critical neutral surface density for the HI ionisation cut [Msun/pc^2]
 * (Shark sigma_hi_crit): cold disk gas below this column is kept ionised by
 * the UV background and removed from the atomic (HI) remainder. */
static const double SIGMA_HI_CRIT = 0.5;

/* chi: ratio of the atomic-gas scale length to the stellar/H2 scale length,
 * applied in the HI ionisation truncation only.  chi = 1 makes the atomic disk
 * cospatial with the stellar/H2 disk, which is the published behaviour.
 * Observed disks have chi ~ 1.5-2, which would spread the same HI over a larger
 * area and so push more of it below SIGMA_HI_CRIT; H2 would be untouched, since
 * it is central and shielded, which is exactly why one radius should not set
 * both. */
static const double GAS_DISK_RADIUS_FACTOR = 1.0;

/*
 * Ionised-gas fraction of the cold disk.
 *
 * SAGE assigns all non-molecular cold hydrogen to HI, with no allowance for the
 * diffuse low-column outer disk that is kept ionised by the UV background and is
 * invisible in HI. Peer H2-based SAMs correct for this: Shark truncates the
 * neutral disk at a critical surface density (ionised_gas_fraction, sigma_hi_crit
 * ~ 0.5 Msun/pc^2), DarkSage caps the neutral fraction with the cosmic HI
 * photoionisation rate. We follow Shark: for an exponential gas disk with central
 * surface density Sigma0 = M_gas / (2 pi r_s^2), the gas beyond the radius where
 * Sigma(r) = SigmaHIcrit is ionised. With x = ln(Sigma0/Sigma_crit) the ionised
 * mass fraction is f_ion = (1 + x) * Sigma_crit / Sigma0. Returns 0 when the
 * correction is disabled or inapplicable, clamped to [0, 1].
 *
 * coldgas_code : ColdGas in code units (10^10 Msun/h)
 * rs_code      : atomic-disk scale radius in code units (Mpc/h). Callers pass
 *                atomic_disk_radius(DiskScaleRadius), i.e. GAS_DISK_RADIUS_FACTOR
 *                times the stellar/H2 scale length.
 */
/*
 * Scale radius of the atomic disk: chi * r_s, where chi = GAS_DISK_RADIUS_FACTOR.
 */
static double atomic_disk_radius(const double rs_code)
{
    return GAS_DISK_RADIUS_FACTOR * rs_code;
}

static double ionized_gas_fraction(const double coldgas_code, const double rs_code,
                                   const double h, const double sigma_hi_crit)
{
    if(coldgas_code <= 0.0 || rs_code <= 0.0 || sigma_hi_crit <= 0.0 || h <= 0.0) {
        return 0.0;
    }
    const double mgas   = CODE_MASS_TO_MSUN(coldgas_code, h);                 /* Msun */
    const double rs_pc  = CODE_LENGTH_TO_PC(rs_code, h);                       /* pc */
    const double sigma0 = mgas / (2.0 * M_PI * rs_pc * rs_pc);       /* Msun/pc^2 */
    if(sigma0 <= sigma_hi_crit) {
        return 1.0;   /* entire disk below the neutral threshold -> fully ionised */
    }
    const double x     = log(sigma0 / sigma_hi_crit);
    double f_ion       = (1.0 + x) * sigma_hi_crit / sigma0;         /* = 1 - m(<r_thresh)/m */
    if(f_ion < 0.0) f_ion = 0.0;
    if(f_ion > 1.0) f_ion = 1.0;
    return f_ion;
}

/*
 * neutral_atomic_hydrogen -- the HI mass of galaxy g's cold gas.
 *
 * The atomic remainder of the cold hydrogen, ColdGas * HYDROGEN_MASS_FRAC -
 * H2gas (floored at 0), less the ionised fraction of the outer disk
 * (ionized_gas_fraction, the Shark cut at SIGMA_HI_CRIT).  The cut applies to
 * the atomic remainder only: H2 is central and shielded.  Used by the star
 * formation step and by the hydrogen refresh after a merger burst, so both
 * report the same HI.
 */
double neutral_atomic_hydrogen(const struct GALAXY *g, const struct params *run_params)
{
    double atomicH = g->ColdGas * HYDROGEN_MASS_FRAC - g->H2gas;
    if(atomicH < 0.0) {
        atomicH = 0.0;  // H2 is capped at the budget; this guards float rounding only
    }
    const double f_ion = ionized_gas_fraction(g->ColdGas, atomic_disk_radius(g->DiskScaleRadius),
                                              run_params->Hubble_h, SIGMA_HI_CRIT);
    return atomicH * (1.0 - f_ion);
}

/*
 * SFprescription == 0 -- Croton et al. (2006): stars form from cold gas
 * above the Kauffmann (1996) eq. 7 critical mass.  Does not touch H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_croton06(const int p, const struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;

    if(galaxies[p].Vvir <= 0.0) {
        strdot = 0.0;
    } else {
        tdyn = reff / galaxies[p].Vvir;

        // from Kauffmann (1996) eq7 x piR^2, (Vvir in km/s, reff in Mpc/h) in units of 10^10Msun/h
        const double cold_crit = KAUFFMANN96_SF_THRESHOLD * galaxies[p].Vvir * reff;
        if(galaxies[p].ColdGas > cold_crit && tdyn > 0.0) {
            strdot = run_params->SfrEfficiency * (galaxies[p].ColdGas - cold_crit) / tdyn;
        } else {
            strdot = 0.0;
        }
    }

    return strdot;
}

/*
 * SFprescription == 1 -- Blitz & Rosolowsky (2006) pressure-based H2
 * fraction; SF follows the molecular gas.  Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_br06(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;


    // ========================================================================
    // Blitz and Rosolowsky (2006) - BR06 Model
    // ========================================================================

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;

    if(galaxies[p].Vvir <= 0.0) {
        galaxies[p].H2gas = 0.0;
        strdot = 0.0;
    } else {
        tdyn = reff / galaxies[p].Vvir;
        // BR06 model
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);
        if (rs_pc <= 0.0) {
            galaxies[p].H2gas = 0.0;
            strdot = 0.0;
        } else {
            // H2 mass via BR06: radial integration or single-slab
            if(run_params->H2RadialIntegrationOn) {
                calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
                // result already stored in galaxies[p].H2gas by the function
            } else {
                float disk_area_pc2;
                if (run_params->H2DiskAreaOption == 0) {
                    disk_area_pc2 = M_PI * pow(rs_pc, 2);
                } else if (run_params->H2DiskAreaOption == 1) {
                    disk_area_pc2 = M_PI * pow(3.0 * rs_pc, 2);
                } else {
                    disk_area_pc2 = 2.0 * M_PI * pow(rs_pc, 2);
                }
                const float gas_surface_density  = (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area_pc2;
                const float star_surface_density = CODE_MASS_TO_MSUN(galaxies[p].StellarMass - galaxies[p].BulgeMass, h) / disk_area_pc2;
                galaxies[p].H2gas = calculate_molecular_fraction_BR06(gas_surface_density, star_surface_density,
                                                                       rs_pc) * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
            }

            if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
                galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
                // clamp_count_h2_cap++;
            }

            if(galaxies[p].H2gas > 0.0 && tdyn > 0.0) {
                strdot = run_params->SfrEfficiency * galaxies[p].H2gas / tdyn;
            } else {
                strdot = 0.0;
            }
        }
    }

    return strdot;
}

/*
 * SFprescription == 2 -- Somerville et al. (2025) density-modulated
 * efficiency (their eqs. 2, 3, 8) applied to total cold gas; H2gas is
 * forced to zero (no H2 tracking in this prescription).
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_somerville25_coldgas(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;


    // =======================================================================
    // Somerville et al. 2025: Density Modulated Star Formation Efficiency
    // Using Equation 3 for efficiency: epsilon = (Sigma/Sigma_crit)/(1 + Sigma/Sigma_crit)
    // =======================================================================

    // No H2 tracking in this prescription
    galaxies[p].H2gas = 0.0;

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;

    if(galaxies[p].Vvir <= 0.0) {
        strdot = 0.0;
    } else {
        tdyn = reff / galaxies[p].Vvir;
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);
        float disk_area_pc2 = M_PI * pow(3.0 * rs_pc, 2); // pc^2
        float gas_surface_density = (disk_area_pc2 > 0.0) ?
            (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area_pc2 : 0.0; // Msun/pc^2

        // Critical surface density from Equation 2
        const double Sigma_crit = SOMERVILLE25_SIGMA_CRIT;

        // Cloud-scale star formation efficiency from Equation 3
        double epsilon_cl = (gas_surface_density / Sigma_crit) / (1.0 + gas_surface_density / Sigma_crit);

        // Fraction of gas in dense clouds (f_dense from Equation 8)
        const double f_dense = SOMERVILLE25_F_DENSE;

        // Star formation rate: SFR ~ epsilon_cl * f_dense * m_gas / tdyn
        if(tdyn > 0.0 && gas_surface_density > 0.0) {
            strdot = epsilon_cl * f_dense * galaxies[p].ColdGas / tdyn;
        } else {
            strdot = 0.0;
        }
    }

    return strdot;
}

/*
 * SFprescription == 3 -- Somerville et al. (2025) efficiency applied to
 * BR06 molecular gas.  Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_somerville25_h2(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;
    double total_molecular_gas;


    // =======================================================================
    // Somerville et al. 2025: Density Modulated Star Formation Efficiency with H2
    // Using Equation 3 for efficiency: epsilon = (Sigma/Sigma_crit)/(1 + Sigma/Sigma_crit)
    // But replacing cold gas with H2 gas using Blitz & Rosolowsky 2006
    // =======================================================================

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;

    if(galaxies[p].Vvir <= 0.0) {
        galaxies[p].H2gas = 0.0;
        strdot = 0.0;
    } else {
        tdyn = reff / galaxies[p].Vvir;
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);

        if (rs_pc <= 0.0) {
            galaxies[p].H2gas = 0.0;
            strdot = 0.0;
        } else {
            // H2 mass via BR06: radial integration or single-slab
            float gas_surface_density = 0.0f;
            if(run_params->H2RadialIntegrationOn) {
                calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
                // result already stored in galaxies[p].H2gas by the function
                // compute gas_surface_density for epsilon_cl below using pi*(3*r_s)^2 as reference
                const float ref_area = (float)(M_PI * pow(3.0 * rs_pc, 2));
                gas_surface_density = (ref_area > 0.0f) ? (galaxies[p].ColdGas * 1.0e10f / h) /* 1.0e10f float literal on purpose: frozen single-precision behaviour */ / ref_area : 0.0f;
            } else {
                float disk_area_pc2;
                if (run_params->H2DiskAreaOption == 0) {
                    disk_area_pc2 = M_PI * pow(rs_pc, 2);
                } else if (run_params->H2DiskAreaOption == 1) {
                    disk_area_pc2 = M_PI * pow(3.0 * rs_pc, 2);
                } else {
                    disk_area_pc2 = 2.0 * M_PI * pow(rs_pc, 2);
                }
                gas_surface_density = (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area_pc2;
                const float stellar_surface_density = (CODE_MASS_TO_MSUN(galaxies[p].StellarMass - galaxies[p].BulgeMass, h)) / disk_area_pc2;
                total_molecular_gas = calculate_molecular_fraction_BR06(gas_surface_density, stellar_surface_density,
                                                                        rs_pc) * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
                galaxies[p].H2gas = total_molecular_gas;
            }

            if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
                galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
                // clamp_count_h2_cap++;
            }

            // Critical surface density from Equation 2
            const double Sigma_crit = SOMERVILLE25_SIGMA_CRIT;

            // Cloud-scale star formation efficiency from Equation 3
            double epsilon_cl = (gas_surface_density / Sigma_crit) / (1.0 + gas_surface_density / Sigma_crit);

            // Fraction of gas in dense clouds (f_dense from Equation 8)
            const double f_dense = SOMERVILLE25_F_DENSE;

            // Star formation rate using H2 gas instead of total cold gas
            if(tdyn > 0.0 && gas_surface_density > 0.0 && galaxies[p].H2gas > 0.0) {
                strdot = epsilon_cl * f_dense * galaxies[p].H2gas / tdyn;
            } else {
                strdot = 0.0;
            }
        }
    }

    return strdot;
}

/*
 * SFprescription == 4 -- Krumholz & Dekel (2012) H2 fraction.
 * Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_kd12(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;
    double metallicity, total_molecular_gas;
    metallicity = 0.0;


    // ========================================================================
    // Krumholz and Dekel (2012) - KD12 Model
    // ========================================================================

    if(galaxies[p].Vvir <= 0.0) {
        galaxies[p].H2gas = 0.0;
        strdot = 0.0;
    } else {
        reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;
        tdyn = reff / galaxies[p].Vvir;
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);
        if (rs_pc <= 0.0) {
            galaxies[p].H2gas = 0.0;
            strdot = 0.0;
        } else {
            if(run_params->H2RadialIntegrationOn) {
                calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
            } else {
                // Choose disk area based on H2DiskAreaOption
                float disk_area;
                if (run_params->H2DiskAreaOption == 0) {
                    disk_area = M_PI * pow(rs_pc, 2);
                } else if (run_params->H2DiskAreaOption == 1) {
                    disk_area = M_PI * pow(3.0 * rs_pc, 2);
                } else {
                    disk_area = 2.0 * M_PI * pow(rs_pc, 2);
                }
                if(disk_area <= 0.0) {
                    galaxies[p].H2gas = 0.0;
                } else {
                    float surface_density = (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area;
                    if(galaxies[p].ColdGas > 0.0) {
                        metallicity = galaxies[p].MetalsColdGas / galaxies[p].ColdGas;
                    }
                    float clumping_factor = 5.0;
                    total_molecular_gas = calculate_H2_fraction_KD12(surface_density, metallicity, clumping_factor) * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
                    galaxies[p].H2gas = total_molecular_gas;
                }
            }
            // Safety check: H2 fraction cannot exceed 1.0
            if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
                galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
                // clamp_count_h2_cap++;
            }

            if (galaxies[p].H2gas > 0.0 && tdyn > 0.0) {
                strdot = run_params->SfrEfficiency * galaxies[p].H2gas / tdyn;
            } else {
                strdot = 0.0;
            }
        }
    }

    return strdot;
}

/*
 * SFprescription == 5 -- Krumholz, McKee & Tumlinson (2009) H2 fraction
 * (inline two-phase fit).  Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_kmt09(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;


    // ========================================================================
    // Krumholz, McKee, & Tumlinson (2009) - KMT09 Model
    // ========================================================================

    
    // 1. Geometry and Units
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;
    tdyn = reff / galaxies[p].Vvir;
    
    // Check for physical validity
    if(galaxies[p].Vvir <= 0.0 || galaxies[p].DiskScaleRadius <= 0.0) {
        galaxies[p].H2gas = 0.0;
        strdot = 0.0;
    } else {
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        // Scale radius in pc
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);

        if(run_params->H2RadialIntegrationOn) {
            calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
        } else {
            // Choose disk area based on H2DiskAreaOption
            float disk_area_pc2;
            if (run_params->H2DiskAreaOption == 0) {
                disk_area_pc2 = M_PI * pow(rs_pc, 2);
            } else if (run_params->H2DiskAreaOption == 1) {
                disk_area_pc2 = M_PI * pow(3.0 * rs_pc, 2);
            } else {
                disk_area_pc2 = 2.0 * M_PI * pow(rs_pc, 2);
            }

            // Gas Surface Density (Msun/pc^2) - Sigma_g
            float gas_surface_density = (disk_area_pc2 > 0.0) ?
                (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area_pc2 : 0.0;

            float metallicity_abs = 0.0;
            if(galaxies[p].ColdGas > 0.0) {
                metallicity_abs = galaxies[p].MetalsColdGas / galaxies[p].ColdGas;
            }
            float Z_prime = (metallicity_abs > 0.0) ? metallicity_abs / 0.02 : 0.0;

            const float clumping_factor = 3.0;
            float Sigma_comp = clumping_factor * gas_surface_density;
            double tau_c = 0.066 * clumping_factor * Z_prime * gas_surface_density;
            float chi = 0.77 * (1.0 + 3.1 * pow(Z_prime, 0.365));
            float s = 0.0;
            if (Sigma_comp > 0.0 && tau_c > 1e-10) {
                s = log(1.0 + 0.6 * chi + 0.01 * chi * chi) / (0.6 * tau_c);
            } else {
                s = 100.0;
            }

            float f_H2 = 0.0;
            if (s < 2.0) {
                f_H2 = 1.0 - (3.0 * s) / (4.0 + s);
            }
            if (f_H2 < 0.0) f_H2 = 0.0;
            if (f_H2 > 1.0) f_H2 = 1.0;

            galaxies[p].H2gas = f_H2 * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
        }

        // Can't create more H2 than total cold gas
        if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
            galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
            // clamp_count_h2_cap++;
        }

        if (galaxies[p].H2gas > 0.0 && tdyn > 0.0) {
            strdot = run_params->SfrEfficiency * galaxies[p].H2gas / tdyn;
        } else {
            strdot = 0.0;
        }
    }

    return strdot;
}

/*
 * SFprescription == 6 -- Krumholz (2013) molecule-poor SF law using the
 * eq. 28 depletion time.  Sets galaxies[p].H2gas and H2DepletionTime_Gyr.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_k13(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double strdot = 0.0;


    // ========================================================================
    // Krumholz 2013 (KMT+) Model
    // "The star formation law in molecule-poor galaxies"
    // Uses the analytic approximation for depletion time (Equation 28)
    // ========================================================================

    // Basic safety checks
    if(galaxies[p].Vvir <= 0.0 || galaxies[p].ColdGas <= 0.0 || galaxies[p].DiskScaleRadius <= 0.0) {
        strdot = 0.0;
        galaxies[p].H2gas = 0.0;
    } else {
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);

        if(run_params->H2RadialIntegrationOn) {
            // Radially integrate both H2 mass and K13 SFR consistently.
            // Sigma(r)/t_dep(r) is summed over the disk using the local f_H2(r) at each annulus,
            // avoiding the single-slab Sigma = M/(pi r_s^2) = 2Sigma0 overestimate.
            double strdot_k13 = 0.0;
            calculate_molecular_fraction_radial_integration(p, galaxies, run_params, &strdot_k13);
            if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
                galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
                // clamp_count_h2_cap++;
            }
            // H2DepletionTime_Gyr = M_gas / SFR_K13_integrated, set inside function
            strdot = strdot_k13;
        } else {
            // Slab path: single representative surface density from H2DiskAreaOption
            double Sigma_gas_k13 = 0.0, Sigma_star_k13 = 0.0, Z_prime_k13 = 0.01, f_H2_2p_k13 = 0.0;
            float area_pc2;
            if (run_params->H2DiskAreaOption == 0) {
                area_pc2 = M_PI * pow(rs_pc, 2);
            } else if (run_params->H2DiskAreaOption == 1) {
                area_pc2 = M_PI * pow(3.0 * rs_pc, 2);
            } else {
                area_pc2 = 2.0 * M_PI * pow(rs_pc, 2);
            }

            if(area_pc2 > 0.0) {
                Sigma_gas_k13  = (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / area_pc2;
                Sigma_star_k13 = (CODE_MASS_TO_MSUN(galaxies[p].StellarMass - galaxies[p].BulgeMass, h)) / area_pc2;
                const double Z_gas = (galaxies[p].ColdGas > 0.0) ? (galaxies[p].MetalsColdGas / galaxies[p].ColdGas) : 0.0;
                f_H2_2p_k13 = calculate_H2_fraction_K13(Sigma_gas_k13, Z_gas, 5.0);
                Z_prime_k13 = (Z_gas > 0.0) ? Z_gas / Z_SOLAR_ASPLUND09 : 0.0;
                if(Z_prime_k13 < 0.01) Z_prime_k13 = 0.01;
                galaxies[p].H2gas = f_H2_2p_k13 * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
            } else {
                galaxies[p].H2gas = 0.0;
            }

            if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
                galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
                // clamp_count_h2_cap++;
            }

            const double t_dep_Gyr = calculate_tdep_K13_Gyr((float)Sigma_gas_k13, (float)Sigma_star_k13,
                                                               rs_pc, (float)Z_prime_k13, (float)f_H2_2p_k13);
            galaxies[p].H2DepletionTime_Gyr = (t_dep_Gyr > 0.0) ? (float)t_dep_Gyr : -1.0f;

            // SFR = M_gas / t_dep, the same K13 law the radial path integrates
            // (Sigma_gas / t_dep per annulus).  Code time is h x physical time.
            const double gyr_to_code = SEC_PER_GIGAYEAR * run_params->Hubble_h / run_params->UnitTime_in_s;
            strdot = (t_dep_Gyr > 0.0) ? galaxies[p].ColdGas / (t_dep_Gyr * gyr_to_code) : 0.0;
        }
    }

    return strdot;
}

/*
 * SFprescription == 7 -- Gnedin & Draine (2014; 2016 erratum fit) H2
 * fraction.  Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_gd14(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    double reff, tdyn, strdot;

    strdot = 0.0;
    tdyn = 0.0;

    
    // ========================================================================
    // Gnedin & Draine (2014) - GD14 Model
    // Implemented using the "more accurate and simpler fit" from the 
    // 2016 Erratum (ApJ, 830, 54)
    // ========================================================================

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;

    // Basic safety checks
    if(galaxies[p].Vvir <= 0.0 || galaxies[p].ColdGas <= 0.0 || galaxies[p].DiskScaleRadius <= 0.0) {
        strdot = 0.0;
        galaxies[p].H2gas = 0.0;
    } else {
        tdyn = reff / galaxies[p].Vvir; // Code units
        
        const float h = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
        // Scale radius in pc
        const float rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);

        if(run_params->H2RadialIntegrationOn) {
            calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
        } else {
            // Choose disk area based on H2DiskAreaOption
            float disk_area_pc2;
            if (run_params->H2DiskAreaOption == 0) {
                disk_area_pc2 = M_PI * pow(rs_pc, 2);
            } else if (run_params->H2DiskAreaOption == 1) {
                disk_area_pc2 = M_PI * pow(3.0 * rs_pc, 2);
            } else {
                disk_area_pc2 = 2.0 * M_PI * pow(rs_pc, 2);
            }

            double Sigma_gas = 0.0;
            if(disk_area_pc2 > 0.0) {
                Sigma_gas = (CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h)) / disk_area_pc2;
            }

            const double metallicity_abs = (galaxies[p].ColdGas > 0.0) ?
                galaxies[p].MetalsColdGas / galaxies[p].ColdGas : 0.0;
            const double f_H2 = calculate_H2_fraction_GD14(Sigma_gas, metallicity_abs, rs_pc);
            galaxies[p].H2gas = f_H2 * (galaxies[p].ColdGas * HYDROGEN_MASS_FRAC);
        }

        // Can't create more H2 than total cold gas
        if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
            galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
            // clamp_count_h2_cap++;
        }

        if(galaxies[p].H2gas > 0.0 && tdyn > 0.0) {
            strdot = run_params->SfrEfficiency * galaxies[p].H2gas / tdyn;
        } else {
            strdot = 0.0;
        }
    }

    return strdot;
}

/*
 * SFprescription == 8 -- Leroy et al. (2008) H2 fraction from the midplane
 * pressure; SF follows the molecular gas.  Their fixed H2 depletion time is
 * H2DepletionMode 6.  Sets galaxies[p].H2gas.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_leroy08(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    const double h = run_params->Hubble_h;
    const double rs_pc = CODE_LENGTH_TO_PC(galaxies[p].DiskScaleRadius, h);

    galaxies[p].H2gas = 0.0;
    if(galaxies[p].Vvir <= 0.0 || rs_pc <= 0.0) {
        return 0.0;
    }

    // H2 mass: radial integration or single-slab
    if(run_params->H2RadialIntegrationOn) {
        calculate_molecular_fraction_radial_integration(p, galaxies, run_params, NULL);
    } else {
        const double area_rs2 = (run_params->H2DiskAreaOption == 0) ? 1.0 : (run_params->H2DiskAreaOption == 1) ? 9.0 : 2.0;
        const double disk_area_pc2 = area_rs2 * M_PI * rs_pc * rs_pc;
        const double sigma_gas = CODE_MASS_TO_MSUN(galaxies[p].ColdGas, h) / disk_area_pc2;
        const double sigma_star = CODE_MASS_TO_MSUN(galaxies[p].StellarMass - galaxies[p].BulgeMass, h) / disk_area_pc2;
        galaxies[p].H2gas = calculate_molecular_fraction_Leroy08(sigma_gas, sigma_star, rs_pc)
                            * galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
    }
    if(galaxies[p].H2gas > galaxies[p].ColdGas * HYDROGEN_MASS_FRAC) {
        galaxies[p].H2gas = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC;
    }

    // we take the typical star forming region as 3.0*r_s using the Milky Way as a guide
    const double tdyn = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius / galaxies[p].Vvir;
    return run_params->SfrEfficiency * galaxies[p].H2gas / tdyn;
}

/*
 * H2DepletionMode > 0 -- SFR = M_mol / t_dep for every H2 prescription, in place of its
 * efficiency x M_H2 / t_dyn law.  M_mol = H2gas / HYDROGEN_MASS_FRAC (helium included,
 * as in all the depletion-time laws).  t_dep follows H2DepletionMode (see
 * h2_depletion_time_gyr in model_h2_chemistry.c): modes 1 (1 Gyr), 5 (DarkSage) and 6
 * (Leroy+08) are constants, set here; modes 2-4 are local laws, integrated over the disk in
 * calculate_molecular_fraction_radial_integration, which stores the effective M_mol / SFR in
 * H2DepletionTime_Gyr.
 *
 * Returns the instantaneous SFR strdot [10^10 Msun/h / code time].
 */
static double sfr_fixing_gas_tdep(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    const int mode = run_params->H2DepletionMode;
    if(mode == 1 || mode == 5 || mode == 6) {
        /* constant depletion times: no dependence on the disc */
        galaxies[p].H2DepletionTime_Gyr = (galaxies[p].H2gas > 0.0) ? (float)h2_depletion_time_gyr(0.0, 0.0, 0.0, mode) : -1.0f;
    }
    if(galaxies[p].H2gas <= 0.0 || galaxies[p].H2DepletionTime_Gyr <= 0.0f) {
        return 0.0;
    }
    /* code time is h x physical time (time unit (Mpc/h)/(km/s)), see docs/physics/units.md */
    const double gyr_to_code = SEC_PER_GIGAYEAR * run_params->Hubble_h / run_params->UnitTime_in_s;
    return (galaxies[p].H2gas / HYDROGEN_MASS_FRAC) / (galaxies[p].H2DepletionTime_Gyr * gyr_to_code);
}

/*
 * sn_reheat_loading -- SN mass loading eta = reheated cold gas per unit stellar
 * mass formed (main, non-FFB path).
 *
 * FIREmodeOn == 1: eta = FeedbackReheatingEpsilon * (1+z)^1.25 * (V/60)^beta,
 * capped by capped_eta_reheat() (Muratov et al. 2015, eqs. 8, 11), and stored
 * in galaxies[p].MassLoading.  Otherwise the fixed FeedbackReheatingEpsilon
 * (Croton et al. 2006).  Zero when SupernovaRecipeOn != 1.  eta depends only
 * on the halo (Vvir, z), so the same value applies to every disc annulus in
 * DarkSAGEMode.
 *
 * *fire_scaling_out receives the FIRE (1+z)^alpha (V/V_crit)^beta factor that
 * sn_ejected_mass() reuses for the ejection energy (zero when FIRE is off).
 */
static double sn_reheat_loading(const int p, double *fire_scaling_out, struct GALAXY *galaxies,
                                const struct params *run_params)
{
// FIRE velocity/redshift scaling (Muratov et al. 2015, eq. 9/11).
// Pre-computed once and reused for both reheating and ejection to avoid
// duplication. scaling = (1+z)^alpha * (V/V_crit)^beta, where beta has two
// slopes: -3.2 below FIRE_V_CRIT_KMS and -1.0 above.  Zero when FIRE is off.
double fire_scaling = 0.0;
if(run_params->FIREmodeOn == 1 && run_params->SupernovaRecipeOn == 1) {
    const double z_fire = run_params->ZZ[galaxies[p].SnapNum];
    const double vc_fire = galaxies[p].Vvir;
    if(vc_fire > 0.0 && z_fire >= 0.0) {
        const double vc_floored = (vc_fire < 1.0) ? 1.0 : vc_fire;
        const double v_term = (vc_floored < FIRE_V_CRIT_KMS)
            ? pow(vc_floored / FIRE_V_CRIT_KMS, -3.2)
            : pow(vc_floored / FIRE_V_CRIT_KMS, -1.0);
        fire_scaling = pow(1.0 + z_fire, FIRE_REDSHIFT_EXPONENT) * v_term;
    }
}

double eta = 0.0;
if(run_params->SupernovaRecipeOn == 1) {
    if(run_params->FIREmodeOn == 1) {
        // FIRE: eta = FeedbackReheatingEpsilon * fire_scaling (Muratov+2015)
        eta = capped_eta_reheat(
            run_params->FeedbackReheatingEpsilon * fire_scaling, galaxies[p].Vvir, run_params);
        galaxies[p].MassLoading = (float)eta;
    } else {
        eta = run_params->FeedbackReheatingEpsilon;
    }
}

    *fire_scaling_out = fire_scaling;
    return eta;
}

/*
 * sn_ejected_mass -- hot gas ejected from the halo by the SN energy left over
 * after reheating (main, non-FFB path).
 *
 * FIREmodeOn == 1: energy-based ejection (Hirschmann et al. 2016),
 * E_FB = coupling(fire_scaling) * 0.5 * stars * eta_SN * E_SN, minus the energy
 * 0.5 * reheated * Vvir^2 spent lifting the reheated gas, ejected at
 * 0.5 * Vvir^2 per unit mass.  Otherwise the Croton et al. (2006) form
 * (epsilon_eject * eta_SN E_SN / Vvir^2 - epsilon_reheat) * stars, or the
 * Karpov et al. (2020) momentum-driven form when KarpovModeOn == 1, which
 * also replaces *reheated_inout with its SN cooling mass.
 * All masses [10^10 Msun/h]; returns >= 0.
 */
static double sn_ejected_mass(const int p, const double stars, double *reheated_inout,
                              const double fire_scaling, struct GALAXY *galaxies,
                              const struct params *run_params)
{
    double ejected_mass;
    double reheated_mass = *reheated_inout;

// determine ejection
if(run_params->SupernovaRecipeOn == 1) {
    if(galaxies[p].Vvir > 0.0) {
        if(run_params->FIREmodeOn == 1) {
            // FIRE: energy-based ejection (Hirschmann+2016).
            // E_FB = epsilon_eject * fire_scaling * 0.5 * M_* * (eta_SN * E_SN)
            // Eject whatever energy remains after lifting the reheated gas.
            const double vc = galaxies[p].Vvir;
            const double E_FB = sn_energy_coupling(fire_scaling, run_params) *
                                0.5 * stars * (run_params->EtaSNcode * run_params->EnergySNcode);
            const double E_lift = 0.5 * reheated_mass * vc * vc;
            ejected_mass = (E_FB > E_lift) ? (E_FB - E_lift) / (0.5 * vc * vc) : 0.0;
        } else {
            // Original non-FIRE calculation
            ejected_mass = (run_params->FeedbackEjectionEfficiency * 
                           (run_params->EtaSNcode * run_params->EnergySNcode) / 
                           (galaxies[p].Vvir * galaxies[p].Vvir) -
                           run_params->FeedbackReheatingEpsilon) * stars;
        }
        if (run_params->KarpovModeOn == 1 && galaxies[p].Vvir > 0.0 &&
            galaxies[p].ColdGas > 0.0 && galaxies[p].DiskScaleRadius > 0.0 &&
            run_params->Hubble_h > 0.0 && isfinite(stars) && isfinite(galaxies[p].MetalsColdGas)) {
            // Calculate Metallicity (Z/Z_sun)
            double Z_ratio = 0.0;
            if(galaxies[p].ColdGas > 0.0) {
                // Assuming MetalsColdGas is in the same mass units as ColdGas
                Z_ratio = (galaxies[p].MetalsColdGas / galaxies[p].ColdGas) / Z_SOLAR_ASPLUND09; 
            }

            // Enforce the low-metallicity floor
            if (Z_ratio < 0.01) {
                Z_ratio = 0.01; // H and He cooling dominates below this
            }

            // --- Calculate Gas Number Density (n) in cm^-3 ---
            // 1. Convert DiskRadius to physical cm (assuming input is comoving Mpc/h)
            double r_disk_cm = (galaxies[p].DiskScaleRadius / run_params->Hubble_h) * CM_PER_MPC;
            
            // 2. Estimate disk volume (Cylinder: V = pi * r^2 * h)
            double scale_height_cm = 0.1 * r_disk_cm; // Typical SAM assumption: h is 10% of R
            double volume_cm3 = M_PI * r_disk_cm * r_disk_cm * scale_height_cm;
            
            // 3. Convert ColdGas mass to grams
            double mass_msun = CODE_MASS_TO_MSUN(galaxies[p].ColdGas, run_params->Hubble_h);
            double mass_grams = mass_msun * SOLAR_MASS;
            
            // 4. Calculate number density (n = rho / mean_molecular_weight)
            double rho = mass_grams / volume_cm3;
            double n = rho / (1.4 * PROTONMASS);

            // KARPOV ET AL. (2020) RECIPE
            
            // Assuming 1 SN per 100 M_sun of stars formed[cite: 1]
            double m_stars_msun = CODE_MASS_TO_MSUN(stars, run_params->Hubble_h);
            double num_sn = m_stars_msun * run_params->EtaSN;
            
            // Table 2 Parameters[cite: 1]
            double M_cool_A = 5.914e2;
            double M_cool_alpha = 1.944;
            double M_cool_beta = -0.057;
            double M_cool_gamma = -0.302;
            double P_A = 3.252e43;
            double P_alpha = 1.404;
            double P_beta = -5.730;
            double P_gamma = -1.487;

            /* 
             * IMPORTANT: The OCR of Equation 5 in the PDF is distorted ("X = A10810(2 (-) Z \beta").
             * The mathematical form below is a placeholder power-law. You must open the original 
             * PDF to verify the exact arrangement of the alpha, beta, and gamma exponents. 
             */
            // double M_cool_A = 5.914e2, M_cool_alpha = 1.944, M_cool_beta = -0.057, M_cool_gamma = -0.302;
            // double P_A = 3.252e43,     P_alpha = 1.404,      P_beta = -5.730,      P_gamma = -1.487;

            if (isfinite(n) && n > 0.0 && isfinite(num_sn) && num_sn >= 0.0) {
                double m_cool_single = M_cool_A * pow(M_cool_alpha, log10(100.0 / n)) * pow(Z_ratio - M_cool_beta, M_cool_gamma);
                double p_single = P_A * pow(P_alpha, log10(100.0 / n)) * pow(Z_ratio - P_beta, P_gamma);

                // 1. Reheated Mass: SN cooling mass * number of SN[cite: 1]
                double total_reheated_msun = m_cool_single * num_sn;
                reheated_mass = MSUN_TO_CODE_MASS(total_reheated_msun, run_params->Hubble_h);

                // 2. Ejected Mass: Momentum-driven ejection[cite: 1]
                double total_momentum = p_single * num_sn; 
            
            // Convert Vvir (km/s) to cm/s for escape velocity calculation
                double v_esc_cm_s = galaxies[p].Vvir * 1e5; 
            
                if (v_esc_cm_s > 0.0 && isfinite(m_cool_single) && isfinite(p_single)) {
                    double total_ejected_mass_g = total_momentum / v_esc_cm_s;
                    double total_ejected_mass_msun = total_ejected_mass_g / SOLAR_MASS;
                    ejected_mass = MSUN_TO_CODE_MASS(total_ejected_mass_msun, run_params->Hubble_h);
                }
            }
        }
    } else {
        ejected_mass = 0.0;
    }
    
    if(ejected_mass < 0.0) {
        ejected_mass = 0.0;
    }
} else {
    ejected_mass = 0.0;
}

    *reheated_inout = reheated_mass;
    return ejected_mass;
}

/*
 * SN feedback masses for one SF event (main, non-FFB path).
 *
 * Given the stellar mass formed this substep (*stars_inout), computes the
 * reheated mass eta * stars (sn_reheat_loading) and the ejected hot gas
 * (sn_ejected_mass).  Rescales *stars_inout and the reheated mass together
 * when their sum exceeds the available cold gas.  All masses [10^10 Msun/h].
 */
static void compute_sn_feedback(const int p, double *stars_inout, double *reheated_out,
                                double *ejected_out, struct GALAXY *galaxies,
                                const struct params *run_params)
{
    double stars = *stars_inout;
    double fire_scaling;
    const double eta = sn_reheat_loading(p, &fire_scaling, galaxies, run_params);
    double reheated_mass = eta * stars;

XASSERT(reheated_mass >= 0.0, -1,
        "Error: Expected reheated gas-mass = %g to be >=0.0\n", reheated_mass);

// cant use more cold gas than is available! so balance SF and feedback
if((stars + reheated_mass) > galaxies[p].ColdGas && (stars + reheated_mass) > 0.0) {
    const double fac = galaxies[p].ColdGas / (stars + reheated_mass);
    stars *= fac;
    reheated_mass *= fac;
}

    *ejected_out  = sn_ejected_mass(p, stars, &reheated_mass, fire_scaling, galaxies, run_params);
    *stars_inout  = stars;
    *reheated_out = reheated_mass;
}

/*
 * SN feedback masses for one FFB star formation event.
 *
 * Same scalings as compute_sn_feedback(), but kept as a separate function
 * because the FFB path deliberately differs: the FIRE branch guards on a
 * validity flag and leaves the reheated mass at zero when the FIRE scaling
 * is undefined (Vvir <= 0 or z < 0) instead of falling through.
 * All masses [10^10 Msun/h].
 */
static void compute_sn_feedback_ffb(const int p, double *stars_inout, double *reheated_out,
                                    double *ejected_out, struct GALAXY *galaxies,
                                    const struct params *run_params)
{
    double stars = *stars_inout;
    double reheated_mass = 0.0;
    double ejected_mass  = 0.0;

// FIRE velocity/redshift scaling (Muratov et al. 2015), computed once and
// reused for both reheating and ejection: z and Vvir do not change between
// the two blocks, so the value is identical. Mirrors the main SF path.
double fire_scaling = 0.0;
int fire_scaling_valid = 0;
if(run_params->SupernovaRecipeOn == 1 && run_params->FIREmodeOn == 1) {
    const double z  = run_params->ZZ[galaxies[p].SnapNum];
    const double vc = galaxies[p].Vvir;
    if(vc > 0.0 && z >= 0.0) {
        const double vc_floored = (vc < 1.0) ? 1.0 : vc;
        const double z_term     = pow(1.0 + z, FIRE_REDSHIFT_EXPONENT);
        const double v_term     = (vc_floored < FIRE_V_CRIT_KMS) ?
            pow(vc_floored / FIRE_V_CRIT_KMS, -3.2) : pow(vc_floored / FIRE_V_CRIT_KMS, -1.0);
        fire_scaling = z_term * v_term;
        fire_scaling_valid = 1;
    }
}

if(run_params->SupernovaRecipeOn == 1) {
    if(run_params->FIREmodeOn == 1) {
        if(fire_scaling_valid) {
            const double eta_reheat  = capped_eta_reheat(
                run_params->FeedbackReheatingEpsilon * fire_scaling, galaxies[p].Vvir, run_params);
            galaxies[p].MassLoading  = (float)eta_reheat;
            reheated_mass            = eta_reheat * stars;
        } else {
            galaxies[p].MassLoading  = 0.0f;  // no valid FIRE scaling: no reheating this burst
        }
    } else {
        reheated_mass = run_params->FeedbackReheatingEpsilon * stars;
    }
}

XASSERT(reheated_mass >= 0.0, -1,
        "Error: Expected reheated gas-mass = %g to be >=0.0\n", reheated_mass);

// No stars + reheated balance here, unlike compute_sn_feedback() on the main
// path, which rescales both when stars + reheated_mass > ColdGas.  This is
// deliberate.  In the feedback-free regime the SN energy does not throttle the
// burst (docs/physics/starformation_and_feedback.md), so the stars are capped
// at the cold gas only and are never reduced by the feedback.  The reheated
// mass, eta * stars (the caller has already capped the stars), sets the lift
// cost E_lift of the ejection below as it stands; the caller then clamps it to
// the cold gas the burst leaves behind.  Where that clamp acts, the ejection is
// smaller than one computed from the gas actually reheated.  This is the model
// of SAGE26 Paper II: computing the ejection from the clamped mass instead
// (tried after v1.0.1) ejected more gas from the most massive FFB haloes and
// lowered the stellar mass at z = 7.3 by 19%, and balancing as on the main
// path lowered it by 35%.
if(stars > galaxies[p].ColdGas) stars = galaxies[p].ColdGas;

if(run_params->SupernovaRecipeOn == 1) {
    if(galaxies[p].Vvir > 0.0) {
        if(run_params->FIREmodeOn == 1) {
            if(fire_scaling_valid) {
                const double vc         = galaxies[p].Vvir;
                const double E_FB       = sn_energy_coupling(fire_scaling, run_params)
                                          * 0.5 * stars
                                          * (run_params->EtaSNcode * run_params->EnergySNcode);
                const double E_lift     = 0.5 * reheated_mass * vc * vc;
                ejected_mass = (E_FB > E_lift) ? (E_FB - E_lift) / (0.5 * vc * vc) : 0.0;
            }
        } else {
            ejected_mass = (run_params->FeedbackEjectionEfficiency
                            * (run_params->EtaSNcode * run_params->EnergySNcode)
                            / (galaxies[p].Vvir * galaxies[p].Vvir)
                            - run_params->FeedbackReheatingEpsilon) * stars;
        }
    }
    if(ejected_mass < 0.0) ejected_mass = 0.0;
}

    *stars_inout  = stars;
    *reheated_out = reheated_mass;
    *ejected_out  = ejected_mass;
}

static void route_feedback_to_reservoirs(const int p, const int centralgal, const double reheated_mass,
                                         double ejected_mass, const double metallicity, const double reheated_dust,
                                         struct GALAXY *galaxies, const struct params *run_params);

/* Angular momentum of a set of annuli, sum of j_mid m */
static double annuli_ang_mom(const double *mass, const struct params *run_params)
{
    double J = 0.0;
    for(int i = 0; i < N_BINS; i++) J += 0.5 * (run_params->DiscBinEdge[i] + run_params->DiscBinEdge[i+1]) * mass[i];
    return J;
}

/*
 * Re-bin galaxy p's stellar annuli with every j scaled by cos_angle, mixing the
 * velocity dispersions by mass (DarkSage project_disc_with_dispersion()): the
 * mass and the mass-weighted variance are re-binned alike.
 */
static void project_stars_with_dispersion(const int p, const double cos_angle, struct GALAXY *galaxies,
                                          const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    float var[N_BINS];
    for(int i = 0; i < N_BINS; i++) var[i] = (float)(g->DiscStars[i] * g->VelDispStars[i] * g->VelDispStars[i]);
    double m[N_BINS], z[N_BINS], v[N_BINS];
    darksage_project_disc(g->DiscStars, cos_angle, m, run_params, g->Rvir, g->Vvir);
    darksage_project_disc(g->DiscStarsMetals, cos_angle, z, run_params, g->Rvir, g->Vvir);
    darksage_project_disc(var, cos_angle, v, run_params, g->Rvir, g->Vvir);
    for(int i = 0; i < N_BINS; i++) {
        g->DiscStars[i] = (float)m[i];
        g->DiscStarsMetals[i] = (float)z[i];
        if(m[i] > 0.0) g->VelDispStars[i] = (float)sqrt(v[i] / m[i]);
    }
}

/*
 * darksage_combine_stellar_discs -- add stars just formed in the gas disc to the
 * stellar disc (DarkSage combine_stellar_discs(); Stevens et al. 2016 Sec. 3.6).
 *
 * Algorithm:
 *   1. The combined disc's axis is the J-weighted mean of the gas-disc axis
 *      (new stars, J_new) and the stellar-disc axis (J_sdisc); with no stellar
 *      disc it is the gas axis.
 *   2. If the axes differ, both discs are projected onto the new axis, every
 *      j scaled by the cosine of its tilt (stars move inwards); the old
 *      disc's dispersions mix by mass as stars change bin.
 *   3. The new stars carry the cold gas's dispersion, 11 + 11.3 z km/s, mixed
 *      by mass into each annulus.
 *   4. If either disc counter-rotates relative to the new axis, the combined
 *      disc is shrunk by (J_sum - 2 J_retro) / J_sum to conserve J.
 * The caller adds the new stars to StellarMass.
 */
static void darksage_combine_stellar_discs(const int p, const double new_stars[N_BINS], const double new_metals[N_BINS],
                                           struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    const double sigma_gas = darksage_cold_gas_dispersion(run_params->ZZ[g->SnapNum], run_params);

    /* Step 1: new stellar-disc axis */
    double disc_stars[N_BINS];
    double disc_sum = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        disc_stars[i] = g->DiscStars[i];
        disc_sum += disc_stars[i];
    }
    const double J_new = annuli_ang_mom(new_stars, run_params);
    double J_sdisc = 0.0, cos_sdisc = 1.0, cos_new = 1.0, axis[3];
    if(disc_sum > 0.0) {
        J_sdisc = annuli_ang_mom(disc_stars, run_params);
        for(int k = 0; k < 3; k++) axis[k] = g->SpinGas[k] * J_new + g->SpinStars[k] * J_sdisc;
        const double n = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        if(n > 0.0) {
            for(int k = 0; k < 3; k++) axis[k] /= n;
        } else {
            for(int k = 0; k < 3; k++) axis[k] = g->SpinGas[k];
        }
        cos_sdisc = g->SpinStars[0] * axis[0] + g->SpinStars[1] * axis[1] + g->SpinStars[2] * axis[2];
        cos_new = g->SpinGas[0] * axis[0] + g->SpinGas[1] * axis[1] + g->SpinGas[2] * axis[2];
    } else {
        for(int k = 0; k < 3; k++) axis[k] = g->SpinGas[k];
    }

    /* Step 2: project both discs onto the new axis */
    double add[N_BINS], add_metals[N_BINS];
    if(cos_sdisc < 1.0) {
        project_stars_with_dispersion(p, cos_sdisc, galaxies, run_params);
        float tmp[N_BINS], tmpz[N_BINS];
        for(int i = 0; i < N_BINS; i++) {
            tmp[i] = (float)new_stars[i];
            tmpz[i] = (float)new_metals[i];
        }
        darksage_project_disc(tmp, cos_new, add, run_params, g->Rvir, g->Vvir);
        darksage_project_disc(tmpz, cos_new, add_metals, run_params, g->Rvir, g->Vvir);
    } else {
        for(int i = 0; i < N_BINS; i++) {
            add[i] = new_stars[i];
            add_metals[i] = new_metals[i];
        }
    }

    /* Step 3: add the new stars at the cold gas's dispersion */
    for(int i = 0; i < N_BINS; i++) {
        if(add[i] <= 0.0) continue;
        const double m_old = g->DiscStars[i], s_old = g->VelDispStars[i];
        g->VelDispStars[i] = (float)sqrt((m_old * s_old * s_old + add[i] * sigma_gas * sigma_gas) / (m_old + add[i]));
        g->DiscStars[i] += (float)add[i];
        g->DiscStarsMetals[i] += (float)add_metals[i];
    }

    /* Step 4: counter-rotating stars shrink the disc */
    double J_retro = 0.0;
    if(cos_sdisc < 0.0) J_retro = J_sdisc * fabs(cos_sdisc);
    else if(cos_new < 0.0) J_retro = J_new * fabs(cos_new);
    const double J_sum = J_sdisc * fabs(cos_sdisc) + J_new * fabs(cos_new);
    if(J_retro > 0.0 && J_sum > 0.0) {
        double factor = (J_sum - 2.0 * J_retro) / J_sum;
        if(factor < 1.0e-3) factor = 1.0e-3;
        project_stars_with_dispersion(p, factor, galaxies, run_params);
    }

    for(int k = 0; k < 3; k++) g->SpinStars[k] = (float)axis[k];
}

/*
 * darksage_form_stars -- DarkSAGEMode star formation and SN feedback, annulus
 * by annulus.
 *
 * The disc annuli (DiscGas, DiscStars, ...) are the state; the galaxy totals
 * (ColdGas, MetalsColdGas, H2gas, H1gas) are their sums.  Follows the annulus
 * loop of DarkSage's starformation_and_feedback() (Stevens, Croton & Mutch
 * 2016, Sec. 3.5; Stevens et al. 2024), with SAGE26's feedback mass loading in
 * place of DarkSage's energy-driven one.
 *
 * Algorithm:
 *   1. For each annulus i with stars_bin[i] of gas turned into stars this
 *      substep: reheat eta * stars (eta from sn_reheat_loading(), the same
 *      for every annulus), scaling both down if they exceed DiscGas[i] (as
 *      compute_sn_feedback() does for the whole disc).  Remove the
 *      (1 - R) * stars locked up plus the reheated gas at the annulus
 *      metallicity, and return the instantaneous-recycling yield to the
 *      annulus (the FracZleaveDisk share goes to the hot reservoir).
 *   2. Add the new stars to the stellar annuli, carrying the gas-disc spin
 *      into the stellar disc (mass-weighted).
 *   3. Reset the galaxy totals from the annuli; record SfrDisk and the SFH.
 *   4. Send the reheated gas (at its mass-weighted metallicity) and the SN
 *      ejection of the whole substep's stars to the reservoirs
 *      (route_feedback_to_reservoirs()).
 *   5. HI per annulus: the hydrogen not in H2, zero where the annulus gas
 *      column is below SIGMA_HI_CRIT (the Shark ionised-gas cut, applied
 *      locally instead of to an exponential disc).
 *
 * Inputs:
 *   stars_bin -- gas mass turned into stars in each annulus this substep
 *                [10^10 Msun/h], before the feedback balance of step 1.
 *   dt, step  -- substep length (code units) and index.
 *
 * Invariants:
 *   - Each annulus loses at most its own gas.
 *   - ColdGas == sum(DiscGas), MetalsColdGas == sum(DiscGasMetals) on exit.
 */
static void darksage_form_stars(const int p, const int centralgal, const double stars_bin[N_BINS],
                                const double dt, const int step, const int ffb,
                                struct GALAXY *galaxies, const struct params *run_params)
{
    const double R = run_params->RecycleFraction;
    const float h = run_params->Hubble_h;
    double fire_scaling;
    double eta = sn_reheat_loading(p, &fire_scaling, galaxies, run_params);
    /* KarpovModeOn: sn_ejected_mass() sets its own reheated mass, so take its loading per unit
     * stellar mass for the annuli here, before any gas leaves them */
    if(run_params->SupernovaRecipeOn == 1 && run_params->KarpovModeOn == 1) {
        double stars_total = 0.0;
        for(int i = 0; i < N_BINS; i++) stars_total += stars_bin[i];
        if(stars_total > 0.0) {
            double reheated_karpov = eta * stars_total;
            (void)sn_ejected_mass(p, stars_total, &reheated_karpov, fire_scaling, galaxies, run_params);
            eta = reheated_karpov / stars_total;
        }
    }
    const double FracZleaveDiskVal = run_params->FracZleaveDisk * exp(-1.0 * galaxies[centralgal].Mvir / KD11_METAL_HALO_MASS);

    // Accumulate (+=) per substep bin, as the merger burst does for the bulge,
    // so SfrDiskZ is the gas-weighted metallicity of all samples in the bin.
    galaxies[p].SfrDiskColdGas[step] += galaxies[p].ColdGas;
    galaxies[p].SfrDiskColdGasMetals[step] += galaxies[p].MetalsColdGas;

    /* Step 1: star formation, reheating and yields in each annulus */
    double new_stars[N_BINS], new_stars_metals[N_BINS];
    double stars_sum = 0.0, new_stars_sum = 0.0, new_metals_sum = 0.0;
    double reheated_sum = 0.0, reheated_metals = 0.0, metals_leaving_disk = 0.0;
    double locked_dust = 0.0, reheated_dust = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        new_stars[i] = new_stars_metals[i] = 0.0;
        const double gas = galaxies[p].DiscGas[i];
        double stars = stars_bin[i];
        if(gas <= 0.0 || stars <= 0.0) continue;

        if(stars > gas) stars = gas;
        double reheated = eta * stars;
        if(ffb) {
            /* feedback-free burst: the stars are not limited by the feedback, which is
             * capped at the gas the burst leaves (starformation_ffb()) */
            const double left = gas - (1.0 - R) * stars;
            if(reheated > left) reheated = (left > 0.0) ? left : 0.0;
        } else if(stars + reheated > gas) {
            const double fac = gas / (stars + reheated);
            stars *= fac;
            reheated *= fac;
        }

        const double Z = galaxies[p].DiscGasMetals[i] / gas;
        new_stars[i] = (1.0 - R) * stars;
        new_stars_metals[i] = Z * new_stars[i];
        /* DustySAGEMode: the stars and the reheated gas take the annulus's dust */
        const double dtg = galaxies[p].DiscDust[i] / gas;
        const double dust_out = (dtg * (new_stars[i] + reheated) < galaxies[p].DiscDust[i])
                              ? dtg * (new_stars[i] + reheated) : galaxies[p].DiscDust[i];
        if(dust_out > 0.0) {
            const double f_locked = new_stars[i] / (new_stars[i] + reheated);
            locked_dust += f_locked * dust_out;
            reheated_dust += (1.0 - f_locked) * dust_out;
            galaxies[p].DiscDust[i] -= (float)dust_out;
            if(galaxies[p].DiscDust[i] < 0.0f) galaxies[p].DiscDust[i] = 0.0f;
        }
        galaxies[p].DiscGas[i] -= new_stars[i] + reheated;
        galaxies[p].DiscGasMetals[i] -= Z * (new_stars[i] + reheated);
        if(galaxies[p].DiscGas[i] < 0.0f) galaxies[p].DiscGas[i] = 0.0f;
        if(galaxies[p].DiscGasMetals[i] < 0.0f) galaxies[p].DiscGasMetals[i] = 0.0f;

        /* SNII yield, instantaneous recycling: the FracZleaveDisk share
         * (Krumholz & Dekel 2011 eq. 22) leaves the disc, the rest stays in
         * the annulus that formed the stars -- unless it has no gas left */
        const double yield = sage26_yield(run_params) * stars;
        if(galaxies[p].DiscGas[i] > 0.0f) {
            galaxies[p].DiscGasMetals[i] += (1.0 - FracZleaveDiskVal) * yield;
            galaxies[p].DustMetalsStep += (1.0 - FracZleaveDiskVal) * yield;
            metals_leaving_disk += FracZleaveDiskVal * yield;
            /* a nearly emptied annulus cannot hold more metals than gas: the excess leaves */
            if(galaxies[p].DiscGasMetals[i] > galaxies[p].DiscGas[i]) {
                metals_leaving_disk += galaxies[p].DiscGasMetals[i] - galaxies[p].DiscGas[i];
                galaxies[p].DiscGasMetals[i] = galaxies[p].DiscGas[i];
            }
        } else {
            metals_leaving_disk += yield;
        }

        if(dt > 0.0) galaxies[p].DiscSFR[i] += (float)(stars / dt);
        galaxies[p].DustStarsStep += stars;
        stars_sum += stars;
        new_stars_sum += new_stars[i];
        new_metals_sum += new_stars_metals[i];
        reheated_sum += reheated;
        reheated_metals += Z * reheated;
    }

    /* the annuli's dust leaves the galaxy total (ColdDust == sum(DiscDust)) */
    if(locked_dust + reheated_dust > galaxies[p].ColdDust) {
        const double f = (locked_dust + reheated_dust > 0.0) ? galaxies[p].ColdDust / (locked_dust + reheated_dust) : 0.0;
        locked_dust *= f;
        reheated_dust *= f;
    }
    galaxies[p].ColdDust -= (float)(locked_dust + reheated_dust);
    if(run_params->DustySAGEMode == 2) galaxies[p].MetalsStellarMass += locked_dust;

    /* Step 2: the new stars join the stellar disc (DarkSage combine_stellar_discs()) */
    if(new_stars_sum > 0.0) {
        darksage_combine_stellar_discs(p, new_stars, new_stars_metals, galaxies, run_params);
        galaxies[p].StellarMass += new_stars_sum;
        galaxies[p].MetalsStellarMass += new_metals_sum;
    }

    /* Step 3: galaxy totals from the annuli */
    double gas_sum = 0.0, gas_metals_sum = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        gas_sum += galaxies[p].DiscGas[i];
        gas_metals_sum += galaxies[p].DiscGasMetals[i];
    }
    galaxies[p].ColdGas = gas_sum;
    galaxies[p].MetalsColdGas = gas_metals_sum;

    if(dt > 0.0) galaxies[p].SfrDisk[step] += stars_sum / dt;
    if(run_params->SaveFullSFH) {
        const int snapnum = galaxies[p].SnapNum;
        if(snapnum >= 0 && snapnum < run_params->SimMaxSnaps) {
            galaxies[p].SFHMassDisk[snapnum] += new_stars_sum;
            if(run_params->SaveFullMH) {
                galaxies[p].MHMetalsDisk[snapnum] += new_metals_sum + ((run_params->DustySAGEMode == 2) ? locked_dust : 0.0);
            }
        }
    }

    /* Step 4: reheated gas and hot-gas ejection go to the reservoirs */
    if(run_params->SupernovaRecipeOn == 1) {
        /* reheated_sum is what the annuli lost; sn_ejected_mass() may reset its copy (KarpovModeOn) */
        double reheated_check = reheated_sum;
        const double ejected = sn_ejected_mass(p, stars_sum, &reheated_check, fire_scaling, galaxies, run_params);
        const double Z_reheat = (reheated_sum > 0.0) ? reheated_metals / reheated_sum : 0.0;
        route_feedback_to_reservoirs(p, centralgal, reheated_sum, ejected, Z_reheat, reheated_dust, galaxies, run_params);
    }
    add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, metals_leaving_disk);

    /* Step 5: H2 (set before SF by darksage_star_formation_rate) capped at the
     * hydrogen left in each annulus; HI is the rest unless the annulus column
     * is below the neutral threshold */
    double h2_sum = 0.0, hi_sum = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        const double hydrogen = HYDROGEN_MASS_FRAC * galaxies[p].DiscGas[i];
        if(galaxies[p].DiscH2[i] > hydrogen) galaxies[p].DiscH2[i] = (float)hydrogen;

        const double r_in = CODE_LENGTH_TO_PC(galaxies[p].DiscRadii[i], h);
        const double r_out = CODE_LENGTH_TO_PC(galaxies[p].DiscRadii[i+1], h);
        const double area_pc2 = M_PI * (r_out * r_out - r_in * r_in);
        const double sigma_gas = (area_pc2 > 0.0) ? CODE_MASS_TO_MSUN(galaxies[p].DiscGas[i], h) / area_pc2 : 0.0;
        galaxies[p].DiscHI[i] = (sigma_gas >= SIGMA_HI_CRIT) ? (float)(hydrogen - galaxies[p].DiscH2[i]) : 0.0f;

        h2_sum += galaxies[p].DiscH2[i];
        hi_sum += galaxies[p].DiscHI[i];
    }
    galaxies[p].H2gas = h2_sum;
    galaxies[p].H1gas = hi_sum;
}

/*
 * darksage_mirror_star_formation -- the annulus side of a bulk SAGE26 star-formation event
 * (DarkSAGEMode 1-2, and feedback-free bursts in every DarkSAGEMode).  gas_used of cold gas,
 * stars_locked of it locked into stars and the rest reheated, leaves the annuli in proportion
 * to weight; the stars join the stellar annuli where they formed
 * (darksage_combine_stellar_discs()) and DiscSFR records the rate, stars / dt with
 * stars = stars_locked / (1 - R).  The bulk has already booked the event; StellarMass and
 * ColdGas are not touched here.
 */
static void darksage_mirror_star_formation(const int p, const double gas_used, const double stars_locked,
                                           const double weight[N_BINS], const double dt,
                                           struct GALAXY *galaxies, const struct params *run_params)
{
    if(gas_used <= 0.0) return;
    float gas_before[N_BINS], metals_before[N_BINS];
    double used = gas_used, disc_gas = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        gas_before[i] = galaxies[p].DiscGas[i];
        metals_before[i] = galaxies[p].DiscGasMetals[i];
        disc_gas += gas_before[i];
    }
    /* the bulk used all its cold gas: so do the annuli (their sum and the float ColdGas differ by rounding) */
    if(galaxies[p].ColdGas <= 0.0f && disc_gas > used) used = disc_gas;
    double taken[N_BINS];
    darksage_remove_disc_gas(p, used, weight, taken, galaxies);

    const double f_stars = (stars_locked > 0.0) ? stars_locked / used : 0.0;
    if(f_stars <= 0.0) return;
    double new_stars[N_BINS], new_metals[N_BINS];
    for(int i = 0; i < N_BINS; i++) {
        new_stars[i] = f_stars * taken[i];
        new_metals[i] = (gas_before[i] > 0.0f) ? new_stars[i] * metals_before[i] / gas_before[i] : 0.0;
        if(dt > 0.0) galaxies[p].DiscSFR[i] += (float)(new_stars[i] / (1.0 - run_params->RecycleFraction) / dt);
    }
    darksage_combine_stellar_discs(p, new_stars, new_metals, galaxies, run_params);
}

/*
 * darksage_set_phases -- DarkSAGEMode 1-2: share SAGE26's H2gas and H1gas over the annuli.  H2
 * follows h2_shape (the prescription's per-annulus H2; NULL: none), HI the hydrogen each
 * annulus has left beyond its H2, zero where the annulus column is below SIGMA_HI_CRIT (as in
 * DarkSAGEMode 3).  No annulus holds more H2, or H2 + HI, than its hydrogen
 * (darksage_share_capped()); H2 falls back to the gas profile, and HI to the hydrogen left,
 * when its shape is empty.
 */
static void darksage_set_phases(const int p, const double h2_shape[N_BINS], struct GALAXY *galaxies,
                                const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    const float h = run_params->Hubble_h;
    double h2[N_BINS], hi[N_BINS], cap[N_BINS], h2_sum = 0.0;
    for(int i = 0; i < N_BINS; i++) {
        h2[i] = (h2_shape != NULL && h2_shape[i] > 0.0) ? h2_shape[i] : 0.0;
        h2_sum += h2[i];
        cap[i] = HYDROGEN_MASS_FRAC * g->DiscGas[i];
    }
    if(h2_sum <= 0.0) for(int i = 0; i < N_BINS; i++) h2[i] = g->DiscGas[i];
    /* no annulus holds more H2 than its hydrogen: the shape was set before this substep's star
     * formation took gas out of the annuli */
    darksage_share_capped(g->DiscH2, g->H2gas, h2, cap, g->DiscGas);
    for(int i = 0; i < N_BINS; i++) {
        const double r_in = CODE_LENGTH_TO_PC(g->DiscRadii[i], h), r_out = CODE_LENGTH_TO_PC(g->DiscRadii[i+1], h);
        const double area_pc2 = M_PI * (r_out * r_out - r_in * r_in);
        const double sigma_gas = (area_pc2 > 0.0) ? CODE_MASS_TO_MSUN(g->DiscGas[i], h) / area_pc2 : 0.0;
        cap[i] = (cap[i] > g->DiscH2[i]) ? cap[i] - g->DiscH2[i] : 0.0;
        hi[i] = (sigma_gas >= SIGMA_HI_CRIT) ? cap[i] : 0.0;
    }
    darksage_share_capped(g->DiscHI, g->H1gas, hi, cap, g->DiscGas);
}

/* Feedback-free bursts are shared over the annuli by DiscGas / t_dyn,i, each annulus's own
 * dynamical time t_dyn,i = r_i / v_circ,i = r_i^2 / j_i (v_circ = j / r from its j-bin) */
static void darksage_ffb_weights(const int p, double weight[N_BINS], const struct GALAXY *galaxies,
                                 const struct params *run_params)
{
    for(int i = 0; i < N_BINS; i++) {
        weight[i] = 0.0;
        const double r_mid = 0.5 * (galaxies[p].DiscRadii[i] + galaxies[p].DiscRadii[i+1]);
        const double j_mid = 0.5 * (run_params->DiscBinEdge[i] + run_params->DiscBinEdge[i+1]);
        if(r_mid > 0.0 && j_mid > 0.0 && galaxies[p].DiscGas[i] > 0.0f) weight[i] = galaxies[p].DiscGas[i] * j_mid / (r_mid * r_mid);
    }
}

/*
 * starformation_and_feedback_darksage -- DarkSAGEMode counterpart of the
 * quiescent SF path in starformation_and_feedback().
 *
 * The annuli are first tested for Toomre instability, then the
 * SFprescription / H2DepletionMode law is evaluated in each annulus
 * (darksage_star_formation_rate()) and the stars form there with SN feedback
 * (darksage_form_stars()).
 */
static void starformation_and_feedback_darksage(const int p, const int centralgal, const double time, const double dt,
                                                const int halonr, const int step,
                                                struct GALAXY *galaxies, const struct params *run_params)
{
    double sfr_bin[N_BINS], stars_bin[N_BINS];
    darksage_star_formation_rate(p, sfr_bin, galaxies, run_params);
    for(int i = 0; i < N_BINS; i++) stars_bin[i] = sfr_bin[i] * dt;

    darksage_form_stars(p, centralgal, stars_bin, dt, step, 0, galaxies, run_params);

    // SAGE26's disc instability, as in the bulk path; the annuli choose where it takes from
    if(run_params->DiskInstabilityOn) {
        check_disk_instability(p, centralgal, halonr, time, dt, step, galaxies, run_params);
    }
}

/*
 * Main star formation and feedback driver for one galaxy per substep.
 *
 * Selects the active SF prescription (run_params->SFprescription):
 *   0 = Croton+06 cold-gas threshold (Kauffmann 1996 Eq. 7)
 *   1 = Blitz & Rosolowsky 2006 (BR06) H2 fraction
 *   2 = Somerville+2025 density-modulated efficiency, cold gas
 *   3 = Somerville+2025 density-modulated efficiency + BR06 H2
 *   4 = Krumholz & Dekel 2012 (KD12)
 *   5 = Krumholz, McKee & Tumlinson 2009 (KMT09)
 *   6 = Krumholz 2013 (K13)
 *   7 = Gnedin & Draine 2014 (GD14), 2016 Erratum fit
 *   8 = Leroy et al. 2008 H2 fraction
 *
 * SN feedback uses FIRE (Muratov+2015) when FIREmodeOn=1, otherwise fixed
 * reheating epsilon. Ejected mass set by energy budget. Calls
 * update_from_star_formation() and update_from_feedback() to commit reservoir
 * changes, then checks disk instability and applies instantaneous metal
 * recycling (Krumholz & Dekel 2011 Eq. 22). If the galaxy is in FFB regime,
 * delegates to starformation_ffb() and returns immediately.
 */
void starformation_and_feedback(const int p, const int centralgal, const double time, const double dt, const int halonr, const int step,
                                struct GALAXY *galaxies, const struct params *run_params)
{
    XASSERT(step >= 0 && step < STEPS, -1,
            "Error: step = %d is out of bounds [0, %d)\n", step, STEPS);

    // DarkSAGEMode: precess the gas disc towards the stellar disc before star formation
    if(run_params->DarkSAGEMode >= 1) {
        darksage_precess_gas(p, dt, galaxies, run_params);
    }

    // ========================================================================
    // CHECK FOR FFB REGIME - EARLY EXIT IF FFB
    // ========================================================================
    if(run_params->EnhancedStarFormationOn >= 1 && galaxies[p].FFBRegime == 1) {
        // This is a Feedback-Free Burst halo
        // Use specialized FFB star formation (no feedback)
        starformation_ffb(p, centralgal, dt, step, galaxies, run_params);
        return;  // Exit early - FFB path complete
    }

    // DarkSAGEMode 3: the SF law is evaluated on each annulus; modes 1-2 run the bulk path below
    // and mirror it onto the annuli
    if(run_params->DarkSAGEMode == 3) {
        starformation_and_feedback_darksage(p, centralgal, time, dt, halonr, step, galaxies, run_params);
        return;
    }

    double stars, ejected_mass, metallicity;

    // DarkSAGEMode 1-2: the same law on each annulus gives the shape the bulk SFR and H2 are
    // shared by
    const int mirror = (run_params->DarkSAGEMode == 1 || run_params->DarkSAGEMode == 2);
    double sfr_shape[N_BINS], h2_shape[N_BINS];
    if(mirror) {
        darksage_annulus_rates(p, sfr_shape, h2_shape, galaxies, run_params);
    }

    // star formation recipes: one prescription, one function (see sfr_* above)
    double strdot = 0.0;
    switch(run_params->SFprescription) {
        case 0: strdot = sfr_croton06(p, galaxies, run_params); break;
        case 1: strdot = sfr_br06(p, galaxies, run_params); break;
        case 2: strdot = sfr_somerville25_coldgas(p, galaxies, run_params); break;
        case 3: strdot = sfr_somerville25_h2(p, galaxies, run_params); break;
        case 4: strdot = sfr_kd12(p, galaxies, run_params); break;
        case 5: strdot = sfr_kmt09(p, galaxies, run_params); break;
        case 6: strdot = sfr_k13(p, galaxies, run_params); break;
        case 7: strdot = sfr_gd14(p, galaxies, run_params); break;
        case 8: strdot = sfr_leroy08(p, galaxies, run_params); break;
        default:
            fprintf(stderr, "No star formation prescription selected!\n");
            ABORT(0);
    }

    // H2DepletionMode > 0: the prescription above sets H2gas; a molecular depletion time replaces
    // its t_dyn-based law
    if(FG_TDEP(run_params)) {
        strdot = sfr_fixing_gas_tdep(p, galaxies, run_params);
    }

    // Calculate HI (atomic hydrogen) as the remainder of hydrogen after H2.
    // Total hydrogen = ColdGas * HYDROGEN_MASS_FRAC (0.74). The ionisation cut
    // (see ionized_gas_fraction) applies to the *atomic remainder* only -- H2 is
    // central and shielded -- so the molecular and ionised claims can no longer
    // overdraw the hydrogen budget and HI is non-negative by construction. Only
    // HI is debited; SF/ColdGas are untouched.
    galaxies[p].H1gas = neutral_atomic_hydrogen(&galaxies[p], run_params);

    stars = strdot * dt;
    if(stars < 0.0) {
        stars = 0.0;
    }

    double reheated_mass;
    compute_sn_feedback(p, &stars, &reheated_mass, &ejected_mass, galaxies, run_params);


    // update the star formation rate
    galaxies[p].SfrDisk[step] += stars / dt;
    // Accumulate (+=) per substep bin, as the merger burst does for the bulge,
    // so SfrDiskZ is the gas-weighted metallicity of all samples in the bin.
    galaxies[p].SfrDiskColdGas[step] += galaxies[p].ColdGas;
    galaxies[p].SfrDiskColdGasMetals[step] += galaxies[p].MetalsColdGas;

    // update for star formation
    metallicity = get_metallicity(galaxies[p].ColdGas, galaxies[p].MetalsColdGas);
    const double locked_dust = update_from_star_formation(p, stars, metallicity, galaxies, run_params);

    // Track star formation history - accumulate stellar mass formed at this snapshot
    // Note: RecycleFraction * stars is instantly recycled, so actual stellar mass added is (1 - RecycleFraction) * stars
    if(run_params->SaveFullSFH) {
        const int snapnum = galaxies[p].SnapNum;
        if(snapnum >= 0 && snapnum < run_params->SimMaxSnaps) {
            galaxies[p].SFHMassDisk[snapnum] += (1.0 - run_params->RecycleFraction) * stars;
            if(run_params->SaveFullMH) {
                galaxies[p].MHMetalsDisk[snapnum] += metallicity * (1.0 - run_params->RecycleFraction) * stars + locked_dust;
            }
        }
    }

    // recompute the metallicity of the cold phase
    metallicity = get_metallicity(galaxies[p].ColdGas, galaxies[p].MetalsColdGas);

    // Safety check: ensure reheated_mass doesn't exceed remaining ColdGas (floating-point precision)
    if(reheated_mass > galaxies[p].ColdGas) {
        reheated_mass = galaxies[p].ColdGas;
        // clamp_count_reheat_coldgas++;
    }

    // update from SN feedback
    update_from_feedback(p, centralgal, reheated_mass, ejected_mass, metallicity, galaxies, run_params);

    // DarkSAGEMode 1-2: the gas the bulk used and the stars it formed, in the annuli (from the masses
    // booked above, not the change in the float ColdGas, which misses events below its precision)
    if(mirror) {
        darksage_mirror_star_formation(p, (1.0 - run_params->RecycleFraction) * stars + ((run_params->SupernovaRecipeOn == 1) ? reheated_mass : 0.0),
                                       (1.0 - run_params->RecycleFraction) * stars,
                                       sfr_shape, dt, galaxies, run_params);
    }

    // Check for disk instability.  This runs before this substep's metal
    // yield is added to the cold gas below, so an instability burst sees the
    // pre-yield gas metallicity.  The order is deliberate.
    if(run_params->DiskInstabilityOn) {
        check_disk_instability(p, centralgal, halonr, time, dt, step, galaxies, run_params);
    }

    // formation of new metals - instantaneous recycling approximation - only SNII
    if(galaxies[p].ColdGas > 1.0e-8) {
        const double FracZleaveDiskVal = run_params->FracZleaveDisk * exp(-1.0 * galaxies[centralgal].Mvir / KD11_METAL_HALO_MASS);  /* Krumholz & Dekel 2011 Eq. 22 */
        
        // Metals that stay in disk (same for all regimes)
        galaxies[p].MetalsColdGas += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        galaxies[p].DustMetalsStep += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        if(mirror) {
            darksage_add_disc_metals(p, sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars, sfr_shape, galaxies);
        }
        
        // Metals that leave disk - regime dependent
        const double metals_leaving_disk = sage26_yield(run_params) * FracZleaveDiskVal * stars;
        
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, metals_leaving_disk);
        
    } else {
        // All metals leave disk when ColdGas is very low - regime dependent
        const double all_metals = sage26_yield(run_params) * stars;
        
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, all_metals);
    }

    if(mirror) {
        darksage_sync_disc_metals(p, galaxies, run_params);
        darksage_set_phases(p, sf_prescription_tracks_h2(run_params->SFprescription) ? h2_shape : NULL, galaxies, run_params);
    }
}

/*
 * Apply a star formation event: update cold gas, metals, and stellar mass.
 *
 * Removes (1 - RecycleFraction) * stars from ColdGas (the rest is recycled
 * immediately), increments StellarMass, and tracks metals consistently.
 * Called for each SF event within starformation_and_feedback().
 */
double update_from_star_formation(const int p, const double stars, const double metallicity, struct GALAXY *galaxies, const struct params *run_params)
{
    const double RecycleFraction = run_params->RecycleFraction;
    // DustySAGEMode: the stars lock up their gas's dust.  In mode 2 the dust is not in MetalsColdGas,
    // so it joins the stellar metals here (Dusty-SAGE update_from_star_formation()); the caller
    // adds it where the stars go and to the metal histories
    double locked_dust = dust_move(&galaxies[p].ColdDust, galaxies[p].ColdGas, (1 - RecycleFraction) * stars, NULL);
    galaxies[p].DustStarsStep += stars;
    if(run_params->DustySAGEMode == 2) galaxies[p].MetalsStellarMass += locked_dust;
    else locked_dust = 0.0;
    // update gas and metals from star formation
    galaxies[p].ColdGas -= (1 - RecycleFraction) * stars;
    galaxies[p].MetalsColdGas -= metallicity * (1 - RecycleFraction) * stars;
    galaxies[p].StellarMass += (1 - RecycleFraction) * stars;
    galaxies[p].MetalsStellarMass += metallicity * (1 - RecycleFraction) * stars;

    // H2gas and H1gas were computed before SF depleted ColdGas; clamp so they
    // remain consistent with the remaining cold gas.  This runs for every
    // prescription: 0 (Croton) and 2 (Somerville, no H2) leave H2gas at 0 but
    // still set H1gas from the pre-SF cold gas, so H1gas needs the clamp too.
    clamp_phases_to_hydrogen(&galaxies[p]);

    return locked_dust;
}

/*
 * route_feedback_to_reservoirs -- deposit SN-reheated cold gas and eject hot
 * gas (SupernovaRecipeOn == 1).
 *
 * The caller has already removed reheated_mass (at metallicity) from the cold
 * disc.  Routing by reservoir:
 *   CGM regime (CGMrecipeOn) : Cold --> CGMgas --> EjectedMass
 *   hot regime / no CGM      : Cold --> HotGas --> EjectedMass
 * ejected_mass is capped at the reservoir it leaves.  Adds reheated_mass to
 * galaxies[p].OutflowRate.  DustySAGEMode: reheated_dust (already taken from the cold dust)
 * goes with the reheated gas, and the ejected gas takes its reservoir's dust-to-gas share.
 */
static void route_feedback_to_reservoirs(const int p, const int centralgal, const double reheated_mass,
                                         double ejected_mass, const double metallicity, const double reheated_dust,
                                         struct GALAXY *galaxies, const struct params *run_params)
{
    if(run_params->CGMrecipeOn == 1) {
        if(galaxies[centralgal].Regime == 0) {
            // CGM-regime: Cold --> CGM --> Ejected

            // Add reheated gas to CGM
            galaxies[centralgal].CGMgas += reheated_mass;
            galaxies[centralgal].MetalsCGMgas += metallicity * reheated_mass;
            galaxies[centralgal].CGMDust += reheated_dust;

            // Check if ejection is possible from CGM
            if(ejected_mass > galaxies[centralgal].CGMgas) {
                ejected_mass = galaxies[centralgal].CGMgas;
            }
            const double metallicityCGM = get_metallicity(galaxies[centralgal].CGMgas, galaxies[centralgal].MetalsCGMgas);

            double metalsCGM_to_eject = metallicityCGM * ejected_mass;
            if(metalsCGM_to_eject > galaxies[centralgal].MetalsCGMgas) {
                metalsCGM_to_eject = galaxies[centralgal].MetalsCGMgas;
            }

            // Eject from CGM to EjectedMass
            dust_move(&galaxies[centralgal].CGMDust, galaxies[centralgal].CGMgas, ejected_mass, &galaxies[centralgal].EjectedDust);
            galaxies[centralgal].CGMgas -= ejected_mass;
            galaxies[centralgal].MetalsCGMgas -= metalsCGM_to_eject;
            galaxies[centralgal].EjectedMass += ejected_mass;
            galaxies[centralgal].MetalsEjectedMass += metalsCGM_to_eject;

        } else {
            // Hot-ICM-regime: Cold --> HotGas --> Ejected

            // Add reheated gas to HotGas
            galaxies[centralgal].HotGas += reheated_mass;
            galaxies[centralgal].MetalsHotGas += metallicity * reheated_mass;
            galaxies[centralgal].HotDust += reheated_dust;

            // Check if ejection is possible from HotGas
            if(ejected_mass > galaxies[centralgal].HotGas) {
                ejected_mass = galaxies[centralgal].HotGas;
            }
            const double metallicityHot = get_metallicity(galaxies[centralgal].HotGas, galaxies[centralgal].MetalsHotGas);

            double metalsHot_to_eject = metallicityHot * ejected_mass;
            if(metalsHot_to_eject > galaxies[centralgal].MetalsHotGas) {
                metalsHot_to_eject = galaxies[centralgal].MetalsHotGas;
            }

            // Eject from HotGas to EjectedMass
            dust_move(&galaxies[centralgal].HotDust, galaxies[centralgal].HotGas, ejected_mass, &galaxies[centralgal].EjectedDust);
            galaxies[centralgal].HotGas -= ejected_mass;
            galaxies[centralgal].MetalsHotGas -= metalsHot_to_eject;
            galaxies[centralgal].EjectedMass += ejected_mass;
            galaxies[centralgal].MetalsEjectedMass += metalsHot_to_eject;
        }
    } else {
        // Original SAGE behavior: Cold --> HotGas --> Ejected

        // Add reheated gas to HotGas
        galaxies[centralgal].HotGas += reheated_mass;
        galaxies[centralgal].MetalsHotGas += metallicity * reheated_mass;
        galaxies[centralgal].HotDust += reheated_dust;

        // Check if ejection is possible from HotGas
        if(ejected_mass > galaxies[centralgal].HotGas) {
            ejected_mass = galaxies[centralgal].HotGas;
        }
        const double metallicityHot = get_metallicity(galaxies[centralgal].HotGas, galaxies[centralgal].MetalsHotGas);

        double metalsHot_to_eject = metallicityHot * ejected_mass;
        if(metalsHot_to_eject > galaxies[centralgal].MetalsHotGas) {
            metalsHot_to_eject = galaxies[centralgal].MetalsHotGas;
        }

        // Eject from HotGas to EjectedMass
        dust_move(&galaxies[centralgal].HotDust, galaxies[centralgal].HotGas, ejected_mass, &galaxies[centralgal].EjectedDust);
        galaxies[centralgal].HotGas -= ejected_mass;
        galaxies[centralgal].MetalsHotGas -= metalsHot_to_eject;
        galaxies[centralgal].EjectedMass += ejected_mass;
        galaxies[centralgal].MetalsEjectedMass += metalsHot_to_eject;
    }

    galaxies[p].OutflowRate += reheated_mass;
}

// ============================================================================
/*
 * Apply supernova feedback: reheat cold gas and eject hot gas.
 *
 * Transfers reheated_mass from ColdGas to HotGas (tracking metals), and
 * ejects ejected_mass from HotGas to EjectedMass. Handles routing to CGMgas
 * when CGMrecipeOn is active. Both quantities may be zero for quiescent steps.
 */
void update_from_feedback(const int p, const int centralgal, double reheated_mass, double ejected_mass, const double metallicity,
                          struct GALAXY *galaxies, const struct params *run_params)
{
    // Safety: Clamp reheated_mass to available ColdGas to handle floating-point precision errors
    // This can occur when dealing with very small masses (e.g., 1e-44) where rounding errors
    // cause reheated_mass to slightly exceed ColdGas after star formation has consumed gas

    if(reheated_mass > galaxies[p].ColdGas) {
        reheated_mass = galaxies[p].ColdGas;
        // clamp_count_reheat_coldgas++;
    }

    XASSERT(reheated_mass >= 0.0, -1,
            "Error: For galaxy = %d (halonr = %d, centralgal = %d) with MostBoundID = %lld, the reheated mass = %g should be >=0.0",
            p, galaxies[p].HaloNr, centralgal, galaxies[p].MostBoundID, reheated_mass);
    XASSERT(reheated_mass <= galaxies[p].ColdGas, -1,
            "Error: Reheated mass = %g should be <= the coldgas mass of the galaxy = %g",
            reheated_mass, galaxies[p].ColdGas);

    if(run_params->SupernovaRecipeOn == 1) {
        // Remove reheated mass from cold gas (same for all regimes).  When the
        // reheating takes all the remaining cold gas, all of its metals go with
        // it: metallicity * reheated_mass would leave a round-off residue of
        // either sign in an empty reservoir, so the metals moved are set to
        // MetalsColdGas and the reheated gas carries their metallicity.
        const double reheated_dust = dust_move(&galaxies[p].ColdDust, galaxies[p].ColdGas, reheated_mass, NULL);
        double reheated_metallicity = metallicity;
        if(reheated_mass > 0.0 && reheated_mass >= galaxies[p].ColdGas) {
            reheated_metallicity = galaxies[p].MetalsColdGas / reheated_mass;
            galaxies[p].ColdGas = 0.0;
            galaxies[p].MetalsColdGas = 0.0;
        } else {
            galaxies[p].ColdGas -= reheated_mass;
            galaxies[p].MetalsColdGas -= metallicity * reheated_mass;
        }
        clamp_phases_to_hydrogen(&galaxies[p]);  /* all prescriptions; see update_from_star_formation */

        route_feedback_to_reservoirs(p, centralgal, reheated_mass, ejected_mass, reheated_metallicity, reheated_dust, galaxies, run_params);
    }
}

// ============================================================================
/*
 * Feedback-free burst (FFB) star formation (Li et al. 2024).
 *
 * Triggered when EnhancedStarFormationOn > 0 and FFBRegime==1. Computes a burst
 * SFR from cold gas (or H2 for modes 6/7) and runs standard SN feedback,
 * updating StellarMass, SFR history, and cold gas per substep. Metal
 * production and CGM/HotGas routing follow the main SF path.
 */
void starformation_ffb(const int p, const int centralgal, const double dt, const int step,
                       struct GALAXY *galaxies, const struct params *run_params)
{
    // ========================================================================
    // FEEDBACK-FREE BURST (FFB) STAR FORMATION
    // Implementation of Li et al. 2024 - Equation (4) (modified to be Kauffmann-like)
    // ========================================================================

    double reff, tdyn, strdot, stars, metallicity;

    // Calculate dynamical time
    reff = SF_DISK_RADIUS_FRAC * galaxies[p].DiskScaleRadius;
    tdyn = (reff > 0.0 && galaxies[p].Vvir > 0.0) ? reff / galaxies[p].Vvir : 0.0;

    // ========================================================================
    // FFB bursts form stars straight out of ColdGas and leave H2gas = 0.
    // H1 is derived immediately after.
    // ========================================================================
    galaxies[p].H2gas = 0.0;

    // HI = atomic remainder after H2, with the ionisation cut applied to the
    // remainder only -- matching the non-FFB path.
    {
        double atomicH = galaxies[p].ColdGas * HYDROGEN_MASS_FRAC - galaxies[p].H2gas;
        if(atomicH < 0.0) { atomicH = 0.0;}  // float-rounding guard only
        const double f_ion = ionized_gas_fraction(galaxies[p].ColdGas,
                                                  atomic_disk_radius(galaxies[p].DiskScaleRadius),
                                                  run_params->Hubble_h, SIGMA_HI_CRIT);
        atomicH *= (1.0 - f_ion);
        galaxies[p].H1gas = atomicH;
    }

    // ========================================================================
    // SELECT GAS RESERVOIR FOR FFB STAR FORMATION
    // ========================================================================
    const double gas_for_sf = galaxies[p].ColdGas;

    // ========================================================================
    // COMPUTE STAR FORMATION RATE
    // SFR = epsilon_FFB * M_gas / t_dyn  (no critical density threshold in FFB)
    // ========================================================================
    if(isnan(galaxies[p].ColdGas) || isinf(galaxies[p].ColdGas) ||
       isnan(galaxies[p].Vvir)    || isinf(galaxies[p].Vvir)    ||
       isnan(reff) || isinf(reff) || isnan(tdyn) || isinf(tdyn)) {
        stars = 0.0;
    } else if(tdyn > 0.0 && gas_for_sf > 0.0) {
        const double epsilon_ffb = run_params->EnhancedSFEfficiency;
        strdot = epsilon_ffb * gas_for_sf / tdyn;

        if(isnan(strdot) || isinf(strdot) || strdot < 0.0) {
            stars = 0.0;
        } else {
            stars = strdot * dt;
            if(stars > galaxies[p].ColdGas) stars = galaxies[p].ColdGas;
            if(isnan(stars) || isinf(stars) || stars < 0.0) stars = 0.0;
        }
    } else {
        stars = 0.0;
    }

    // ========================================================================
    // SUPERNOVA FEEDBACK MASSES
    // Computed before the burst is booked so that the stars booked below, the
    // SN masses and the metal yield all refer to the same burst.  Unlike the
    // main path the stars are not rescaled against the reheated mass.
    // ========================================================================
    double reheated_mass = 0.0;
    double ejected_mass  = 0.0;
    compute_sn_feedback_ffb(p, &stars, &reheated_mass, &ejected_mass, galaxies, run_params);

    // ========================================================================
    // SFR TRACKING AND STAR FORMATION UPDATE
    // ========================================================================
    galaxies[p].SfrDisk[step] += stars / dt;
    galaxies[p].SfrDiskColdGas[step]       += galaxies[p].ColdGas;        /* accumulate, as the main path */
    galaxies[p].SfrDiskColdGasMetals[step] += galaxies[p].MetalsColdGas;

    metallicity = get_metallicity(galaxies[p].ColdGas, galaxies[p].MetalsColdGas);
    const double locked_dust = update_from_star_formation(p, stars, metallicity, galaxies, run_params);

    if(run_params->SaveFullSFH) {
        const int snapnum = galaxies[p].SnapNum;
        if(snapnum >= 0 && snapnum < run_params->SimMaxSnaps) {
            galaxies[p].SFHMassDisk[snapnum] += (1.0 - run_params->RecycleFraction) * stars;
            if(run_params->SaveFullMH) {
                galaxies[p].MHMetalsDisk[snapnum] += metallicity * (1.0 - run_params->RecycleFraction) * stars + locked_dust;
            }
        }
    }

    // DarkSAGEMode (every mode): the burst total is SAGE26's, resolved over the annuli by their
    // local dynamical times
    double ffb_weight[N_BINS];
    if(run_params->DarkSAGEMode >= 1) {
        darksage_ffb_weights(p, ffb_weight, galaxies, run_params);
    }

    // ========================================================================
    // SUPERNOVA FEEDBACK
    // ========================================================================
    metallicity = get_metallicity(galaxies[p].ColdGas, galaxies[p].MetalsColdGas);

    // Clamp the reheated mass to the available cold gas
    if(reheated_mass > galaxies[p].ColdGas) { reheated_mass = galaxies[p].ColdGas; }

    update_from_feedback(p, centralgal, reheated_mass, ejected_mass, metallicity, galaxies, run_params);

    if(run_params->DarkSAGEMode >= 1) {
        darksage_mirror_star_formation(p, (1.0 - run_params->RecycleFraction) * stars + ((run_params->SupernovaRecipeOn == 1) ? reheated_mass : 0.0),
                                       (1.0 - run_params->RecycleFraction) * stars,
                                       ffb_weight, dt, galaxies, run_params);
    }

    // ========================================================================
    // METAL PRODUCTION (instantaneous recycling approximation - SNII only)
    // ========================================================================
    if(galaxies[p].ColdGas > 1.0e-8) {
        const double FracZleaveDiskVal = run_params->FracZleaveDisk
                                         * exp(-1.0 * galaxies[centralgal].Mvir / KD11_METAL_HALO_MASS);
        galaxies[p].MetalsColdGas += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        galaxies[p].DustMetalsStep += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        if(run_params->DarkSAGEMode >= 1) {
            darksage_add_disc_metals(p, sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars, ffb_weight, galaxies);
        }

        const double metals_leaving_disk = sage26_yield(run_params) * FracZleaveDiskVal * stars;
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, metals_leaving_disk);
    } else {
        const double all_metals = sage26_yield(run_params) * stars;
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, all_metals);
    }

    if(run_params->DarkSAGEMode >= 1) {
        darksage_sync_disc_metals(p, galaxies, run_params);
        darksage_set_phases(p, NULL, galaxies, run_params);
    }

    // ========================================================================
    // NO DISK INSTABILITY CHECK -- rapid SF stabilizes the disk
    // ========================================================================
}