/*
 * model_mergers.c -- galaxy merger physics.
 *
 * Implements the full merger pipeline: dynamical friction timescale
 * (estimate_merging_time), remnant bulge-radius calculation
 * (calculate_merger_remnant_radius, file-private), merger classification
 * and mass redistribution (deal_with_galaxy_merger), AGN accretion modes
 * (grow_black_hole, quasar_mode_wind), galaxy addition (add_galaxies_together,
 * make_bulge_from_burst), the collisional starburst recipe for both mergers
 * and disk instabilities (collisional_starburst_recipe), and satellite
 * disruption into the ICS (disrupt_satellite_to_ICS).
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "core_allvars.h"

#include "model_mergers.h"
#include "model_misc.h"

#include "model_starformation_and_feedback.h"
#include "model_disk_instability.h"
#include "model_darksage_instability.h"
#include "model_darksage_sf.h"
#include "model_darksage_disc.h"
#include "model_darksage_mergers.h"
#include "model_halo_properties.h"

/* -------------------------------------------------------------------------
 * File-scope empirical constants (lifted per STYLE_C.md SS8).
 * -------------------------------------------------------------------------*/

/* Exponential disk half-mass radius factor: r_half = DISK_HALF_MASS_FRAC * r_s.
 * Exact result from integration of Sigma(r) = Sigma_0 exp(-r/r_s). */
static const double DISK_HALF_MASS_FRAC = 1.68;

/* Covington et al. (2011) radiative loss coefficient for gas-rich mergers.
 * Scales the energy radiated by the gas component during the merger. */
static const double COVINGTON11_C_RAD = 2.75;

/* Kauffmann & Haehnelt (2000) BH-growth velocity scale: cold-gas accretion rate
 * falls off as 1 / (1 + (BH_GROWTH_V_KMS / Vvir)^2). */
static const double BH_GROWTH_V_KMS = 280.0;  /* km/s */

/* Somerville et al. (2001) starburst burst fraction for disk instabilities:
 * eburst = STARBURST_FRAC_COEFF * mass_ratio^STARBURST_MASS_POWER.
 * Merger mode uses eburst = mass_ratio directly. */
static const double STARBURST_FRAC_COEFF = 0.56;
static const double STARBURST_MASS_POWER = 0.7;

/* FIRE (Muratov et al. 2015) critical velocity separating the two power-law
 * slopes of the wind loading factor.  Same value as in
 * model_starformation_and_feedback.c. */
static const double FIRE_V_CRIT_KMS = 60.0;  /* km/s */

/* FIRE (Muratov et al. 2015) redshift scaling of the wind loading factor,
 * eta ~ (1+z)^alpha.  Same value as in model_starformation_and_feedback.c. */
static const double FIRE_REDSHIFT_EXPONENT = 1.25;

/* Krumholz & Dekel (2011) characteristic halo mass for metal enrichment scaling:
 * FracZleaveDisk ~ exp(-Mvir / KD11_METAL_HALO_MASS) in code units (10^10 Msun/h).
 * Same constant used in model_starformation_and_feedback.c. */
static const double KD11_METAL_HALO_MASS = 30.0;  /* 10^10 Msun/h */

/* Solar metallicity (Grevesse & Sauval 1998): used in KMT09 Z' normalisation.
 * Z' = metallicity / Z_SOLAR_GD14.
 * Also the canonical definition in model_misc.c (calculate_H2_fraction_GD14). */
static const double Z_SOLAR_GD14 = 0.02;

/* File-private forward declaration */
static double calculate_merger_remnant_radius(const struct GALAXY *g1, const struct GALAXY *g2);

/*
 * estimate_merging_time -- compute the dynamical friction merger timescale
 * for a satellite entering mother_halo.
 *
 * Uses the Binney & Tremaine (1987) dynamical friction formula scaled by
 * run_params->MergerTimeFactor (default 2.0, the published value).
 *
 * This timescale decides more than when a satellite merges.  When a satellite's
 * subhalo is lost from the tree, core_build_model.c sends its stars to the ICS
 * if the clock is still running (MergTime > 0) and onto the central if it has
 * expired -- so MergerTimeFactor sets the split of accreted stellar mass between
 * the intracluster component and the BCG.  Returns the merger time in code units
 * (Myr/h).
 */
double estimate_merging_time(const int sat_halo, const int mother_halo, const int ngal, struct halo_data *halos, struct GALAXY *galaxies, const struct params *run_params)
{
    double mergtime;
    const int MinNumPartSatHalo = 10;

    if(sat_halo == mother_halo) {
        fprintf(stderr, "Error: \t\tSnapNum, Type, IDs, sat radius:\t%i\t%i\t%i\t%i\t--- sat/cent have the same ID\n",
               galaxies[ngal].SnapNum, galaxies[ngal].Type, sat_halo, mother_halo);
        return -1.0;
    }

    const double coulomb = log1p(halos[mother_halo].Len / ((double) halos[sat_halo].Len) );//MS: 12/9/2019. As pointed out by codacy -> log1p(x) is better than log(1 + x)

    const double SatelliteMass = get_virial_mass(sat_halo, halos, run_params) + galaxies[ngal].StellarMass + galaxies[ngal].ColdGas;
    const double SatelliteRadius = get_virial_radius(mother_halo, halos, run_params);

    if(SatelliteMass > 0.0 && coulomb > 0.0 && halos[sat_halo].Len >= MinNumPartSatHalo) {
        mergtime = run_params->MergerTimeFactor *
            1.17 * SatelliteRadius * SatelliteRadius * get_virial_velocity(mother_halo, halos, run_params) / (coulomb * run_params->G * SatelliteMass);
    } else {
        mergtime = -1.0;
    }

    if (mergtime >= 999.0)
    {
        mergtime = 998.0;
        // implementing time ceiling since some objects have merge times longer than universe age when using
        // TNG50 merger trees because of lower simulation particle mass 
    }

    return mergtime;

}

// ============================================================================
// Determine the radius of merger remnant
// ============================================================================

/*
 * calculate_merger_remnant_radius -- compute the virial radius of the merger
 * remnant bulge using energy conservation.
 *
 * Applies the binding energy formula: R_rem = (M1+M2)^2 / (M1/R1 + M2/R2 +
 * 0.5*(M1+M2)^2/(M1*R1+M2*R2)) where M, R are baryonic mass and half-mass
 * radius for each progenitor.
 */
static double calculate_merger_remnant_radius(const struct GALAXY *g1, const struct GALAXY *g2)
{
    // 1. Calculate Total Baryonic Mass (Stars + Gas) for both progenitors
    double M1 = g1->StellarMass + g1->ColdGas;
    double M2 = g2->StellarMass + g2->ColdGas;
    double M_tot = M1 + M2;

    if (M_tot <= 0.0) return 0.0;

    // 2. Calculate Half-Mass Radius for both progenitors
    // For Discs: R_half ~ 1.68 * R_scale (Exponential profile)
    // For Bulges: We assume the stored radius is the half-mass radius
    
    // Progenitor 1 (Central)
    double R1_disk_half = DISK_HALF_MASS_FRAC * g1->DiskScaleRadius;
    double R1_bulge_half = g1->BulgeRadius;
    double R1;

    if (g1->StellarMass + g1->ColdGas > 0) {
        // Mass-weighted average radius of the whole galaxy
        // Note: For pure discs, BulgeMass is 0, so this works naturally
        double M1_disk = g1->ColdGas + (g1->StellarMass - g1->BulgeMass);
        double M1_bulge = g1->BulgeMass;
        R1 = (M1_disk * R1_disk_half + M1_bulge * R1_bulge_half) / M1;
    } else {
        R1 = 0.0;
    }

    // Progenitor 2 (Satellite)
    double R2_disk_half = DISK_HALF_MASS_FRAC * g2->DiskScaleRadius;
    double R2_bulge_half = g2->BulgeRadius;
    double R2;

    if (g2->StellarMass + g2->ColdGas > 0) {
        double M2_disk = g2->ColdGas + (g2->StellarMass - g2->BulgeMass);
        double M2_bulge = g2->BulgeMass;
        R2 = (M2_disk * R2_disk_half + M2_bulge * R2_bulge_half) / M2;
    } else {
        R2 = 0.0;
    }

    // Safeguard against zero radius (e.g., pure gas cloud with no set radius yet)
    if (R1 <= 0.0) R1 = R2; 
    if (R2 <= 0.0) R2 = R1;
    if (R1 <= 0.0) return 0.0; // Both zero

    // 3. Calculate Energy Terms (ignoring G, as it cancels out)
    // We use "Potential" units: P = M^2 / R
    
    // E_initial (Eq 21): Self-binding energy of progenitors
    double E_init = (M1 * M1) / R1 + (M2 * M2) / R2;

    // E_orbital (Eq 22): Interaction energy at merger
    // Approximated as circular orbit energy at separation R1 + R2
    double E_orb = (M1 * M2) / (R1 + R2);

    // E_rad (Eq 23): Radiative losses due to gas
    // C_rad from Covington et al. (2011), calibrated to hydrodynamic simulations
    double C_rad = COVINGTON11_C_RAD;
    double f_gas = (g1->ColdGas + g2->ColdGas) / M_tot;
    double E_rad = C_rad * E_init * f_gas;

    // 4. Total Final Energy (Eq 20)
    // E_final = E_init + E_orb + E_rad
    double E_final = E_init + E_orb + E_rad;

    // High gas fractions can make E_rad dominant; fall back to mass-weighted average
    if(E_final <= 0.0) {
        // Fallback: use mass-weighted average of progenitor radii
        return (M1 * R1 + M2 * R2) / M_tot;
    }

    // 5. Final Radius (Eq 17 rearranged)
    // R_final = M_tot^2 / E_final
    double R_final = (M_tot * M_tot) / E_final;

    return R_final;
}

// ============================================================================
// Actually merge the galaxies and apply the starburst recipe
// This is called from both mergers and disk instabilities, but the merger case is more complex
// ============================================================================

/*
 * deal_with_galaxy_merger -- process one galaxy merger event.
 *
 * Classifies the event as major (mass_ratio > MajorMergerFraction) or minor,
 * calls collisional_starburst_recipe(), updates bulge mass and merger-origin
 * bulge radius, merges stellar/gas reservoirs via add_galaxies_together(), and
 * disrupts the satellite.  AGN growth is triggered on both major and minor
 * mergers via grow_black_hole().
 */
void deal_with_galaxy_merger(const int p, const int merger_centralgal, const int centralgal,
                             const double time, const double dt, const int halonr, const int step,
                             struct GALAXY *galaxies, const struct params *run_params)
{
    double mi, ma, mass_ratio;

    // calculate mass ratio of merging galaxies
    if(galaxies[p].StellarMass + galaxies[p].ColdGas < galaxies[merger_centralgal].StellarMass + galaxies[merger_centralgal].ColdGas) {
        mi = galaxies[p].StellarMass + galaxies[p].ColdGas;
        ma = galaxies[merger_centralgal].StellarMass + galaxies[merger_centralgal].ColdGas;
    } else {
        mi = galaxies[merger_centralgal].StellarMass + galaxies[merger_centralgal].ColdGas;
        ma = galaxies[p].StellarMass + galaxies[p].ColdGas;
    }

    if(ma > 0) {
        mass_ratio = mi / ma;
    } else if(mi > 0) {
        mass_ratio = 1.0;
    } else {
        mass_ratio = 0.0;
    }

    // Determine Central Morphology BEFORE adding satellite
    // This determines where burst stars will go
    double central_disk_mass = galaxies[merger_centralgal].StellarMass - galaxies[merger_centralgal].BulgeMass;
    int is_disk_dominated = (central_disk_mass > 0.5 * galaxies[merger_centralgal].StellarMass);
    
    // Save disc radius BEFORE merger for instability bulge radius update
    const double old_disk_radius = galaxies[merger_centralgal].DiskScaleRadius;

    // Merger remnant radius via energy conservation, from the two progenitors as
    // they were before the merger.  It must be evaluated here: afterwards the
    // central already holds the satellite's mass while the satellite's own fields
    // are not cleared, so the satellite would be counted twice.  The burst stars
    // need no separate term, since they come out of ColdGas already in M = M* + Mcold.
    const double new_merger_radius = calculate_merger_remnant_radius(&galaxies[merger_centralgal], &galaxies[p]);

    add_galaxies_together(merger_centralgal, p, galaxies, run_params);
    if(run_params->DarkSAGEMode >= 1) {
        darksage_set_disk_scale_radius(merger_centralgal, galaxies, run_params);
    }

    // grow black hole through accretion from cold disk during mergers
    if(run_params->AGNrecipeOn) {
        grow_black_hole(merger_centralgal, mass_ratio, time, galaxies, run_params);
    }

    // Determine which bulge component will receive burst stars
    // This must be decided BEFORE the starburst
    int burst_to_merger_bulge = 0;  // 0 = instability, 1 = merger
    
    if(mass_ratio > run_params->ThreshMajorMerger) {
        // Major merger: all stars go to merger-driven bulge
        burst_to_merger_bulge = 1;
    } else {
        // Minor merger: depends on morphology
        if(is_disk_dominated) {
            // Disc-dominated: burst goes to instability bulge
            burst_to_merger_bulge = 0;
        } else {
            // Spheroid-dominated: burst goes to merger bulge
            burst_to_merger_bulge = 1;
        }
    }

    // starburst recipe - now tracks which bulge component receives the stars
    collisional_starburst_recipe(mass_ratio, merger_centralgal, centralgal, time, dt, halonr,
                                 0, step, burst_to_merger_bulge, old_disk_radius,
                                 galaxies, run_params);

    // Sync the central's BulgeRadius after add_galaxies_together + starburst have
    // modified bulge mass.
    get_bulge_radius(merger_centralgal, galaxies, run_params);

    if(mass_ratio > run_params->ThreshMajorMerger) {
        // CASE 1: MAJOR MERGER (Section 5.2.3)
        // Destroys disc, creates pure merger-driven bulge
        move_disk_sfh_to_bulge(merger_centralgal, 1.0, galaxies, run_params);
        make_bulge_from_burst(merger_centralgal, galaxies);
        
        // Apply the Energy Conservation Radius; then call get_bulge_radius so
        // the Shen fallsafe fires immediately if new_merger_radius == 0 (edge
        // case: both progenitors were orphan satellites with DiskScaleRadius==0).
        galaxies[merger_centralgal].MergerBulgeRadius = new_merger_radius;
        get_bulge_radius(merger_centralgal, galaxies, run_params);

        galaxies[merger_centralgal].TimeOfLastMajorMerger = time;
        galaxies[p].mergeType = 2; 

    } else {
        // CASE 2: MINOR MERGER
        galaxies[p].mergeType = 1;
        galaxies[merger_centralgal].TimeOfLastMinorMerger = time;

        if (is_disk_dominated) {
            // Minor merger on DISC (Section 5.2.1)
            // InstabilityBulgeRadius is updated inside update_instability_bulge_radius.
            // We still call get_bulge_radius here to recompute BulgeRadius and to run
            // the Shen failsafe for MergerBulgeRadius, which can be stale when the
            // satellite carried MergerBulgeMass but had no disk mass (satellite_disk_mass==0)
            // and no starburst fired (stars==0), leaving no radius-update path.
            get_bulge_radius(merger_centralgal, galaxies, run_params);
        } else {
            // Minor merger on SPHEROID (Section 5.2.3)
            // Update merger bulge radius with energy conservation
            galaxies[merger_centralgal].MergerBulgeRadius = new_merger_radius;
            get_bulge_radius(merger_centralgal, galaxies, run_params);
        }
    }
}

// ============================================================================
// Grow black hole through accretion from cold disk during mergers
// ============================================================================

/*
 * grow_black_hole -- accrete cold gas onto the central black hole.
 *
 * Scales the accreted mass by (mass_ratio / (mass_ratio + BlackHoleCouplingFactor))
 * and removes it from the cold gas reservoir.  Computes quasar-mode energy
 * output for AGNrecipeOn == 1 via quasar_mode_wind().  Records `time`, the
 * lookback time of this substep, as the galaxy's last quasar burst.
 */
void grow_black_hole(const int merger_centralgal, const double mass_ratio, const double time, struct GALAXY *galaxies, const struct params *run_params)
{
    double BHaccrete, metallicity;

    if(galaxies[merger_centralgal].ColdGas > 0.0) {
        BHaccrete = run_params->BlackHoleGrowthRate * mass_ratio /
            (1.0 + SQR(BH_GROWTH_V_KMS / galaxies[merger_centralgal].Vvir)) * galaxies[merger_centralgal].ColdGas;

        // cannot accrete more gas than is available!
        if(BHaccrete > galaxies[merger_centralgal].ColdGas) {
            BHaccrete = galaxies[merger_centralgal].ColdGas;
        }

        metallicity = get_metallicity(galaxies[merger_centralgal].ColdGas, galaxies[merger_centralgal].MetalsColdGas);
        galaxies[merger_centralgal].BlackHoleMass += BHaccrete;
        dust_move(&galaxies[merger_centralgal].ColdDust, galaxies[merger_centralgal].ColdGas, BHaccrete, NULL);
        galaxies[merger_centralgal].ColdGas -= BHaccrete;
        galaxies[merger_centralgal].MetalsColdGas -= metallicity * BHaccrete;
        if(run_params->DarkSAGEMode >= 1) {
            darksage_remove_disc_gas(merger_centralgal, BHaccrete, NULL, NULL, galaxies);
        }
        if(galaxies[merger_centralgal].MetalsColdGas < 0.0) {
            galaxies[merger_centralgal].MetalsColdGas = 0.0;
        }
        const int sf_bh = run_params->SFprescription;
        if(sf_bh != 0 && sf_bh != 2) {
            clamp_phases_to_hydrogen(&galaxies[merger_centralgal]);
        }

        quasar_mode_wind(merger_centralgal, BHaccrete, galaxies, run_params);

        galaxies[merger_centralgal].QuasarModeBHaccretionMass += BHaccrete;
        if(BHaccrete > 0.0) {
            galaxies[merger_centralgal].TimeOfLastQuasarBurst = time;
        }
    }
}

// ============================================================================
// QUASARS: Eject gas from galaxy based on energy of quasar-mode wind
// ============================================================================

/*
 * quasar_mode_wind -- eject cold gas via quasar-mode feedback.
 *
 * Computes the quasar wind energy from BH accretion and ejects cold gas
 * proportionally.  Ejected mass goes to the EjectedMass reservoir.
 */
void quasar_mode_wind(const int gal, const double BHaccrete, struct GALAXY *galaxies, const struct params *run_params)
{
    // work out total energy in quasar wind (eta*m*c^2)
    const double quasar_energy = run_params->QuasarModeEfficiency * 0.1 * BHaccrete * (C / run_params->UnitVelocity_in_cm_per_s) * (C / run_params->UnitVelocity_in_cm_per_s);
    const double cold_gas_energy = 0.5 * galaxies[gal].ColdGas * galaxies[gal].Vvir * galaxies[gal].Vvir;

    // compare quasar wind and cold gas energies and eject cold
    if(quasar_energy > cold_gas_energy) {
        galaxies[gal].EjectedMass += galaxies[gal].ColdGas;
        galaxies[gal].MetalsEjectedMass += galaxies[gal].MetalsColdGas;
        galaxies[gal].EjectedDust += galaxies[gal].ColdDust;
        galaxies[gal].ColdDust = 0.0f;

        if(run_params->DarkSAGEMode >= 1) {
            for(int i = 0; i < N_BINS; i++) {
                galaxies[gal].DiscGas[i] = 0.0f;
                galaxies[gal].DiscGasMetals[i] = galaxies[gal].DiscDust[i] = 0.0f;
                galaxies[gal].DiscH2[i] = galaxies[gal].DiscHI[i] = 0.0f;
            }
        }

        // The wind removes all the cold gas, so its hydrogen phases go too
        // (in every mode; otherwise they survive to output if this is the
        // last substep).
        galaxies[gal].ColdGas = 0.0;
        galaxies[gal].MetalsColdGas = 0.0;
        galaxies[gal].H2gas = galaxies[gal].H1gas = 0.0f;
    }

    // compare quasar wind and cold+hot/CGM gas energies and eject from appropriate reservoir
    if(run_params->CGMrecipeOn == 1) {
        if(galaxies[gal].Regime == 0) {
            // CGM-regime: check and eject from CGM
            const double cgm_gas_energy = 0.5 * galaxies[gal].CGMgas * galaxies[gal].Vvir * galaxies[gal].Vvir;
            
            if(quasar_energy > cold_gas_energy + cgm_gas_energy) {
                galaxies[gal].EjectedMass += galaxies[gal].CGMgas;
                galaxies[gal].MetalsEjectedMass += galaxies[gal].MetalsCGMgas;
                galaxies[gal].EjectedDust += galaxies[gal].CGMDust;
                galaxies[gal].CGMDust = 0.0f;

                galaxies[gal].CGMgas = 0.0;
                galaxies[gal].MetalsCGMgas = 0.0;
            }
        } else {
            // Hot-ICM-regime: check and eject from HotGas
            const double hot_gas_energy = 0.5 * galaxies[gal].HotGas * galaxies[gal].Vvir * galaxies[gal].Vvir;
            
            if(quasar_energy > cold_gas_energy + hot_gas_energy) {
                galaxies[gal].EjectedMass += galaxies[gal].HotGas;
                galaxies[gal].MetalsEjectedMass += galaxies[gal].MetalsHotGas;
                galaxies[gal].EjectedDust += galaxies[gal].HotDust;
                galaxies[gal].HotDust = 0.0f;

                galaxies[gal].HotGas = 0.0;
                galaxies[gal].MetalsHotGas = 0.0;
            }
        }
    } else {
        // Original SAGE behavior: check and eject from HotGas
        const double hot_gas_energy = 0.5 * galaxies[gal].HotGas * galaxies[gal].Vvir * galaxies[gal].Vvir;
        
        if(quasar_energy > cold_gas_energy + hot_gas_energy) {
            galaxies[gal].EjectedMass += galaxies[gal].HotGas;
            galaxies[gal].MetalsEjectedMass += galaxies[gal].MetalsHotGas;
            galaxies[gal].EjectedDust += galaxies[gal].HotDust;
            galaxies[gal].HotDust = 0.0f;

            galaxies[gal].HotGas = 0.0;
            galaxies[gal].MetalsHotGas = 0.0;
        }
    }
}

// ============================================================================
// Actually merge the galaxies together by adding their properties, and apply the starburst recipe
// ============================================================================

/*
 * add_galaxies_together -- merge all baryonic reservoirs of satellite p into
 * central t.
 *
 * Adds stellar mass, cold/hot/ejected gas, metals, ICS, H2, H1, and CGM gas from p
 * to t (with CGMrecipeOn 1 the hot and CGM gas both go to the reservoir of t's
 * regime), transferring satellite-owned data (SFH arrays, infall properties, ICS
 * assembly history) to the central.
 */
void add_galaxies_together(const int t, const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    // The central's morphology before the satellite is added.  It decides
    // which bulge the satellite's disk stars join below, and is the same test
    // deal_with_galaxy_merger uses to place the burst, so one merger uses one
    // morphology for both.
    const int central_disk_dominated =
        (galaxies[t].StellarMass - galaxies[t].BulgeMass > 0.5 * galaxies[t].StellarMass);

    if(run_params->DarkSAGEMode >= 1) {
        // Satellite gas joins the central's annuli by its orbital angular momentum (DarkSage
        // add_galaxies_together()); its stars all join a bulge below, so DiscStars are not added
        darksage_merge_gas(t, p, galaxies, run_params);
    }

    galaxies[t].ColdGas += galaxies[p].ColdGas;
    galaxies[t].MetalsColdGas += galaxies[p].MetalsColdGas;
    // The satellite's gas keeps its phases; the sums are fitted back into the merged hydrogen
    galaxies[t].H2gas += galaxies[p].H2gas;
    galaxies[t].H1gas += galaxies[p].H1gas;
    if(sf_prescription_tracks_h2(run_params->SFprescription)) {
        clamp_phases_to_hydrogen(&galaxies[t]);
    }
    galaxies[t].ColdDust += galaxies[p].ColdDust;
    galaxies[t].EjectedDust += galaxies[p].EjectedDust;
    if(run_params->DustySAGEMode >= 1) {
        // The merged stars keep returning delayed yields: their history, and this substep's
        // stars and SAGE26 metals (the satellite gets no dust_evolve()), join the central's
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) galaxies[t].DustSfh[snap] += galaxies[p].DustSfh[snap];
        galaxies[t].DustStarsStep += galaxies[p].DustStarsStep;
        galaxies[t].DustMetalsStep += galaxies[p].DustMetalsStep;
    }

    galaxies[t].StellarMass += galaxies[p].StellarMass;
    galaxies[t].MetalsStellarMass += galaxies[p].MetalsStellarMass;

    if(run_params->CGMrecipeOn == 1) {
        /* The satellite's hot-phase gas, in HotGas or CGMgas, joins the reservoir
         * of the target's regime, as in strip_from_satellite() and infall_recipe().
         * CGMgas left on a hot-regime (Regime 1) target would cool through the
         * secondary CGM recipe in cooling_recipe_regime_aware() alongside the
         * hot halo. */
        const int give_to_cgm = (galaxies[t].Regime == 0);
        float *gas    = give_to_cgm ? &galaxies[t].CGMgas       : &galaxies[t].HotGas;
        float *metals = give_to_cgm ? &galaxies[t].MetalsCGMgas : &galaxies[t].MetalsHotGas;
        float *dust   = give_to_cgm ? &galaxies[t].CGMDust      : &galaxies[t].HotDust;

        *gas    += galaxies[p].HotGas + galaxies[p].CGMgas;
        *metals += galaxies[p].MetalsHotGas + galaxies[p].MetalsCGMgas;
        *dust   += galaxies[p].HotDust + galaxies[p].CGMDust;
    } else {
        // Classical SAGE: all hot-phase gas is HotGas (CGMgas is zeroed in infall_recipe())
        galaxies[t].HotGas += galaxies[p].HotGas;
        galaxies[t].MetalsHotGas += galaxies[p].MetalsHotGas;
        galaxies[t].HotDust += galaxies[p].HotDust;
        galaxies[t].CGMgas += galaxies[p].CGMgas;
        galaxies[t].MetalsCGMgas += galaxies[p].MetalsCGMgas;
        galaxies[t].CGMDust += galaxies[p].CGMDust;
    }

    galaxies[t].EjectedMass += galaxies[p].EjectedMass;
    galaxies[t].MetalsEjectedMass += galaxies[p].MetalsEjectedMass;

    // Track ICS assembly: a merging satellite's ICS was formed in its own halo,
    // so it enters the central's reservoir through the accreted (ex-situ) channel,
    // exactly as in infall_recipe() and disrupt_satellite_to_ICS().  Without this
    // the central's ICS grows while ICS_disrupt + ICS_accrete does not, breaking
    // the accounting identity, and the satellite's deposit-time history is lost.
    // In practice infall_recipe() sweeps satellite ICS to the central at the top
    // of every snapshot, so galaxies[p].ICS is almost always 0 here -- but it is
    // not guaranteed to be, since a satellite can acquire ICS mid-snapshot by
    // hosting a disruption of its own before merging.
    if(galaxies[p].ICS > 0.0) {
        galaxies[t].ICS_accrete += galaxies[p].ICS;
        // Inherit the mass-weighted deposit-time accumulator so the mean assembly
        // time reflects when these stars were originally stripped, not when the
        // packet transferred into the central.
        galaxies[t].ICS_sum_mt += galaxies[p].ICS_sum_mt;
    }

    galaxies[t].ICS += galaxies[p].ICS;
    galaxies[t].MetalsICS += galaxies[p].MetalsICS;
    galaxies[t].ICS_lost += galaxies[p].ICS_lost;
    galaxies[p].ICS_lost = 0.0;
    move_ics_history(&galaxies[t], &galaxies[p], run_params);

    // The assembly history now belongs to the central; clear it on the satellite
    // so no later pass can count it twice.
    galaxies[p].ICS_disrupt = galaxies[p].ICS_accrete = galaxies[p].ICS_sum_mt = 0.0;

    galaxies[t].BlackHoleMass += galaxies[p].BlackHoleMass;

    // add merger to bulge
    galaxies[t].BulgeMass += galaxies[p].StellarMass;
    galaxies[t].MetalsBulgeMass += galaxies[p].MetalsStellarMass;

    // Transfer the satellite's bulge component breakdown to the central
    galaxies[t].InstabilityBulgeMass += galaxies[p].InstabilityBulgeMass;
    galaxies[t].MergerBulgeMass += galaxies[p].MergerBulgeMass;

    // The satellite's DISK mass (StellarMass - BulgeMass) becomes new bulge mass,
    // placed by the central's morphology before the merger (Tonini+2016 logic)
    const double satellite_disk_mass = galaxies[p].StellarMass - galaxies[p].BulgeMass;

    if(satellite_disk_mass > 0.0) {
        if(central_disk_dominated) {
            // Disc-dominated: minor merger triggers instability
            galaxies[t].InstabilityBulgeMass += satellite_disk_mass;
            const double old_disk_radius = galaxies[t].DiskScaleRadius;

            // UPDATE: Tonini incremental radius evolution (equation 16)
            update_instability_bulge_radius(t, satellite_disk_mass, old_disk_radius, galaxies, run_params);
        } else {
            // Spheroid-dominated: grows merger bulge
            galaxies[t].MergerBulgeMass += satellite_disk_mass;
        }
    }

    for(int step = 0; step < STEPS; step++) {
        galaxies[t].SfrBulge[step] += galaxies[p].SfrDisk[step] + galaxies[p].SfrBulge[step];
        galaxies[t].SfrBulgeColdGas[step] += galaxies[p].SfrDiskColdGas[step] + galaxies[p].SfrBulgeColdGas[step];
        galaxies[t].SfrBulgeColdGasMetals[step] += galaxies[p].SfrDiskColdGasMetals[step] + galaxies[p].SfrBulgeColdGasMetals[step];
    }

    // Transfer star formation history from satellite to central.  All of the
    // satellite's stars join the central's bulge (BulgeMass += StellarMass above),
    // so its disk and bulge histories both go to the central's bulge history.
    if(run_params->SaveFullSFH) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            galaxies[t].SFHMassBulge[snap] += galaxies[p].SFHMassDisk[snap] + galaxies[p].SFHMassBulge[snap];
        }
    }
    if(run_params->SaveFullSFH && run_params->SaveFullMH) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            galaxies[t].MHMetalsBulge[snap] += galaxies[p].MHMetalsDisk[snap] + galaxies[p].MHMetalsBulge[snap];
        }
    }
}

// ============================================================================
// Bulges
// ============================================================================

/*
 * move_disk_sfh_to_bulge -- move a fraction of galaxy p's disk star-formation
 * history into its bulge history, when that fraction of the disk's stars joins
 * the bulge.  The disk is taken as well mixed, so the moved stars carry the
 * disk's age distribution; with this, SFHMassBulge sums to BulgeMass.  The same
 * fraction of each metal history bin moves too, so MHMetalsBulge sums to
 * MetalsBulgeMass.
 */
void move_disk_sfh_to_bulge(const int p, const double fraction, struct GALAXY *galaxies, const struct params *run_params)
{
    if(!run_params->SaveFullSFH || fraction <= 0.0) {
        return;
    }

    const double f = (fraction > 1.0) ? 1.0 : fraction;
    for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
        const float moved = (float)(f * galaxies[p].SFHMassDisk[snap]);
        galaxies[p].SFHMassDisk[snap] -= moved;
        galaxies[p].SFHMassBulge[snap] += moved;
    }

    if(run_params->SaveFullMH) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            const float moved_metals = (float)(f * galaxies[p].MHMetalsDisk[snap]);
            galaxies[p].MHMetalsDisk[snap] -= moved_metals;
            galaxies[p].MHMetalsBulge[snap] += moved_metals;
        }
    }
}

/*
 * make_bulge_from_burst -- transfer all stellar disk mass to the bulge after a
 * major merger starburst.
 */
void make_bulge_from_burst(const int p, struct GALAXY *galaxies)
{
    // DarkSage stars_to_bulge(): the merger bulge's dispersion becomes the mass-weighted
    // quadrature sum over the components it is built from (DarkSAGEMode quantities only)
    double msig2 = galaxies[p].MergerBulgeMass * galaxies[p].VelDispMergerBulge * galaxies[p].VelDispMergerBulge
                 + galaxies[p].InstabilityBulgeMass * galaxies[p].VelDispBulge * galaxies[p].VelDispBulge;
    const int annuli = (galaxies[p].DiscStars != NULL);   /* the annuli exist only with DarkSAGEMode */
    if(annuli) {
        for(int i = 0; i < N_BINS; i++) msig2 += galaxies[p].DiscStars[i] * galaxies[p].VelDispStars[i] * galaxies[p].VelDispStars[i];
    }
    if(galaxies[p].StellarMass > 0.0f) galaxies[p].VelDispMergerBulge = (float)sqrt(msig2 / galaxies[p].StellarMass);

    // generate bulge
    galaxies[p].BulgeMass = galaxies[p].StellarMass;
    galaxies[p].MergerBulgeMass = galaxies[p].StellarMass;      // All merger-driven
    galaxies[p].InstabilityBulgeMass = 0.0;                      // Destroyed
    galaxies[p].MetalsBulgeMass = galaxies[p].MetalsStellarMass;

    // DarkSAGEMode: the stellar disc is destroyed
    if(annuli) {
        for(int i = 0; i < N_BINS; i++) {
            galaxies[p].DiscStars[i] = 0.0f;
            galaxies[p].DiscStarsMetals[i] = 0.0f;
        }
    }

    // update the star formation rate
    for(int step = 0; step < STEPS; step++) {
        galaxies[p].SfrBulge[step] += galaxies[p].SfrDisk[step];
        galaxies[p].SfrBulgeColdGas[step] += galaxies[p].SfrDiskColdGas[step];
        galaxies[p].SfrBulgeColdGasMetals[step] += galaxies[p].SfrDiskColdGasMetals[step];
        galaxies[p].SfrDisk[step] = 0.0;
        galaxies[p].SfrDiskColdGas[step] = 0.0;
        galaxies[p].SfrDiskColdGasMetals[step] = 0.0;
    }
    // DarkSAGEMode: the annuli's star formation goes with it
    if(annuli) {
        for(int i = 0; i < N_BINS; i++) galaxies[p].DiscSFR[i] = 0.0f;
    }
}

// ============================================================================
// Starbursts
// ============================================================================

/*
 * collisional_starburst_recipe -- trigger an interaction-driven starburst.
 *
 * Called during mergers (mode = 0), where mass_ratio is the merger mass ratio
 * and the burst fraction follows the Somerville et al. (2001) mass-ratio
 * scaling, and during disk instabilities (mode = 1), where mass_ratio is the
 * unstable gas fraction and is used as the burst fraction directly.  Forms
 * stars into the merger or instability bulge (burst_to_merger_bulge),
 * applies SN feedback routing (FIRE or standard), and updates SFH arrays.
 * The metal yield is split between the cold gas and the hot/CGM gas by
 * (1 - FracZleaveDisk) for minor mergers and instability bursts; after a
 * major merger (or with no cold gas left) it all leaves the disk.
 */
void collisional_starburst_recipe(const double mass_ratio, const int merger_centralgal, const int centralgal,
                                  const double time, const double dt, const int halonr, const int mode, const int step,
                                  const int burst_to_merger_bulge, const double old_disk_radius,
                                  struct GALAXY *galaxies, const struct params *run_params)
{
    XASSERT(step >= 0 && step < STEPS, -1,
            "Error: step = %d is out of bounds [0, %d)\n", step, STEPS);
    XASSERT(dt > 0.0, -1,
            "Error: dt = %g must be > 0 for SFR calculation\n", dt);

    double stars, reheated_mass, ejected_mass, fac, metallicity, eburst, gas_for_starburst;

    // This is the major and minor merger starburst recipe of Somerville et al. 2001.
    // The coefficients in eburst are taken from TJ Cox's PhD thesis and should be more accurate then previous.

    // the bursting fraction
    if(mode == 1) {
        eburst = mass_ratio;
    } else {
        eburst = STARBURST_FRAC_COEFF * pow(mass_ratio, STARBURST_MASS_POWER);
    }

    if (run_params->StarburstColdGasOn == 0 &&
        sf_prescription_tracks_h2(run_params->SFprescription)) {
        // Recompute H2gas from the current ColdGas rather than using the stored value.
        // The stored H2gas was set during disk SF earlier in this timestep, but ColdGas has
        // since been depleted by SF, feedback, and satellite stripping, making the stored
        // value stale (often H2gas >> 0.74*ColdGas, and even > ColdGas at high-z).
        // Using the stale value + clamp would silently fall back to ColdGas for most events.
        const int cgal = merger_centralgal;
        double h2gas_fresh = 0.0;
        if(run_params->DarkSAGEMode == 3) {
            double sfr_unused[N_BINS];
            darksage_star_formation_rate(cgal, sfr_unused, galaxies, run_params);   // sets H2gas and DiscH2[]
            h2gas_fresh = galaxies[cgal].H2gas;
        } else if(galaxies[cgal].ColdGas > 0.0 && galaxies[cgal].DiskScaleRadius > 0.0) {
            const float h     = run_params->Hubble_h;  /* float on purpose: frozen single-precision behaviour, do not promote (see docs/physics/units.md) */
            const float rs_pc = (float)(CODE_LENGTH_TO_PC(galaxies[cgal].DiskScaleRadius, h));
            if(rs_pc > 0.0f) {
                if(run_params->H2RadialIntegrationOn) {
                    // Radial integration stores result in galaxies[cgal].H2gas
                    calculate_molecular_fraction_radial_integration(cgal, galaxies, run_params, NULL);
                    h2gas_fresh = galaxies[cgal].H2gas;
                } else {
                    float disk_area_pc2;
                    if(run_params->H2DiskAreaOption == 0)
                        disk_area_pc2 = (float)M_PI * rs_pc * rs_pc;
                    else if(run_params->H2DiskAreaOption == 1)
                        disk_area_pc2 = (float)M_PI * 9.0f * rs_pc * rs_pc;
                    else
                        disk_area_pc2 = 2.0f * (float)M_PI * rs_pc * rs_pc;

                    const float Sigma_gas = (float)(CODE_MASS_TO_MSUN(galaxies[cgal].ColdGas, h)) / disk_area_pc2;

                    if(sf_prescription_is_br06(run_params->SFprescription)) {
                        // BR06 / Somerville+H2
                        const float Sigma_star = (float)(CODE_MASS_TO_MSUN(galaxies[cgal].StellarMass - galaxies[cgal].BulgeMass, h)) / disk_area_pc2;
                        h2gas_fresh = calculate_molecular_fraction_BR06(Sigma_gas, Sigma_star, rs_pc)
                                      * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    } else if(run_params->SFprescription == 4) {
                        // KD12
                        const float met = (float)((galaxies[cgal].ColdGas > 0.0) ?
                            galaxies[cgal].MetalsColdGas / galaxies[cgal].ColdGas : 0.0);
                        h2gas_fresh = calculate_H2_fraction_KD12(Sigma_gas, met, 5.0f)
                                      * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    } else if(run_params->SFprescription == 5) {
                        // KMT09
                        float met_abs = (float)((galaxies[cgal].ColdGas > 0.0) ?
                            galaxies[cgal].MetalsColdGas / galaxies[cgal].ColdGas : 0.0);
                        float Z_prime = (met_abs > 0.0f) ? met_abs / (float)Z_SOLAR_GD14 : 0.0f;
                        const float tau_c = 0.066f * 3.0f * Z_prime * Sigma_gas;
                        const float chi = 0.77f * (1.0f + 3.1f * powf(Z_prime, 0.365f));
                        const float s_kmt = (tau_c > 1e-10f) ?
                            logf(1.0f + 0.6f*chi + 0.01f*chi*chi) / (0.6f*tau_c) : 100.0f;
                        float f_H2 = (s_kmt < 2.0f) ? 1.0f - (3.0f*s_kmt)/(4.0f+s_kmt) : 0.0f;
                        if(f_H2 < 0.0f) f_H2 = 0.0f;
                        if(f_H2 > 1.0f) f_H2 = 1.0f;
                        h2gas_fresh = f_H2 * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    } else if(run_params->SFprescription == 6) {
                        // K13: two-phase molecular fraction
                        const double Z_gas = (galaxies[cgal].ColdGas > 0.0) ?
                            galaxies[cgal].MetalsColdGas / galaxies[cgal].ColdGas : 0.0;
                        const double f_H2_2p = calculate_H2_fraction_K13((double)Sigma_gas, Z_gas, 5.0);
                        h2gas_fresh = f_H2_2p * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    } else if(run_params->SFprescription == 7) {
                        // GD14
                        const double met_abs = (galaxies[cgal].ColdGas > 0.0) ?
                            galaxies[cgal].MetalsColdGas / galaxies[cgal].ColdGas : 0.0;
                        const double f_H2 = calculate_H2_fraction_GD14((double)Sigma_gas, met_abs, (double)rs_pc);
                        h2gas_fresh = f_H2 * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    } else if(run_params->SFprescription == 8) {
                        // Leroy+08
                        const double Sigma_star = CODE_MASS_TO_MSUN(galaxies[cgal].StellarMass - galaxies[cgal].BulgeMass, h) / disk_area_pc2;
                        h2gas_fresh = calculate_molecular_fraction_Leroy08(Sigma_gas, Sigma_star, rs_pc)
                                      * (galaxies[cgal].ColdGas * HYDROGEN_MASS_FRAC);
                    }
                }
            }
        }
        if(h2gas_fresh > galaxies[merger_centralgal].ColdGas * HYDROGEN_MASS_FRAC)
            h2gas_fresh = galaxies[merger_centralgal].ColdGas * HYDROGEN_MASS_FRAC;
        if(h2gas_fresh < 0.0)
            h2gas_fresh = 0.0;
        galaxies[merger_centralgal].H2gas = h2gas_fresh;
        gas_for_starburst = h2gas_fresh;
    } else {
        gas_for_starburst = galaxies[merger_centralgal].ColdGas;
    }
    if(gas_for_starburst < 0.0) gas_for_starburst = 0.0;

    stars = eburst * gas_for_starburst;
    if(stars < 0.0) {
        stars = 0.0;
    }
    
    // FIRE velocity/redshift scaling (Muratov et al. 2015) -- pre-computed once
    // and reused for both reheating and ejection.
    double fire_scaling = 0.0;
    if(run_params->FIREmodeOn == 1 && run_params->SupernovaRecipeOn == 1) {
        const double z_fire = run_params->ZZ[galaxies[merger_centralgal].SnapNum];
        const double vc_fire = galaxies[merger_centralgal].Vvir;
        if(vc_fire > 0.0 && z_fire >= 0.0) {
            const double vc_floored = (vc_fire < 1.0) ? 1.0 : vc_fire;
            const double v_term = (vc_floored < FIRE_V_CRIT_KMS)
                ? pow(vc_floored / FIRE_V_CRIT_KMS, -3.2)
                : pow(vc_floored / FIRE_V_CRIT_KMS, -1.0);
            fire_scaling = pow(1.0 + z_fire, FIRE_REDSHIFT_EXPONENT) * v_term;
        }
    }

    // this bursting results in SN feedback on the cold/hot gas
    if(run_params->SupernovaRecipeOn == 1) {
        if(run_params->FIREmodeOn == 1) {
            reheated_mass = capped_eta_reheat(
                run_params->FeedbackReheatingEpsilon * fire_scaling,
                galaxies[merger_centralgal].Vvir, run_params) * stars;
        } else {
            reheated_mass = run_params->FeedbackReheatingEpsilon * stars;
        }
    } else {
        reheated_mass = 0.0;
    }

    XASSERT(reheated_mass >= 0.0, -1, "Error: Reheated mass = %g should be >= 0.0", reheated_mass);

    // can't use more gas than is available for the burst
    if((stars + reheated_mass) > gas_for_starburst) {
        fac = gas_for_starburst / (stars + reheated_mass);
        stars *= fac;
        reheated_mass *= fac;
    }

    // determine ejection
    if(run_params->SupernovaRecipeOn == 1) {
        if(galaxies[merger_centralgal].Vvir > 0.0) {
            if(run_params->FIREmodeOn == 1) {
                // FIRE energy-based ejection; fire_scaling pre-computed above
                const double vc = galaxies[merger_centralgal].Vvir;
                const double E_FB = sn_energy_coupling(fire_scaling, run_params) *
                                    0.5 * stars * (run_params->EtaSNcode * run_params->EnergySNcode);
                const double E_lift = 0.5 * reheated_mass * vc * vc;
                ejected_mass = (E_FB > E_lift) ? (E_FB - E_lift) / (0.5 * vc * vc) : 0.0;
            } else {
                ejected_mass =
                    (run_params->FeedbackEjectionEfficiency * (run_params->EtaSNcode * run_params->EnergySNcode) / 
                     (galaxies[merger_centralgal].Vvir * galaxies[merger_centralgal].Vvir) -
                     run_params->FeedbackReheatingEpsilon) * stars;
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

    // starbursts add to the bulge
    galaxies[merger_centralgal].SfrBulge[step] += stars / dt;
    galaxies[merger_centralgal].SfrBulgeColdGas[step] += galaxies[merger_centralgal].ColdGas;
    galaxies[merger_centralgal].SfrBulgeColdGasMetals[step] += galaxies[merger_centralgal].MetalsColdGas;

    metallicity = get_metallicity(galaxies[merger_centralgal].ColdGas, galaxies[merger_centralgal].MetalsColdGas);
    const double locked_dust = update_from_star_formation(merger_centralgal, stars, metallicity, galaxies, run_params);

    // Track star formation history for bulge starbursts
    if(run_params->SaveFullSFH) {
        const int snapnum = galaxies[merger_centralgal].SnapNum;
        if(snapnum >= 0 && snapnum < run_params->SimMaxSnaps) {
            galaxies[merger_centralgal].SFHMassBulge[snapnum] += (1.0 - run_params->RecycleFraction) * stars;
            if(run_params->SaveFullMH) {
                galaxies[merger_centralgal].MHMetalsBulge[snapnum] += metallicity * (1.0 - run_params->RecycleFraction) * stars + locked_dust;
            }
        }
    }

    const double recycled_stars = (1 - run_params->RecycleFraction) * stars;
    
    galaxies[merger_centralgal].BulgeMass += recycled_stars;
    // The same increment went into StellarMass in update_from_star_formation(),
    // so the bulge cannot exceed the stellar mass except by float rounding;
    // clamp so that BulgeMass <= StellarMass always holds.
    if(galaxies[merger_centralgal].BulgeMass > galaxies[merger_centralgal].StellarMass) {
        galaxies[merger_centralgal].BulgeMass = galaxies[merger_centralgal].StellarMass;
    }
    // Written as reservoir += (increment); locked_dust is 0 unless
    // DustySAGEMode = 2, so this matches the disk path's single update of
    // MetalsStellarMass in every default-configuration run.
    galaxies[merger_centralgal].MetalsBulgeMass += metallicity * recycled_stars + locked_dust;

    // DarkSAGEMode: the burst's stars take the dispersion of the bulge they join; an empty bulge
    // with no dispersion yet takes the cold-gas dispersion, the merger bulge's initial value
    // (DarkSage init_galaxy())
    if(run_params->DarkSAGEMode >= 1 && recycled_stars > 0.0) {
        struct GALAXY *g = &galaxies[merger_centralgal];
        const double m_old = burst_to_merger_bulge ? g->MergerBulgeMass : g->InstabilityBulgeMass;
        float *sigma = burst_to_merger_bulge ? &g->VelDispMergerBulge : &g->VelDispBulge;
        if(m_old <= 0.0 && *sigma <= 0.0f) {
            *sigma = (float)darksage_cold_gas_dispersion(run_params->ZZ[g->SnapNum], run_params);
        }
    }
    
    if(burst_to_merger_bulge) {
        // Add to merger-driven bulge
        galaxies[merger_centralgal].MergerBulgeMass += recycled_stars;
        // Radius will be recalculated in deal_with_galaxy_merger using energy conservation
    } else {
        // Add to instability-driven bulge
        galaxies[merger_centralgal].InstabilityBulgeMass += recycled_stars;
        // Update radius using Tonini equation (15)
        update_instability_bulge_radius(merger_centralgal, recycled_stars, old_disk_radius, 
                                       galaxies, run_params);
    }

    // recompute the metallicity of the cold phase
    metallicity = get_metallicity(galaxies[merger_centralgal].ColdGas, galaxies[merger_centralgal].MetalsColdGas);

    // update from feedback
    update_from_feedback(merger_centralgal, centralgal, reheated_mass, ejected_mass, metallicity, galaxies, run_params);

    // DarkSAGEMode: the burst's gas use (stars locked up + reheating) comes out of the annuli,
    // weighted by H2 when the burst used H2; the stars themselves join the bulge, not DiscStars
    if(run_params->DarkSAGEMode >= 1) {
        double burst_weight[N_BINS];
        const int by_h2 = (run_params->StarburstColdGasOn == 0 && sf_prescription_tracks_h2(run_params->SFprescription));
        if(by_h2 && run_params->DarkSAGEMode <= 2) {
            // in modes 1-2 DiscH2 dates from the last star formation; the H2 law on the annuli as they
            // are now (merged gas included) says where the burst's H2 is
            double sfr_unused[N_BINS];
            darksage_annulus_rates(merger_centralgal, sfr_unused, burst_weight, galaxies, run_params);
        } else {
            for(int i = 0; i < N_BINS; i++) {
                burst_weight[i] = by_h2 ? galaxies[merger_centralgal].DiscH2[i] : galaxies[merger_centralgal].DiscGas[i];
            }
        }
        darksage_remove_disc_gas(merger_centralgal, (1.0 - run_params->RecycleFraction) * stars + reheated_mass,
                                 burst_weight, NULL, galaxies);
    }

    // Clamp H2/H1 after gas has been consumed and ejected, so any chained merger
    // or disk-instability check that reads H2gas gets a physically consistent value.
    // H1 is recomputed exactly as in the star formation step, including the
    // ionisation cut on the outer disk, so a galaxy whose last substep ends
    // in a burst reports the same kind of HI as one that does not.
    if (sf_prescription_tracks_h2(run_params->SFprescription)) {
        if(galaxies[merger_centralgal].H2gas > galaxies[merger_centralgal].ColdGas * HYDROGEN_MASS_FRAC)
            galaxies[merger_centralgal].H2gas = galaxies[merger_centralgal].ColdGas * HYDROGEN_MASS_FRAC;
        galaxies[merger_centralgal].H1gas = neutral_atomic_hydrogen(&galaxies[merger_centralgal], run_params);
    }

    // Check for disk instability after a minor merger.  This also runs for
    // FFB galaxies: only the FFB star-formation path skips the instability
    // check, and mergers are meant to be able to trigger one.
    if(run_params->DiskInstabilityOn && mode == 0) {
        if(mass_ratio <= run_params->ThreshMajorMerger) {
            check_disk_instability(merger_centralgal, centralgal, halonr, time, dt, step, galaxies, run_params);
        }
    }

    // formation of new metals - instantaneous recycling approximation - only SNII
    // A merger is major when mass_ratio > ThreshMajorMerger (as in deal_with_galaxy_merger),
    // so its complement, <=, marks a minor merger here.  For a disk instability
    // (mode 1) mass_ratio is the unstable gas fraction, not a merger ratio, so the
    // merger threshold does not apply: the disk survives and keeps its share.
    const int disk_survives = (mode == 1 || mass_ratio <= run_params->ThreshMajorMerger);
    if(galaxies[merger_centralgal].ColdGas > 1e-8 && disk_survives) {
        // MINOR MERGER or DISK INSTABILITY with sufficient cold gas: some metals stay in disk
        const double FracZleaveDiskVal = run_params->FracZleaveDisk * exp(-1.0 * galaxies[centralgal].Mvir / KD11_METAL_HALO_MASS);
        
        // Metals that stay in disk
        galaxies[merger_centralgal].MetalsColdGas += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        galaxies[merger_centralgal].DustMetalsStep += sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars;
        if(run_params->DarkSAGEMode >= 1) {
            darksage_add_disc_metals(merger_centralgal, sage26_yield(run_params) * (1.0 - FracZleaveDiskVal) * stars,
                                     NULL, galaxies);
        }
        
        // Metals that leave disk - regime dependent
        const double metals_leaving_disk = sage26_yield(run_params) * FracZleaveDiskVal * stars;
        
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, metals_leaving_disk);
    } else {
        // MAJOR MERGER or very low cold gas: ALL metals leave disk
        // No functional disk left, so all metals go directly to CGM/HotGas
        const double all_metals = sage26_yield(run_params) * stars;
        
        add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, all_metals);
    }

    if(run_params->DarkSAGEMode >= 1) darksage_sync_disc_metals(merger_centralgal, galaxies, run_params);
}

// ============================================================================
// Intracluster Stars (ICS) and Disruption
// ============================================================================
/*
 * disrupt_satellite_to_ICS -- disrupt satellite gal into the central's ICS
 * (intra-cluster stars) reservoir.
 *
 * Transfers all stellar mass, metals, and gas from the satellite to the
 * central's ICS and hot/CGM reservoirs, and records the disruption time and
 * mass into the ICS assembly accumulators.
 */
void disrupt_satellite_to_ICS(const int centralgal, const int gal, const double time, struct GALAXY *galaxies, const struct params *run_params)
{
    // Transfer satellite's gas to central's hot/CGM reservoir (regime-dependent)
    const double total_gas = galaxies[gal].ColdGas + galaxies[gal].HotGas + galaxies[gal].CGMgas;
    const double total_metals_gas = galaxies[gal].MetalsColdGas + galaxies[gal].MetalsHotGas + galaxies[gal].MetalsCGMgas;
    
    add_gas_to_hot_reservoir(&galaxies[centralgal], run_params, total_gas, total_metals_gas);
    add_dust_to_hot_reservoir(&galaxies[centralgal], run_params,
                              galaxies[gal].ColdDust + galaxies[gal].HotDust + galaxies[gal].CGMDust);

    if(run_params->DarkSAGEMode >= 1) {
        for(int i = 0; i < N_BINS; i++) {
            galaxies[gal].DiscGas[i] = galaxies[gal].DiscGasMetals[i] = galaxies[gal].DiscDust[i] = 0.0f;
            galaxies[gal].DiscStars[i] = galaxies[gal].DiscStarsMetals[i] = 0.0f;
        }
    }

    // Transfer ejected mass (same for all regimes)
    galaxies[centralgal].EjectedMass += galaxies[gal].EjectedMass;
    galaxies[centralgal].MetalsEjectedMass += galaxies[gal].MetalsEjectedMass;
    galaxies[centralgal].EjectedDust += galaxies[gal].EjectedDust;

    // DarkSAGEMode: the stars are deposited at the satellite's radius (DarkSage disrupt_satellite_to_ICS())
    if(run_params->DarkSAGEMode >= 1) {
        darksage_add_ics_radius(&galaxies[centralgal], galaxies[gal].ICS + galaxies[gal].StellarMass,
                                darksage_satellite_radius(&galaxies[centralgal], &galaxies[gal], run_params));
        galaxies[gal].ICSMeanRadius = 0.0f;
    }

    // Transfer ICS (same for all regimes)
    galaxies[centralgal].ICS += galaxies[gal].ICS;
    galaxies[centralgal].MetalsICS += galaxies[gal].MetalsICS;
    move_ics_history(&galaxies[centralgal], &galaxies[gal], run_params);

    // Transfer satellite's stellar mass to central's ICS (intra-cluster stars);
    // with SaveFullICS its disk and bulge histories become ICS history
    galaxies[centralgal].ICS += galaxies[gal].StellarMass;
    galaxies[centralgal].MetalsICS += galaxies[gal].MetalsStellarMass;

    // Record the destruction route: a Type 2 satellite is an orphan whose subhalo
    // the halo finder lost (core_build_model.c sets its Mvir to 0); otherwise its
    // subhalo-to-baryonic mass ratio fell below ThresholdSatDisruption.  The
    // satellite's own ICS_lost comes with its ICS.
    galaxies[centralgal].ICS_lost += galaxies[gal].ICS_lost;
    if(galaxies[gal].Type == 2) {
        galaxies[centralgal].ICS_lost += galaxies[gal].StellarMass;
    }
    add_stars_to_ics_history(&galaxies[centralgal], &galaxies[gal], run_params);

    // Track ICS assembly: newly disrupted stellar mass goes to ICS_disrupt.
    // These stars become unbound here and now, so `time` (the lookback time of
    // this event) is the correct deposit time for the m*t accumulator -- unlike
    // the accreted channel above, which inherits the satellite's own history.
    if(galaxies[gal].StellarMass > 0.0) {
        galaxies[centralgal].ICS_disrupt += galaxies[gal].StellarMass;
        galaxies[centralgal].ICS_sum_mt += galaxies[gal].StellarMass * time;
    }

    // Transfer black hole mass to central (avoid baryons disappearing)
    galaxies[centralgal].BlackHoleMass += galaxies[gal].BlackHoleMass;

    // Track ICS assembly: pre-existing satellite ICS goes to the ex-situ channel.
    // This ICS was formed elsewhere (by disruption in the satellite's own halo) and
    // is only being carried in here -- so ICS_accrete records where a packet came
    // from, not how it was made.
    if(galaxies[gal].ICS > 0.0) {
        galaxies[centralgal].ICS_accrete += galaxies[gal].ICS;
        // Inherit satellite's mass-weighted deposit-time accumulator so the
        // mean ICS-assembly time reflects when the stars were *originally* stripped,
        // not when this packet transferred into the central's reservoir.
        galaxies[centralgal].ICS_sum_mt += galaxies[gal].ICS_sum_mt;
    }

    // Zero all satellite baryonic fields after transfer -- defensive cleanup so
    // no downstream code can accidentally recount baryons from a merged galaxy.
    galaxies[gal].ColdGas         = galaxies[gal].MetalsColdGas     = 0.0f;
    galaxies[gal].HotGas          = galaxies[gal].MetalsHotGas      = 0.0f;
    galaxies[gal].CGMgas          = galaxies[gal].MetalsCGMgas      = 0.0f;
    galaxies[gal].EjectedMass     = galaxies[gal].MetalsEjectedMass = 0.0f;
    galaxies[gal].ColdDust = galaxies[gal].HotDust = galaxies[gal].CGMDust = galaxies[gal].EjectedDust = 0.0f;
    galaxies[gal].ICS             = galaxies[gal].MetalsICS         = 0.0f;
    galaxies[gal].ICS_disrupt     = galaxies[gal].ICS_accrete       = 0.0f;
    galaxies[gal].ICS_sum_mt      = 0.0f;
    galaxies[gal].ICS_lost        = 0.0f;
    galaxies[gal].StellarMass     = galaxies[gal].MetalsStellarMass = 0.0f;
    galaxies[gal].BulgeMass       = galaxies[gal].MetalsBulgeMass   = 0.0f;
    galaxies[gal].BlackHoleMass   = 0.0f;

    galaxies[gal].mergeType = 4;  // mark as disruption to the ICS
}
