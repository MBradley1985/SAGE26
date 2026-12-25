/*
 * model_misc.c -- Galaxy initialisation, sizes, and shared utility helpers.
 *
 * Provides galaxy initialisation, disk/bulge radius calculations (Mo, Mao &
 * White 1998; Shen+03; Tonini+16), and small shared helpers (get_metallicity,
 * dmax), and the galaxy arrays' history/annulus block (galaxy_store_floats,
 * galaxy_attach_store, galaxy_copy, galaxy_array_resize).  Regime
 * classification lives in model_regimes.c, halo concentration
 * in model_halo_properties.c, and H2 prescriptions in model_h2_chemistry.c.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "core_allvars.h"
#include "core_mymalloc.h"

#include "model_misc.h"
#include "model_regimes.h"
#include "model_darksage_disc.h"
#include "model_darksage_instability.h"

/* -------------------------------------------------------------------------
 * File-scope empirical constants (lifted per STYLE_C.md SS8).
 * -------------------------------------------------------------------------*/

/* Shen et al. (2003) early-type size-mass relations.
 * log(R/kpc) = slope * log(M/Msun) + intercept.
 * Eq. (33) single power law (high-mass / giant-elliptical branch). */
static const double SHEN03_SLOPE_HIGH     =  0.56;
static const double SHEN03_INTERCEPT_HIGH = -5.54;
/* Eq. (32) low-mass (dwarf-elliptical) branch. */
static const double SHEN03_SLOPE_LOW      =  0.14;
static const double SHEN03_INTERCEPT_LOW  = -1.21;
/* Transition mass between the two eq.(32) regimes, in Msun. */
static const double SHEN03_M_TRANSITION   =  2.0e10;

/* Fallback disk scale radius: r_d = DISK_RADIUS_FALLBACK_FRAC * R_vir when spin is unavailable.
 * Reachable only on the DiskRadiusOn == 0 path, and only when R_vir itself is zero, so it
 * always returns zero there; kept because that is the published behaviour. */
static const double DISK_RADIUS_FALLBACK_FRAC = 0.1;
static const double DISK_CONCENTRATION_FACTOR = 1.0;
static const double SQRT_REPLACEMENT = 1.414;

// /* Floor on r_d / R_vir when DiskRadiusOn > 0: insurance against a halo whose measured spin is
//  * ~0. Moves 0.02% of Millennium galaxies at z = 0. The matching ceiling is the parameter
//  * DiskRadiusMaxFrac, because anywhere in 0.1-0.2 is a real modelling choice rather than a guard. */
// static const double DISK_RADIUS_MIN_FRAC = 0.002;

// /* Peak of the log-normal halo spin distribution (Bullock et al. 2001), used when a halo has no
//  * usable spin measurement at all. Well-resolved (Len > 3000) Millennium halos give 0.042. */
// static const double DISK_RADIUS_MEDIAN_SPIN = 0.04;

/* Tonini+2016 eq. (15): fraction of the disc scale radius that a newly
 * transferred mass element contributes to the instability-bulge half-mass radius. */
static const double TONINI16_DISK_FRAC    = 0.2;


/*
 * Initialise all fields of a newly created galaxy struct to safe defaults.
 *
 * Zeros all baryonic reservoirs, radii, metallicities, SFR histories, and ICS
 * tracking arrays. Sets the galaxy's halo link (HaloNr) and increments the
 * galaxy counter. Must be called before the galaxy takes part in any physics.
 */
void init_galaxy(const int p, const int halonr, int *galaxycounter, const struct halo_data *halos,
                 struct GALAXY *galaxies, const struct params *run_params)
{

    XASSERT(halonr == halos[halonr].FirstHaloInFOFgroup, -1,
            "Error: halonr = %d should be equal to the FirsthaloInFOFgroup = %d\n",
            halonr, halos[halonr].FirstHaloInFOFgroup);

    galaxies[p].Type = 0;
    galaxies[p].Regime = -1;
    galaxies[p].FFBRegime = 0;
    galaxies[p].Concentration = 0.0;

    galaxies[p].GalaxyNr = *galaxycounter;
    (*galaxycounter)++;

    galaxies[p].HaloNr = halonr;
    galaxies[p].MostBoundID = halos[halonr].MostBoundID;
    galaxies[p].SnapNum = halos[halonr].SnapNum - 1;
    set_fixed_regime_draws(&galaxies[p], halos[halonr].MostBoundID, halos[halonr].SnapNum);

    galaxies[p].mergeType = 0;
    galaxies[p].mergeIntoID = -1;
    galaxies[p].mergeIntoSnapNum = -1;
    galaxies[p].dT = -1.0;

    for(int j = 0; j < 3; j++) {
        galaxies[p].Pos[j] = halos[halonr].Pos[j];
        galaxies[p].Vel[j] = halos[halonr].Vel[j];
    }

    galaxies[p].Len = halos[halonr].Len;
    galaxies[p].PeakLen = halos[halonr].Len;
    galaxies[p].Vmax = halos[halonr].Vmax;
    galaxies[p].Vvir = get_virial_velocity(halonr, halos, run_params);
    galaxies[p].Mvir = get_virial_mass(halonr, halos, run_params);
    galaxies[p].Rvir = get_virial_radius(halonr, halos, run_params);

    galaxies[p].deltaMvir = 0.0;

    galaxies[p].ColdGas = 0.0;
    galaxies[p].StellarMass = 0.0;
    galaxies[p].BulgeMass = 0.0;
    galaxies[p].MergerBulgeMass = 0.0;   
    galaxies[p].InstabilityBulgeMass = 0.0; 
    galaxies[p].HotGas = 0.0;
    galaxies[p].EjectedMass = 0.0;
    galaxies[p].BlackHoleMass = 0.0;
    
    galaxies[p].ICS = 0.0;
    galaxies[p].CGMgas = 0.0;
    galaxies[p].H2gas = 0.0;
    galaxies[p].H1gas = 0.0;

    galaxies[p].MetalsColdGas = 0.0;
    galaxies[p].MetalsStellarMass = 0.0;
    galaxies[p].MetalsBulgeMass = 0.0;
    galaxies[p].MetalsHotGas = 0.0;
    galaxies[p].MetalsEjectedMass = 0.0;
    galaxies[p].MetalsICS = 0.0;
    galaxies[p].MetalsCGMgas = 0.0;
    galaxies[p].ColdDust = galaxies[p].HotDust = galaxies[p].CGMDust = galaxies[p].EjectedDust = 0.0;
    galaxies[p].DustStarsStep = galaxies[p].DustMetalsStep = galaxies[p].DustFormationRate = 0.0f;
    galaxies[p].DustSubsteps = 0;
    galaxies[p].DustGrowthRate = galaxies[p].DustDestructionRate = 0.0f;
    if(run_params->DustySAGEMode >= 1) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) galaxies[p].DustSfh[snap] = 0.0f;
    }

    galaxies[p].SubstepsUsed = STEPS;   /* overwritten by evolve_galaxies before any output */

    for(int step = 0; step < STEPS; step++) {
        galaxies[p].SfrDisk[step] = 0.0;
        galaxies[p].SfrBulge[step] = 0.0;
        galaxies[p].SfrDiskColdGas[step] = 0.0;
        galaxies[p].SfrDiskColdGasMetals[step] = 0.0;
        galaxies[p].SfrBulgeColdGas[step] = 0.0;
        galaxies[p].SfrBulgeColdGasMetals[step] = 0.0;
    }

    // Initialize star formation history arrays (tracks mass formed at each snapshot)
    // Only need to initialize if SaveFullSFH is enabled, otherwise these arrays are unused
    if(run_params->SaveFullSFH) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            galaxies[p].SFHMassDisk[snap] = 0.0;
            galaxies[p].SFHMassBulge[snap] = 0.0;
        }
    }
    if(run_params->SaveFullMH) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            galaxies[p].MHMetalsDisk[snap] = 0.0;
            galaxies[p].MHMetalsBulge[snap] = 0.0;
        }
    }
    if(run_params->SaveFullICS) {
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            galaxies[p].SFHMassICSDisrupt[snap] = galaxies[p].SFHMassICSAccrete[snap] = 0.0;
            galaxies[p].MHMetalsICSDisrupt[snap] = galaxies[p].MHMetalsICSAccrete[snap] = 0.0;
        }
    }
    // Initialize ICS assembly tracking (cumulative mass through each channel)
    galaxies[p].ICS_disrupt = 0.0;
    galaxies[p].ICS_accrete = 0.0;
    galaxies[p].ICS_sum_mt = 0.0;
    galaxies[p].ICS_lost = 0.0;

    /* Seed the smoothed spin with this halo's spin so the running mean in get_disk_radius()
     * is a no-op on the first call (DiskRadiusOn >= 2); harmless otherwise. */
    for(int j = 0; j < 3; j++) {
        galaxies[p].SpinSmooth[j] = halos[halonr].Spin[j];
    }

    galaxies[p].DiskScaleRadius = get_disk_radius(halonr, p, halos, galaxies);
    galaxies[p].SpinDiskRadius = galaxies[p].DiskScaleRadius;
    get_bulge_radius(p, galaxies, run_params);
    galaxies[p].MergTime = 999.9f;
    galaxies[p].Cooling = 0.0;
    galaxies[p].CoolingRate = 0.0;
    galaxies[p].Heating = 0.0;
    galaxies[p].r_heat = 0.0;
    galaxies[p].QuasarModeBHaccretionMass = 0.0;
    galaxies[p].RadioModeBHaccretionMass = 0.0;
    galaxies[p].RadioModeBHaccretionMassUncapped = 0.0;
    galaxies[p].TimeOfLastMajorMerger = -1.0;
    galaxies[p].TimeOfLastMinorMerger = -1.0;
    galaxies[p].TimeOfLastQuasarBurst = -1.0;
    galaxies[p].OutflowRate = 0.0;
    galaxies[p].RcoolToRvir = -1.0;
    galaxies[p].MassLoading = 0.0;
    galaxies[p].tcool = -1.0;
    galaxies[p].tff = -1.0;
    galaxies[p].H2DepletionTime_Gyr = -1.0f;

    // infall properties
    galaxies[p].infallMvir = -1.0;
    galaxies[p].infallVvir = -1.0;
    galaxies[p].infallVmax = -1.0;
    galaxies[p].infallStellarMass = -1.0;
    galaxies[p].TimeOfInfall = -1.0;
    galaxies[p].RamPressureRadius = -1.0f;

    galaxies[p].mdot_cool = 0.0;
    galaxies[p].mdot_stream = 0.0;

    galaxies[p].g_max = 0.0;

    /* DarkSAGEMode annuli (they exist only with the mode on, see galaxy_attach_store()) */
    galaxies[p].ICSMeanRadius = 0.0f;
    if(run_params->DarkSAGEMode >= 1) {
        for(int i = 0; i < N_BINS; i++) {
            galaxies[p].DiscGas[i] = galaxies[p].DiscGasMetals[i] = 0.0f;
            galaxies[p].DiscStars[i] = galaxies[p].DiscStarsMetals[i] = 0.0f;
            galaxies[p].DiscH2[i] = galaxies[p].DiscHI[i] = 0.0f;
            galaxies[p].DiscSFR[i] = galaxies[p].DiscDust[i] = 0.0f;
            /* DarkSage init_galaxy(): the cold-gas dispersion 11 + 11.3 z km/s */
            galaxies[p].VelDispStars[i] = (float)darksage_cold_gas_dispersion(run_params->ZZ[halos[halonr].SnapNum], run_params);
        }
        for(int i = 0; i < N_BINS + 1; i++) {
            galaxies[p].DiscRadii[i] = 0.0f;
            galaxies[p].DiscVcirc[i] = 0.0f;
        }
    }
    for(int j = 0; j < 3; j++) {
        galaxies[p].SpinGas[j] = galaxies[p].SpinStars[j] = galaxies[p].SpinHot[j] = 0.0f;
    }
    galaxies[p].VelDispBulge = 0.0f;
    /* DarkSage init_galaxy(): merger bulge at the cold-gas dispersion, bulge scale lengths placeholders
     * until update_disc_radii() solves them */
    galaxies[p].VelDispMergerBulge = (float)darksage_cold_gas_dispersion(run_params->ZZ[halos[halonr].SnapNum], run_params);
    for(int j = 0; j < 3; j++) galaxies[p].SpinClassicalBulge[j] = 0.0f;
    galaxies[p].a_InstabBulge = galaxies[p].a_MergerBulge = 0.08284f * galaxies[p].DiskScaleRadius;
    galaxies[p].R2_hot_av = 0.0f;
    galaxies[p].CoolScaleRadius = galaxies[p].GasDiscScaleRadius = galaxies[p].StellarDiscScaleRadius = galaxies[p].DiskScaleRadius;
    galaxies[p].GasDiscHalfMassRadius = galaxies[p].StellarDiscHalfMassRadius = 0.0f;
    galaxies[p].HaloScaleRadius = galaxies[p].Rvir / 10.0;   /* r_s = Rvir/c with c ~ 10 until update_disc_radii() */
    galaxies[p].RotSupportScaleRadius = 0.0f;
    galaxies[p].c_beta = 0.1f;   /* hot-gas beta-profile core */

    if(run_params->DarkSAGEMode >= 1) {
        /* Gas, stellar and hot spins start along the halo spin */
        const double spin_mag = sqrt(halos[halonr].Spin[0] * halos[halonr].Spin[0] +
                                     halos[halonr].Spin[1] * halos[halonr].Spin[1] +
                                     halos[halonr].Spin[2] * halos[halonr].Spin[2]);
        if(spin_mag > 0.0) {
            for(int j = 0; j < 3; j++) {
                galaxies[p].SpinGas[j] = galaxies[p].SpinStars[j] = galaxies[p].SpinHot[j] = (float)(halos[halonr].Spin[j] / spin_mag);
            }
        }

        /* Flat-curve radii r = j / Vvir capped at Rvir, then refined from the rotation curve */
        for(int i = 0; i < N_BINS + 1; i++) {
            const double r = (galaxies[p].Vvir > 0.0) ? run_params->DiscBinEdge[i] / galaxies[p].Vvir : 0.0;
            galaxies[p].DiscRadii[i] = (r < galaxies[p].Rvir) ? r : galaxies[p].Rvir;
        }
        update_disc_radii(p, galaxies, halos, run_params);
    }
}

double get_disk_radius(const int halonr, const int p, const struct halo_data *halos, const struct GALAXY *galaxies)
{
    double r_disk;
    // double r_disk_old;
    if(galaxies[p].Vvir > 0.0 && galaxies[p].Rvir > 0.0) {
        /* Mo, Mao & White (1998) eq. 12 with a Bullock-style spin parameter.
         * The literal 1.414 is intentional: the original code used this truncated
         * sqrt(2) rather than M_SQRT2 and changing it shifts every disk radius.
         * Do not replace with M_SQRT2 without re-calibrating. */
        double SpinMagnitude = sqrt(halos[halonr].Spin[0] * halos[halonr].Spin[0] +
                                    halos[halonr].Spin[1] * halos[halonr].Spin[1] + halos[halonr].Spin[2] * halos[halonr].Spin[2]);

        double SpinParameter = SpinMagnitude / (SQRT_REPLACEMENT * galaxies[p].Vvir * galaxies[p].Rvir);
        r_disk = (SpinParameter / SQRT_REPLACEMENT) * galaxies[p].Rvir;
        /* MMW98 eq. 12 is the singular-isothermal-sphere case. Their eq. 28 adds
        * f_c^(-1/2) f_R for an NFW halo that contracts adiabatically as the disk
        * assembles; f_c^(-1/2) cancels here because SpinParameter is the Bullock
        * lambda' rather than the Peebles lambda of eq. 28. What remains is f_R,
        * their eq. 32, which equals 0.79 at c = 10 and m_d = 0.01 -- i.e. this
        * constant is f_R frozen at Milky-Way concentration and a percent-level
        * disk mass fraction, not a free parameter. */
        return r_disk * DISK_CONCENTRATION_FACTOR;
        // return r_disk * get_disk_response_factor(halonr, p, halos, galaxies);
    } else {
		return DISK_RADIUS_FALLBACK_FRAC * galaxies[p].Rvir;
    }
}

/*
 * Compute and store the half-mass bulge radius from merger and instability components.
 *
 * When BulgeSizeOn > 0, uses energy conservation (Croton+2016 Sec. 3.6) to derive
 * radii for merger- and instability-driven bulge components separately, then
 * combines them into galaxies[p].BulgeRadius. Returns zero and sets all bulge
 * radii to zero when BulgeSizeOn == 0.
 */
double get_bulge_radius(const int p, struct GALAXY *galaxies, const struct params *run_params)
{
    // BulgeSizeOn == 0: No bulge size calculation
    if(run_params->BulgeSizeOn == 0) {
        galaxies[p].BulgeRadius = 0.0;
        galaxies[p].MergerBulgeRadius = 0.0;
        galaxies[p].InstabilityBulgeRadius = 0.0;
        return 0.0;
    }
    
    const double h = run_params->Hubble_h;
    
    // BulgeSizeOn == 1: Shen equation 33 (simple power-law)
    if(run_params->BulgeSizeOn == 1) {
        if(galaxies[p].BulgeMass <= 0.0) {
            galaxies[p].BulgeRadius = 0.0;
            galaxies[p].MergerBulgeRadius = 0.0;
            galaxies[p].InstabilityBulgeRadius = 0.0;
            return 0.0;
        }
        
        // Convert bulge mass from 10^10 M_sun/h to M_sun
        const double M_bulge_sun = CODE_MASS_TO_MSUN(galaxies[p].BulgeMass, h);
        
        // Shen+2003 equation (33): log(R/kpc) = 0.56 log(M/Msun) - 5.54
        const double log_R_kpc = SHEN03_SLOPE_HIGH * log10(M_bulge_sun) + SHEN03_INTERCEPT_HIGH;
        double R_bulge_kpc = pow(10.0, log_R_kpc);
        
        // Convert to code units (Mpc/h)
        const double R_bulge = R_bulge_kpc * 1.0e-3 * h;
        
        galaxies[p].BulgeRadius = R_bulge;
        galaxies[p].MergerBulgeRadius = 0.0;
        galaxies[p].InstabilityBulgeRadius = 0.0;
        
        return R_bulge;
    }
    
    // BulgeSizeOn == 2: Shen equation 32 (two-regime power-law)
    if(run_params->BulgeSizeOn == 2) {
        if(galaxies[p].BulgeMass <= 0.0) {
            galaxies[p].BulgeRadius = 0.0;
            galaxies[p].MergerBulgeRadius = 0.0;
            galaxies[p].InstabilityBulgeRadius = 0.0;
            return 0.0;
        }
        
        // Convert bulge mass from 10^10 M_sun/h to M_sun
        const double M_bulge_sun = CODE_MASS_TO_MSUN(galaxies[p].BulgeMass, h);
        
        // Transition mass from Shen et al. (2003) equation (32)
        const double M_transition = SHEN03_M_TRANSITION;  // M_sun
        
        double R_bulge_kpc;
        
        if(M_bulge_sun > M_transition) {
            // High-mass regime: like giant ellipticals
            // log(R/kpc) = 0.56 log(M) - 5.54
            const double log_R = SHEN03_SLOPE_HIGH * log10(M_bulge_sun) + SHEN03_INTERCEPT_HIGH;
            R_bulge_kpc = pow(10.0, log_R);
        } else {
            // Low-mass regime: like dwarf ellipticals
            // log(R/kpc) = 0.14 log(M) - 1.21
            const double log_R = SHEN03_SLOPE_LOW * log10(M_bulge_sun) + SHEN03_INTERCEPT_LOW;
            R_bulge_kpc = pow(10.0, log_R);
        }
        
        // Convert to code units (Mpc/h)
        const double R_bulge = R_bulge_kpc * 1.0e-3 * h;
        
        galaxies[p].BulgeRadius = R_bulge;
        galaxies[p].MergerBulgeRadius = 0.0;
        galaxies[p].InstabilityBulgeRadius = 0.0;
        
        return R_bulge;
    }
    
    // BulgeSizeOn == 3: Tonini setup (separate merger and instability bulges)
    if(run_params->BulgeSizeOn == 3) {
        const double M_merger = galaxies[p].MergerBulgeMass;
        const double M_instability = galaxies[p].InstabilityBulgeMass;
        const double M_total = M_merger + M_instability;
        
        if(M_total <= 0.0) {
            galaxies[p].BulgeRadius = 0.0;
            galaxies[p].MergerBulgeRadius = 0.0;
            galaxies[p].InstabilityBulgeRadius = 0.0;
            return 0.0;
        }
        
        // Zero component radii when the corresponding mass is gone so stale
        // values (e.g. InstabilityBulgeRadius surviving a major-merger reset,
        // or MergerBulgeRadius on a pure-instability bulge) don't persist.
        if(M_merger <= 0.0) {
            galaxies[p].MergerBulgeRadius = 0.0;
        }
        if(M_instability <= 0.0) {
            galaxies[p].InstabilityBulgeRadius = 0.0;
        }

        // Failsafe: If mass exists but radius is 0 (e.g. initialization or
        // orphan-satellite merger where energy conservation returned 0),
        // use Shen as fallback.
        double R_merger = galaxies[p].MergerBulgeRadius;
        if(M_merger > 0.0 && R_merger <= 0.0) {
             const double M_merger_sun = CODE_MASS_TO_MSUN(M_merger, h);
             const double log_R_kpc = SHEN03_SLOPE_HIGH * log10(M_merger_sun) + SHEN03_INTERCEPT_HIGH;
             R_merger = pow(10.0, log_R_kpc) * 1.0e-3 * h;
             galaxies[p].MergerBulgeRadius = R_merger;
        }

        // 2. Retrieve Instability Radius
        double R_instability = galaxies[p].InstabilityBulgeRadius;
        if(M_instability > 0.0 && R_instability <= 0.0) {
            const double R_disc = galaxies[p].DiskScaleRadius;
            if(R_disc > 0.0) {
                R_instability = TONINI16_DISK_FRAC * R_disc;
            } else {
                // No disk (post-major-merger or orphan): use Shen power-law fallback
                const double M_inst_sun = CODE_MASS_TO_MSUN(M_instability, h);
                const double log_R_kpc = SHEN03_SLOPE_HIGH * log10(M_inst_sun) + SHEN03_INTERCEPT_HIGH;
                R_instability = pow(10.0, log_R_kpc) * 1.0e-3 * h;
            }
            galaxies[p].InstabilityBulgeRadius = R_instability;
        }

        // 3. Weighted Average (Equation 25)
        double R_bulge = (M_merger * R_merger + M_instability * R_instability) / M_total;

        galaxies[p].BulgeRadius = R_bulge;
        return R_bulge;
    }
    
    // Default fallback (should not reach here)
    galaxies[p].BulgeRadius = 0.0;
    galaxies[p].MergerBulgeRadius = 0.0;
    galaxies[p].InstabilityBulgeRadius = 0.0;
    return 0.0;
}

/*
 * Incrementally update the instability-driven bulge radius after a mass transfer.
 *
 * Applies Tonini+2016 eq. (15): a mass-weighted average of the existing bulge
 * radius and the disk radius at which the transferred mass originated.
 */
void update_instability_bulge_radius(const int p, const double delta_mass,
                                     const double old_disk_radius,
                                     struct GALAXY *galaxies, const struct params *run_params)
{
    // Tonini+2016 equation (15): incremental radius evolution
    // R_i = (R_i,OLD * M_i,OLD + deltaM * 0.2 * R_D) / (M_i,OLD + deltaM)
    //
    // IMPORTANT: old_disk_radius should be the disc radius BEFORE the instability event
    // This ensures we use the correct R_D value as prescribed in the paper
    
    if(run_params->BulgeSizeOn != 3) return;  // Only for Tonini mode
    if(delta_mass <= 0.0) return;
    
    const double h = run_params->Hubble_h;
    const double M_old = galaxies[p].InstabilityBulgeMass - delta_mass;  // Mass before addition
    const double R_old = galaxies[p].InstabilityBulgeRadius;
    
    // Use the OLD disc radius (pre-instability) passed as parameter
    // Convert to kpc for calculation
    const double R_disc_kpc = old_disk_radius * 1.0e3 / h;
    
    /* New mass contribution scales with TONINI16_DISK_FRAC * R_disc (Tonini+2016 eq. 15). */
    const double R_new_contribution_kpc = TONINI16_DISK_FRAC * R_disc_kpc;
    const double R_new_contribution = R_new_contribution_kpc * 1.0e-3 * h;  // to Mpc/h
    
    double R_new;
    if(M_old > 0.0 && R_old > 0.0) {
        // Incremental update (equation 15)
        const double R_old_kpc = R_old * 1.0e3 / h;
        const double M_new = galaxies[p].InstabilityBulgeMass;
        const double R_new_kpc = (R_old_kpc * M_old + R_new_contribution_kpc * delta_mass) / M_new;
        R_new = R_new_kpc * 1.0e-3 * h;
    } else {
        // First mass addition: initialize with 0.2 * R_disc
        R_new = R_new_contribution;
    }
    
    galaxies[p].InstabilityBulgeRadius = R_new;
    get_bulge_radius(p, galaxies, run_params);
}

/* Return metals/gas ratio clamped to [0, 1]; returns 0 when gas <= 0. */
double get_metallicity(const double gas, const double metals)
{
  double metallicity = 0.0;

  if(gas > 0.0 && metals > 0.0) {
      metallicity = metals / gas;
      metallicity = metallicity >= 1.0 ? 1.0:metallicity;
  }

  return metallicity;
}

/* Return the larger of two doubles. */
double dmax(const double x, const double y)
{
    return (x > y) ? x:y;
}
/* -------------------------------------------------------------------------
 * Galaxy history and annulus storage.
 *
 * A forest of N haloes keeps up to ~N galaxy records in memory (HaloGal), so
 * the record must stay small.  The long arrays -- the per-snapshot histories
 * and the DarkSAGE annuli -- therefore live outside it: each galaxy array has
 * one float block beside it, split into equal slots, one per record.  A
 * record's array pointers point into its own slot; an array whose switch is
 * off is NULL and takes no room.
 *
 * Slot layout (only the parts that are switched on are present, in this order):
 *   DustSfh                                    SimMaxSnaps   DustySAGEMode >= 1
 *   SFHMassDisk, SFHMassBulge                  SimMaxSnaps   SaveFullSFH
 *   MHMetalsDisk, MHMetalsBulge                SimMaxSnaps   SaveFullMH
 *   SFHMassICSDisrupt/Accrete,
 *   MHMetalsICSDisrupt/Accrete                 SimMaxSnaps   SaveFullICS
 *   DiscRadii, DiscGas ... VelDispStars        N_BINS(+1)    DarkSAGEMode >= 1
 *
 * Because the pointers belong to a slot, a galaxy is copied with galaxy_copy()
 * (never "="), and the arrays grow with galaxy_array_resize(), which moves the
 * block and points every record at its slot again.
 * -------------------------------------------------------------------------*/

/* Floats in the eleven annulus arrays: nine of N_BINS, two of N_BINS + 1. */
static const int ANNULUS_STORE_FLOATS = 11 * N_BINS + 2;

/* Number of floats in one galaxy's slot for the switches in run_params. */
int galaxy_store_floats(const struct params *run_params)
{
    const int nsnap = run_params->SimMaxSnaps;
    int n = 0;
    if(run_params->DustySAGEMode >= 1) n += nsnap;
    if(run_params->SaveFullSFH) n += 2 * nsnap;
    if(run_params->SaveFullMH) n += 2 * nsnap;
    if(run_params->SaveFullICS) n += 4 * nsnap;
    if(run_params->DarkSAGEMode >= 1) n += ANNULUS_STORE_FLOATS;
    return n;
}

/* Hand out the next len floats of a slot when the array is switched on, else NULL. */
static float *take(float **next, const int on, const int len)
{
    if(!on) return NULL;
    float *p = *next;
    *next += len;
    return p;
}

/*
 * galaxy_attach_store -- point galaxy g's history and annulus arrays at slot
 * (galaxy_store_floats() floats, laid out as above).  slot may be NULL when no
 * array is switched on.  Only the pointers change, not the values.
 */
void galaxy_attach_store(struct GALAXY *g, float *slot, const struct params *run_params)
{
    const int nsnap = run_params->SimMaxSnaps;
    const int dust = run_params->DustySAGEMode >= 1, sfh = run_params->SaveFullSFH;
    const int mh = run_params->SaveFullMH, ics = run_params->SaveFullICS;
    const int ann = run_params->DarkSAGEMode >= 1;
    float *next = slot;

    g->Store = slot;
    g->DustSfh = take(&next, dust, nsnap);
    g->SFHMassDisk = take(&next, sfh, nsnap);
    g->SFHMassBulge = take(&next, sfh, nsnap);
    g->MHMetalsDisk = take(&next, mh, nsnap);
    g->MHMetalsBulge = take(&next, mh, nsnap);
    g->SFHMassICSDisrupt = take(&next, ics, nsnap);
    g->SFHMassICSAccrete = take(&next, ics, nsnap);
    g->MHMetalsICSDisrupt = take(&next, ics, nsnap);
    g->MHMetalsICSAccrete = take(&next, ics, nsnap);
    g->DiscRadii = take(&next, ann, N_BINS + 1);
    g->DiscGas = take(&next, ann, N_BINS);
    g->DiscStars = take(&next, ann, N_BINS);
    g->DiscGasMetals = take(&next, ann, N_BINS);
    g->DiscStarsMetals = take(&next, ann, N_BINS);
    g->DiscH2 = take(&next, ann, N_BINS);
    g->DiscHI = take(&next, ann, N_BINS);
    g->DiscSFR = take(&next, ann, N_BINS);
    g->DiscDust = take(&next, ann, N_BINS);
    g->DiscVcirc = take(&next, ann, N_BINS + 1);
    g->VelDispStars = take(&next, ann, N_BINS);
}

/*
 * galaxy_slot -- the slot of record i in the block store (its first float), or
 * NULL when no array is switched on.
 */
float *galaxy_slot(float *store, const int i, const struct params *run_params)
{
    const size_t nf = (size_t) galaxy_store_floats(run_params);
    return (nf > 0) ? store + (size_t) i * nf : NULL;
}

/*
 * galaxy_copy -- copy galaxy src into dst, histories and annuli included.
 *
 * dst is pointed at dst_slot (galaxy_slot() of its own array) and src's slot
 * values are copied into it.  A plain "dst = src" would leave both galaxies
 * sharing src's histories.
 */
void galaxy_copy(struct GALAXY *dst, float *dst_slot, const struct GALAXY *src, const struct params *run_params)
{
    *dst = *src;
    galaxy_attach_store(dst, dst_slot, run_params);
    const int nf = galaxy_store_floats(run_params);
    if(nf > 0) memcpy(dst_slot, src->Store, (size_t) nf * sizeof(float));
}

/*
 * galaxy_array_resize -- allocate (gals == NULL) or grow a galaxy array and its
 * history/annulus block to newmax records.
 *
 * Records 0..oldmax-1 keep their values, and are pointed at their slots again
 * if realloc moved the block.  New records are left untouched: a galaxy is
 * pointed at its slot when it is written (galaxy_attach_store() before
 * init_galaxy(), or galaxy_copy()), so nothing here touches memory that is
 * never used.  *store is the block (NULL before the first call); it stays NULL
 * when no array is switched on.  Returns the (possibly moved) galaxy array.
 */
struct GALAXY *galaxy_array_resize(struct GALAXY *gals, float **store, const int oldmax, const int newmax,
                                   const struct params *run_params)
{
    const int fresh = (gals == NULL);
    gals = fresh ? mymalloc((size_t) newmax * sizeof(struct GALAXY))
                 : myrealloc(gals, (size_t) newmax * sizeof(struct GALAXY));

    const size_t nf = (size_t) galaxy_store_floats(run_params);
    if(nf == 0) return gals;

    const float *old_store = *store;
    *store = fresh ? mymalloc((size_t) newmax * nf * sizeof(float))
                   : myrealloc(*store, (size_t) newmax * nf * sizeof(float));
    if(!fresh && *store != old_store) {
        for(int i = 0; i < oldmax; i++) galaxy_attach_store(&gals[i], *store + (size_t) i * nf, run_params);
    }
    return gals;
}
