/*
 * model_infall.c -- baryon infall, satellite stripping, and reionisation.
 *
 * Implements five routines called from evolve_galaxies() each timestep:
 *   infall_recipe      -- computes the net infalling mass for a central halo,
 *                         pools satellite ejecta/ICS into the central, and
 *                         migrates the central's gas between the HotGas and
 *                         CGMgas reservoirs according to its regime.
 *   strip_from_satellite -- removes part of a satellite's baryon excess
 *                           (analytic 1-exp(-dT/t_strip), once per snapshot) and
 *                           adds it to the central's hot/CGM reservoir;
 *                           called from evolve_galaxies().
 *   do_reionization    -- computes the reionisation suppression factor for
 *                         low-mass haloes using the Gnedin (2000) model.
 *   add_infall_to_hot  -- adds (or subtracts) infallingGas to the appropriate
 *                         hot reservoir; regime-aware with CGMrecipeOn.
 *   ram_pressure_stripping -- RamPressureOn: strips a satellite's cold disc by ram
 *                         pressure into its own hot/CGM reservoir and, in mode 2,
 *                         truncates or disrupts the disc at the tidal radius
 *                         (DarkSage, Stevens et al. 2017).
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "core_allvars.h"

#include "model_infall.h"
#include "model_misc.h"
#include "model_darksage_disc.h"

/* -------------------------------------------------------------------------
 * File-scope empirical constants (lifted per STYLE_C.md SS8).
 * -------------------------------------------------------------------------*/

/* Gnedin (2000) suppression: f = 1 / (1 + GNEDIN_FILTER_COEFF * M_F/Mvir)^3.
 * Coefficient 0.26 from Kravtsov et al. (2004) Appendix B fit to Gnedin data. */
static const double GNEDIN_FILTER_COEFF = 0.26;

/* Jeans mass prefactor at mean IGM density in units of 10^10 Msun/h.
 * From Kravtsov et al. (2004) Appendix B, assuming Omega_b and their
 * normalisation; the 2.21 factor is mu^{-1.5} for mean molecular weight
 * mu = 0.59 (fully ionised plasma). */
static const double KRAVTSOV04_MJEANS_0 = 25.0;   /* 10^10 Msun/h at Omega=1 */
static const double KRAVTSOV04_MU_NEG1PT5 = 2.21; /* mu^(-1.5), mu=0.59 */

/* Bryan & Norman (1998) linear and quadratic fit coefficients for the
 * collapsed overdensity Delta_c(Omega_m): Delta_c = 18 pi^2 + 82 x - 39 x^2,
 * where x = Omega_m(z) - 1. */
static const double BN98_DELTA_LIN  = 82.0;
static const double BN98_DELTA_QUAD = 39.0;

/* Virial temperature to characteristic velocity: T_vir [K] = 36 * V_char^2 [km/s]^2.
 * Derived from T_vir = (mu m_H / 2 k_B) Vchar^2 with mu=0.59. */
static const double TVIR_VCHAR_COEFF = 36.0;

/*
 * infall_recipe -- compute the net baryon infall for this timestep and
 * distribute it to reservoirs.
 *
 * Sums all baryonic mass in the FOF group, then computes infallingMass as
 * Omega_b/Omega * Mvir - baryons_already_present, modulated by
 * do_reionization() for low-mass haloes.  Calls strip_from_satellite() for
 * each satellite, then add_infall_to_hot() for the central.
 * Returns the infalling mass (may be negative if the halo lost mass).
 */
double infall_recipe(const int centralgal, const int ngal, const double Zcurr, struct GALAXY *galaxies, const struct params *run_params)
{
    double tot_stellarMass, tot_BHMass, tot_coldMass, tot_hotMass, tot_ejected, tot_ICS;
    double tot_ejectedMetals, tot_ICSMetals;
    double ics_mr = 0.0, ics_m = 0.0;   /* DarkSAGEMode: mass x radius and mass of the satellites' ICS inside Rvir */
    double infallingMass, reionization_modifier;
    double tot_CGMgas, tot_MetalsCGMgas;
    double tot_ejectedDust = 0.0, tot_CGMDust = 0.0;   /* DustySAGEMode */

    // need to add up all the baryonic mass asociated with the full halo
    tot_stellarMass = tot_coldMass = tot_hotMass = tot_ejected = tot_BHMass = tot_ejectedMetals = tot_ICS = tot_ICSMetals = tot_CGMgas = tot_MetalsCGMgas = 0.0;

    // loop over all galaxies in the FoF-halo
    for(int i = 0; i < ngal; i++) {
        tot_stellarMass += galaxies[i].StellarMass;
        tot_BHMass += galaxies[i].BlackHoleMass;
        tot_coldMass += galaxies[i].ColdGas;
        tot_hotMass += galaxies[i].HotGas;
        tot_ejected += galaxies[i].EjectedMass;
        tot_ejectedMetals += galaxies[i].MetalsEjectedMass;
        tot_ICS += galaxies[i].ICS;
        tot_ICSMetals += galaxies[i].MetalsICS;
        tot_CGMgas += galaxies[i].CGMgas;
        tot_MetalsCGMgas += galaxies[i].MetalsCGMgas;
        tot_ejectedDust += galaxies[i].EjectedDust;
        tot_CGMDust += galaxies[i].CGMDust;

        if(i != centralgal) {
            // satellite ejected gas goes to central ejected reservior
            galaxies[i].EjectedMass = galaxies[i].MetalsEjectedMass = 0.0;
            galaxies[i].EjectedDust = 0.0;

            // satellite ICS (and its assembly history) goes to central
            // if the satellite carried ICS it was a former group central
            if(galaxies[i].ICS > 0.0) {
                // Ex-situ channel: this ICS was formed elsewhere (by disruption in
                // the satellite's own halo) and is now being brought in.  Note this
                // runs every snapshot for every satellite, so ICS that a progenitor
                // group built in-situ is re-booked as accreted once it falls in.
                galaxies[centralgal].ICS_accrete += galaxies[i].ICS;
                // Inherit the satellite's mass-weighted deposit-time accumulator
                galaxies[centralgal].ICS_sum_mt += galaxies[i].ICS_sum_mt;
                // Zero out satellite's history (absorbed into central's accretion channel)
                galaxies[i].ICS_disrupt = 0.0;
                galaxies[i].ICS_accrete = 0.0;
                galaxies[i].ICS_sum_mt = 0.0;
            }
            if(run_params->DarkSAGEMode >= 1) {
                /* deposited at the satellite's radius (DarkSage strip_from_satellite()); from beyond
                 * Rvir the mass joins without changing the mean radius (darksage_add_ics_radius()) */
                const double r_sat = darksage_satellite_radius(&galaxies[centralgal], &galaxies[i], run_params);
                if(r_sat <= galaxies[centralgal].Rvir) {
                    ics_mr += galaxies[i].ICS * r_sat;
                    ics_m += galaxies[i].ICS;
                }
                galaxies[i].ICSMeanRadius = 0.0f;
            }
            galaxies[i].ICS = galaxies[i].MetalsICS = 0.0;

            // Satellite CGM handling: when CGMrecipeOn==1, satellites retain
            // their CGMgas across snapshots and stripping happens uniformly
            // with HotGas via the baryon-excess rule in strip_from_satellite.
            // When CGMrecipeOn != 1, CGMgas is unused and zeroed here.
            if(run_params->CGMrecipeOn != 1) {
                galaxies[i].CGMgas = galaxies[i].MetalsCGMgas = 0.0;
                galaxies[i].CGMDust = 0.0;
            }
        }
    }

    // include reionization if necessary
    if(run_params->ReionizationOn) {
        reionization_modifier = do_reionization(centralgal, Zcurr, galaxies, run_params);
    } else {
        reionization_modifier = 1.0;
    }

    infallingMass =
        reionization_modifier * run_params->BaryonFrac * galaxies[centralgal].Mvir - 
        (tot_stellarMass + tot_coldMass + tot_hotMass + tot_ejected + tot_BHMass + tot_ICS + tot_CGMgas);

    // the central galaxy keeps all the ejected mass
    galaxies[centralgal].EjectedMass = tot_ejected;
    galaxies[centralgal].MetalsEjectedMass = tot_ejectedMetals;
    galaxies[centralgal].EjectedDust = tot_ejectedDust;

    if(galaxies[centralgal].MetalsEjectedMass > galaxies[centralgal].EjectedMass) {
        galaxies[centralgal].MetalsEjectedMass = galaxies[centralgal].EjectedMass;
    }

    if(galaxies[centralgal].EjectedMass < 0.0) {
        galaxies[centralgal].EjectedMass = galaxies[centralgal].MetalsEjectedMass = 0.0;
        galaxies[centralgal].EjectedDust = 0.0;
    }

    if(galaxies[centralgal].MetalsEjectedMass < 0.0) {
        galaxies[centralgal].MetalsEjectedMass = 0.0;
    }

    // ========================================================================
    // Transfer satellite CGMgas to appropriate reservoir based on regime.
    //
    // tot_CGMgas already includes the central's own CGMgas (the loop above
    // sums over all i including centralgal). The assignment / += below
    // therefore consumes that contribution and we must zero the central's
    // CGMgas first to avoid double-counting it. In particular, the Regime==1
    // path used to `HotGas += tot_CGMgas` without zeroing CGMgas, which left
    // the central's own CGM in both reservoirs -- visible as a ~5% baryon-
    // fraction excess in 10^12 Msun halos that had transitioned across Mshock.
    // ========================================================================
    if(run_params->CGMrecipeOn == 1) {
        // Satellites kept their CGMgas above, so tot_CGMgas/tot_MetalsCGMgas
        // still include satellite contributions that we must NOT donate to
        // the central. Only migrate the central's own gas between CGM and
        // Hot reservoirs based on its current regime.
        if(galaxies[centralgal].Regime == 0) {
            // CGM-regime central: any HotGas it has folds into CGMgas
            galaxies[centralgal].CGMgas += galaxies[centralgal].HotGas;
            galaxies[centralgal].MetalsCGMgas += galaxies[centralgal].MetalsHotGas;
            galaxies[centralgal].CGMDust += galaxies[centralgal].HotDust;
            galaxies[centralgal].HotGas = 0.0;
            galaxies[centralgal].MetalsHotGas = 0.0;
            galaxies[centralgal].HotDust = 0.0;
        } else {
            // Hot-regime central: any CGMgas it has folds into HotGas
            galaxies[centralgal].HotGas += galaxies[centralgal].CGMgas;
            galaxies[centralgal].MetalsHotGas += galaxies[centralgal].MetalsCGMgas;
            galaxies[centralgal].HotDust += galaxies[centralgal].CGMDust;
            galaxies[centralgal].CGMgas = 0.0;
            galaxies[centralgal].MetalsCGMgas = 0.0;
            galaxies[centralgal].CGMDust = 0.0;
        }
    } else {
        // Original SAGE: transfer to HotGas (CGMgas is unused in this mode)
        galaxies[centralgal].HotGas += tot_CGMgas;
        galaxies[centralgal].MetalsHotGas += tot_MetalsCGMgas;
        galaxies[centralgal].HotDust += tot_CGMDust;
    }

    // Apply safety checks
    if(galaxies[centralgal].MetalsCGMgas > galaxies[centralgal].CGMgas) {
        galaxies[centralgal].MetalsCGMgas = galaxies[centralgal].CGMgas;
    }

    if(galaxies[centralgal].CGMgas < 0.0) {
        galaxies[centralgal].CGMgas = galaxies[centralgal].MetalsCGMgas = 0.0;
        galaxies[centralgal].CGMDust = 0.0;
    }

    if(galaxies[centralgal].MetalsCGMgas < 0.0) {
        galaxies[centralgal].MetalsCGMgas = 0.0;
    }

    // the central galaxy keeps all the ICS (mostly for numerical convenience)
    if(run_params->DarkSAGEMode >= 1 && galaxies[centralgal].ICS + ics_m > 0.0) {
        galaxies[centralgal].ICSMeanRadius = (float)((galaxies[centralgal].ICSMeanRadius * galaxies[centralgal].ICS + ics_mr)
                                                     / (galaxies[centralgal].ICS + ics_m));
    }
    galaxies[centralgal].ICS = tot_ICS;
    galaxies[centralgal].MetalsICS = tot_ICSMetals;

    if(galaxies[centralgal].MetalsICS > galaxies[centralgal].ICS) {
        galaxies[centralgal].MetalsICS = galaxies[centralgal].ICS;
    }

    if(galaxies[centralgal].ICS < 0.0) {
        galaxies[centralgal].ICS = galaxies[centralgal].MetalsICS = 0.0;
    }

    if(galaxies[centralgal].MetalsICS < 0.0) {
        galaxies[centralgal].MetalsICS = 0.0;
    }

    return infallingMass;
}

// ============================================================================
// Satellite stripping
// ============================================================================

/*
 * strip_from_satellite -- remove excess gas from a satellite and donate it to
 * the central galaxy's hot/CGM reservoir.
 *  
 */

void strip_from_satellite(const int centralgal, const int gal, const double Zcurr, const int nsteps,
                          struct GALAXY *galaxies, const struct params *run_params)
{
    double reionization_modifier;

    if(run_params->ReionizationOn) {
        reionization_modifier = do_reionization(gal, Zcurr, galaxies, run_params);
    } else {
        reionization_modifier = 1.0;
    }

    /* CGMgas is zeroed for satellites when CGMrecipeOn != 1, so this sum is the
     * original's baryon sum whenever the new recipe is off. */
    const double satBaryons = galaxies[gal].StellarMass + galaxies[gal].ColdGas
                            + galaxies[gal].HotGas + galaxies[gal].CGMgas
                            + galaxies[gal].EjectedMass + galaxies[gal].BlackHoleMass
                            + galaxies[gal].ICS;

    double strippedGas = -1.0 *
        (reionization_modifier * run_params->BaryonFrac * galaxies[gal].Mvir - satBaryons) / nsteps;

    if(strippedGas > 0.0) {
        /* Take from the reservoir this satellite actually holds its hot-phase gas
         * in, and give to the one the central uses.  Both reduce to HotGas when
         * the CGM recipe is off. */
        const int take_from_cgm = (run_params->CGMrecipeOn == 1 && galaxies[gal].Regime == 0);
        const int give_to_cgm   = (run_params->CGMrecipeOn == 1 && galaxies[centralgal].Regime == 0);

        float *sat_gas    = take_from_cgm ? &galaxies[gal].CGMgas       : &galaxies[gal].HotGas;
        float *sat_metals = take_from_cgm ? &galaxies[gal].MetalsCGMgas : &galaxies[gal].MetalsHotGas;
        float *sat_dust   = take_from_cgm ? &galaxies[gal].CGMDust      : &galaxies[gal].HotDust;

        const double metallicity = get_metallicity(*sat_gas, *sat_metals);
        double strippedGasMetals = strippedGas * metallicity;

        if(strippedGas > *sat_gas) strippedGas = *sat_gas;
        if(strippedGasMetals > *sat_metals) strippedGasMetals = *sat_metals;
        dust_move(sat_dust, *sat_gas, strippedGas, give_to_cgm ? &galaxies[centralgal].CGMDust : &galaxies[centralgal].HotDust);

        *sat_gas    -= strippedGas;
        *sat_metals -= strippedGasMetals;

        if(give_to_cgm) {
            galaxies[centralgal].CGMgas       += strippedGas;
            galaxies[centralgal].MetalsCGMgas += strippedGas * metallicity;
        } else {
            galaxies[centralgal].HotGas       += strippedGas;
            galaxies[centralgal].MetalsHotGas += strippedGas * metallicity;
        }
    }
}

// ============================================================================
// Ram-pressure stripping of satellite discs
// ============================================================================

/* Carr et al. (2023) CGM profile used by cooling_recipe_cgm(): rho = rho_0 (r / r_0)^-alpha
 * between r_0 = CGM_R0_FRAC Rvir and Rvir. */
static const double CGM_ALPHA   = 1.4;
static const double CGM_R0_FRAC = 0.1;

/* Mean radius sqrt(<r^2>) of an isothermal hot halo as DarkSage takes it (R2_hot_av for
 * HotGasProfileType 0, model_cooling.c), in units of Rvir.  Hot gas shields the disc inside it. */
static const double SIS_SHIELD_RADIUS_FRAC = 0.5;

/* Mass integral of the CGM profile from r_0 to Rvir with r in units of r_0:
 * int_1^(1/CGM_R0_FRAC) x^(2 - alpha + n) dx, n = 0 for the mass (cooling_recipe_cgm()'s I_M)
 * and n = 2 for the r^2-weighted mass. */
static double cgm_profile_integral(const int n)
{
    const double p = 3.0 - CGM_ALPHA + n;
    return (pow(1.0 / CGM_R0_FRAC, p) - 1.0) / p;
}

/* Density of a galaxy's hot-phase gas at physical radius r: HotGas as a singular isothermal
 * sphere, rho = HotGas / (4 pi Rvir r^2) (DarkSage HotGasProfileType 0), plus CGMgas with the
 * Carr et al. (2023) profile of cooling_recipe_cgm(). */
static double hot_phase_density(const struct GALAXY *g, const double r)
{
    double rho = g->HotGas / (4.0 * M_PI * g->Rvir * r * r);
    if(g->CGMgas > 0.0) {
        const double r0 = CGM_R0_FRAC * g->Rvir;
        const double rho0 = g->CGMgas / (4.0 * M_PI * r0 * r0 * r0 * cgm_profile_integral(0));
        rho += rho0 * pow(r / r0, -CGM_ALPHA);
    }
    return rho;
}

/* Mass fraction of an exponential disc beyond x = r / r_d */
static double exp_disc_mass_beyond(const double x)
{
    return (x > 0.0) ? (1.0 + x) * exp(-x) : 1.0;
}

/*
 * ram_pressure_stripping -- strip cold gas from a satellite's disc by ram pressure
 * (RamPressureOn 1) and, with RamPressureOn 2, also truncate or disrupt the disc at the
 * tidal radius.  DarkSage's ram_pressure_stripping() (RamPressureOn 1 and 3, Stevens et
 * al. 2017) on SAGE26's single exponential disc, gas and stars sharing DiskScaleRadius.
 *
 * Algorithm:
 *   1. Physical distance r and relative speed v of the satellite from the central.
 *   2. RamPressureOn 2: tidal radius r_t = r (M_sat / (2 M_host - r dM_host/dr))^(1/3), with
 *      the central an isothermal sphere out to Rvir (M_host = Mvir r / Rvir inside, Mvir
 *      outside) and M_sat = max(Mvir, baryons).  Only for minor-merger mass ratios,
 *      M_sat < ThreshMajorMerger M_host.  If r_t < DiskScaleRadius (DarkSage: inside the first
 *      annulus) the satellite is fully disrupted: return 1 for the caller to send it to the ICS.
 *   3. Ram pressure P_ram = rho v^2, rho the central's hot-phase gas at r
 *      (hot_phase_density()).
 *   4. Restoring pressure of the disc, P_grav(r) = 2 pi G Sigma_disc Sigma_gas (Gunn & Gott
 *      1972), Sigma_disc counting gas and disc stars.  For a shared exponential profile
 *      P_grav = P_0 exp(-2 r / r_d), so gas goes beyond x_s = 0.5 ln(P_0 / P_ram) r_d.
 *      P_ram >= P_0 strips the innermost gas, and then all of it.  Otherwise, if the
 *      satellite's hot-phase gas outweighs its cold gas and stars, it shields the disc
 *      inside its mean radius sqrt(<r^2>): 0.5 Rvir for HotGas, the Carr et al. profile's
 *      value for CGMgas.
 *   5. Cold gas beyond min(stripping radius, r_t) joins the satellite's own hot-phase
 *      reservoir (CGMgas in Regime 0, HotGas otherwise), with its metals and dust;
 *      strip_from_satellite() hands it on to the central's reservoir.
 *   6. RamPressureOn 2: disc stars beyond r_t join the central's ICS as newly stripped stars
 *      (ICS_disrupt, deposited at `time`).  As in DarkSage, not when the whole disc's gas was
 *      stripped by ram pressure in step 4.
 *
 * SAGE26 keeps no truncated profile: the remaining gas is an exponential disc again at the
 * next call, so the stripping continues every substep while P_ram stays high.
 *
 * Inputs:
 *   centralgal, gal -- the halo's central and a Type 1 satellite in galaxies[].
 *   time            -- lookback time of this substep [code units], for the ICS assembly time.
 *
 * Returns:
 *   1 if the satellite is tidally disrupted (RamPressureOn 2), else 0.
 *
 * Invariants:
 *   Gas, metals, dust and stars move between reservoirs only; their totals are conserved.
 */
int ram_pressure_stripping(const int centralgal, const int gal, const double time,
                           struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *sat = &galaxies[gal];
    struct GALAXY *cen = &galaxies[centralgal];
    const double r_d = sat->DiskScaleRadius;
    if(run_params->RamPressureOn == 0 || sat->ColdGas <= 0.0 || r_d <= 0.0 || cen->Rvir <= 0.0) {
        return 0;
    }

    /* Step 1: satellite position and velocity relative to the central (periodic box) */
    double r2 = 0.0, v2 = 0.0;
    for(int k = 0; k < 3; k++) {
        double dx = sat->Pos[k] - cen->Pos[k];
        if(dx > 0.5 * run_params->BoxSize) dx -= run_params->BoxSize;
        if(dx < -0.5 * run_params->BoxSize) dx += run_params->BoxSize;
        r2 += dx * dx;
        const double dv = sat->Vel[k] - cen->Vel[k];
        v2 += dv * dv;
    }
    const double r = sqrt(r2) * run_params->AA[sat->SnapNum];
    if(r <= 0.0) {
        return 0;
    }

    double disc_stars = sat->StellarMass - sat->BulgeMass;
    if(disc_stars < 0.0) disc_stars = 0.0;

    /* Step 2: tidal radius in an isothermal host */
    double x_tidal = INFINITY;
    if(run_params->RamPressureOn == 2) {
        const double baryons = sat->StellarMass + sat->ColdGas + sat->HotGas + sat->CGMgas
                             + sat->EjectedMass + sat->BlackHoleMass + sat->ICS;
        const double M_sat = (sat->Mvir > baryons) ? sat->Mvir : baryons;
        const double M_host = (r < cen->Rvir) ? cen->Mvir * r / cen->Rvir : cen->Mvir;
        const double denom = (r < cen->Rvir) ? M_host : 2.0 * M_host;
        if(M_sat < run_params->ThreshMajorMerger * M_host && denom > 0.0) {
            const double r_t = r * cbrt(M_sat / denom);
            if(r_t < r_d) {
                return 1;
            }
            x_tidal = r_t / r_d;
        }
    }

    /* Step 3: ram pressure from the central's hot-phase gas */
    const double P_ram = hot_phase_density(cen, r) * v2;

    /* Step 4: stripping radius of the exponential disc, in units of r_d */
    double x_strip = INFINITY;
    if(P_ram > 0.0) {
        const double area = 2.0 * M_PI * r_d * r_d;
        const double P0 = 2.0 * M_PI * run_params->G * ((sat->ColdGas + disc_stars) / area) * (sat->ColdGas / area);
        if(P_ram >= P0) {
            x_strip = 0.0;
        } else {
            x_strip = 0.5 * log(P0 / P_ram);
            const double M_hot = sat->HotGas + sat->CGMgas;
            if(sat->ColdGas + sat->StellarMass <= M_hot && M_hot > 0.0) {
                const double shield_frac = (run_params->CGMrecipeOn == 1 && sat->Regime == 0)
                    ? CGM_R0_FRAC * sqrt(cgm_profile_integral(2) / cgm_profile_integral(0))
                    : SIS_SHIELD_RADIUS_FRAC;
                const double x_shield = shield_frac * sat->Rvir / r_d;
                if(x_strip < x_shield) x_strip = x_shield;
            }
        }
    }

    /* Step 5: gas beyond the stripping or tidal radius joins the satellite's hot-phase gas */
    const double x_gas = (x_strip < x_tidal) ? x_strip : x_tidal;
    if(isfinite(x_gas)) {
        const double f = exp_disc_mass_beyond(x_gas);
        const double gas = f * sat->ColdGas;
        const double metals = f * sat->MetalsColdGas;
        const double dust = dust_move(&sat->ColdDust, sat->ColdGas, gas, NULL);
        sat->ColdGas -= gas;
        sat->MetalsColdGas -= metals;
        sat->H2gas *= (1.0 - f);
        sat->H1gas *= (1.0 - f);
        add_gas_to_hot_reservoir(sat, run_params, gas, metals);
        add_dust_to_hot_reservoir(sat, run_params, dust);
    }

    /* Step 6: disc stars beyond r_t join the central's ICS */
    if(isfinite(x_tidal) && x_strip > 0.0 && disc_stars > 0.0) {
        const double f = exp_disc_mass_beyond(x_tidal);
        const double stars = f * disc_stars;
        const double metals = f * (sat->MetalsStellarMass - sat->MetalsBulgeMass);
        sat->StellarMass -= stars;
        sat->MetalsStellarMass -= metals;
        cen->ICS += stars;
        cen->MetalsICS += metals;
        cen->ICS_disrupt += stars;
        cen->ICS_sum_mt += stars * time;
        if(run_params->SaveFullSFH) {
            for(int snap = 0; snap < ABSOLUTEMAXSNAPS; snap++) sat->SFHMassDisk[snap] *= (1.0 - f);
        }
        if(run_params->SaveFullMH) {
            for(int snap = 0; snap < ABSOLUTEMAXSNAPS; snap++) sat->MHMetalsDisk[snap] *= (1.0 - f);
        }
    }

    return 0;
}

// ============================================================================
// Reionization
// ============================================================================

/*
 * do_reionization -- compute the reionisation suppression factor for galaxy gal.
 *
 * Implements the Gnedin (2000) model: returns f = (1 + 0.26*M_F/Mvir)^-3
 * where M_F is the filtering mass at redshift Zcurr.  Returns 1.0 (no
 * suppression) if ReionizationOn == 0.
 */
double do_reionization(const int gal, const double Zcurr, struct GALAXY *galaxies, const struct params *run_params)
{
    double f_of_a;

    // we employ the reionization recipie described in Gnedin (2000), however use the fitting
    // formulas given by Kravtsov et al (2004) Appendix B

    // here are two parameters that Kravtsov et al keep fixed, alpha gives the best fit to the Gnedin data
    const double alpha = 6.0;
    const double Tvir = 1e4;

    // calculate the filtering mass
    const double a = 1.0 / (1.0 + Zcurr);
    const double a_on_a0 = a / run_params->a0;
    const double a_on_ar = a / run_params->ar;

    if(a <= run_params->a0) {
        f_of_a = 3.0 * a / ((2.0 + alpha) * (5.0 + 2.0 * alpha)) * pow(a_on_a0, alpha);
    } else if((a > run_params->a0) && (a < run_params->ar)) {
        f_of_a =
            (3.0 / a) * run_params->a0 * run_params->a0 * (1.0 / (2.0 + alpha) - 2.0 * pow(a_on_a0, -0.5) / (5.0 + 2.0 * alpha)) +
            a * a / 10.0 - (run_params->a0 * run_params->a0 / 10.0) * (5.0 - 4.0 * pow(a_on_a0, -0.5));
    } else {
        f_of_a =
            (3.0 / a) * (run_params->a0 * run_params->a0 * (1.0 / (2.0 + alpha) - 2.0 * pow(a_on_a0, -0.5) / (5.0 + 2.0 * alpha)) +
                         (run_params->ar * run_params->ar / 10.0) * (5.0 - 4.0 * pow(a_on_ar, -0.5)) - (run_params->a0 * run_params->a0 / 10.0) * (5.0 -
                                                                                                   4.0 / sqrt(a_on_a0)
                                                                                                   ) +
                         a * run_params->ar / 3.0 - (run_params->ar * run_params->ar / 3.0) * (3.0 - 2.0 / sqrt(a_on_ar)));
    }

    /* Jeans mass in units of 10^10 Msun/h (Kravtsov+2004 Appendix B). */
    const double Mjeans = KRAVTSOV04_MJEANS_0 / sqrt(run_params->Omega) * KRAVTSOV04_MU_NEG1PT5;
    const double Mfiltering = Mjeans * pow(f_of_a, 1.5);

    /* Characteristic mass corresponding to a halo virial temperature of 10^4 K. */
    const double Vchar = sqrt(Tvir / TVIR_VCHAR_COEFF);
    const double omegaZ = run_params->Omega * (CUBE(1.0 + Zcurr) / (run_params->Omega * CUBE(1.0 + Zcurr) + run_params->OmegaLambda));
    const double xZ = omegaZ - 1.0;
    /* Bryan & Norman (1998) overdensity criterion for Delta_c at redshift z. */
    const double deltacritZ = 18.0 * M_PI * M_PI + BN98_DELTA_LIN * xZ - BN98_DELTA_QUAD * xZ * xZ;
    const double HubbleZ = run_params->Hubble * sqrt(run_params->Omega * CUBE(1.0 + Zcurr) + run_params->OmegaLambda);

    const double Mchar = Vchar * Vchar * Vchar / (run_params->G * HubbleZ * sqrt(0.5 * deltacritZ));

    /* Use the larger of the two filtering masses (Gnedin 2000 / Kravtsov+2004). */
    const double mass_to_use = dmax(Mfiltering, Mchar);
    const double modifier = 1.0 / CUBE(1.0 + GNEDIN_FILTER_COEFF * (mass_to_use / galaxies[gal].Mvir));

    return modifier;

}

// ============================================================================
// Actually adding the infalling gas to the halo
// ============================================================================

/*
 * add_infall_to_hot -- add infallingGas to the central galaxy's hot reservoir.
 *
 * When infallingGas < 0 (halo lost mass), first draws from EjectedMass, then
 * from the hot/CGM reservoir with a metal-weighted draw.  Routes positive
 * infall to CGMgas (Regime 0) or HotGas (Regime 1) when CGMrecipeOn is set,
 * otherwise always to HotGas.
 */
void add_infall_to_hot(const int gal, double infallingGas, struct GALAXY *galaxies,
                       const struct params *run_params)
{
    float metallicity;

    // if the halo has lost mass, subtract baryons from the ejected mass first
    if(infallingGas < 0.0 && galaxies[gal].EjectedMass > 0.0) {
        metallicity = get_metallicity(galaxies[gal].EjectedMass, galaxies[gal].MetalsEjectedMass);
        dust_move(&galaxies[gal].EjectedDust, galaxies[gal].EjectedMass, -infallingGas, NULL);
        galaxies[gal].MetalsEjectedMass += infallingGas*metallicity;
        if(galaxies[gal].MetalsEjectedMass < 0.0) galaxies[gal].MetalsEjectedMass = 0.0;

        galaxies[gal].EjectedMass += infallingGas;
        if(galaxies[gal].EjectedMass < 0.0) {
            infallingGas = galaxies[gal].EjectedMass;
            galaxies[gal].EjectedMass = galaxies[gal].MetalsEjectedMass = 0.0;
            galaxies[gal].EjectedDust = 0.0;
        } else {
            infallingGas = 0.0;
        }
    }

    if(run_params->CGMrecipeOn == 1) {
        if(galaxies[gal].Regime == 0) {
            // CGM-regime: use CGMgas reservoir

            // if the halo has lost mass, subtract from CGM metals first
            // the lost gas takes its dust (mode 2 dust can sit in gas with no gas-phase metals)
            if(infallingGas < 0.0) dust_move(&galaxies[gal].CGMDust, galaxies[gal].CGMgas, -infallingGas, NULL);
            if(infallingGas < 0.0 && galaxies[gal].MetalsCGMgas > 0.0) {
                metallicity = get_metallicity(galaxies[gal].CGMgas, galaxies[gal].MetalsCGMgas);
                galaxies[gal].MetalsCGMgas += infallingGas*metallicity;
                if(galaxies[gal].MetalsCGMgas < 0.0) galaxies[gal].MetalsCGMgas = 0.0;
            }

            // add (subtract) the ambient (enriched) infalling gas to the CGM
            galaxies[gal].CGMgas += infallingGas;
            if(galaxies[gal].CGMgas < 0.0) galaxies[gal].CGMgas = galaxies[gal].MetalsCGMgas = galaxies[gal].CGMDust = 0.0;

        } else {
            // Hot-ICM-regime: use HotGas reservoir

            // if the halo has lost mass, subtract from hot metals first
            // the lost gas takes its dust (mode 2 dust can sit in gas with no gas-phase metals)
            if(infallingGas < 0.0) dust_move(&galaxies[gal].HotDust, galaxies[gal].HotGas, -infallingGas, NULL);
            if(infallingGas < 0.0 && galaxies[gal].MetalsHotGas > 0.0) {
                metallicity = get_metallicity(galaxies[gal].HotGas, galaxies[gal].MetalsHotGas);
                galaxies[gal].MetalsHotGas += infallingGas*metallicity;
                if(galaxies[gal].MetalsHotGas < 0.0) galaxies[gal].MetalsHotGas = 0.0;
            }

            // add (subtract) the ambient (enriched) infalling gas to the hot component
            galaxies[gal].HotGas += infallingGas;
            if(galaxies[gal].HotGas < 0.0) galaxies[gal].HotGas = galaxies[gal].MetalsHotGas = galaxies[gal].HotDust = 0.0;
        }
    } else {
        // Original SAGE behavior: use HotGas reservoir
        
        // if the halo has lost mass, subtract hot metals mass next, then the hot gas
        // the lost gas takes its dust (mode 2 dust can sit in gas with no gas-phase metals)
        if(infallingGas < 0.0) dust_move(&galaxies[gal].HotDust, galaxies[gal].HotGas, -infallingGas, NULL);
        if(infallingGas < 0.0 && galaxies[gal].MetalsHotGas > 0.0) {
            metallicity = get_metallicity(galaxies[gal].HotGas, galaxies[gal].MetalsHotGas);
            galaxies[gal].MetalsHotGas += infallingGas*metallicity;
            if(galaxies[gal].MetalsHotGas < 0.0) galaxies[gal].MetalsHotGas = 0.0;
        }

        // add (subtract) the ambient (enriched) infalling gas to the central galaxy hot component
        galaxies[gal].HotGas += infallingGas;
        if(galaxies[gal].HotGas < 0.0) galaxies[gal].HotGas = galaxies[gal].MetalsHotGas = galaxies[gal].HotDust = 0.0;
    }
}