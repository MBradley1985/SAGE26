/*
 * model_infall.c -- baryon infall, satellite stripping, and reionisation.
 *
 * Implements four routines called from evolve_galaxies() each timestep:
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
#include "model_starformation_and_feedback.h"
#include "model_cooling_heating.h"
#include "model_darksage_sf.h"
#include "model_darksage_instability.h"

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
 * do_reionization() for low-mass haloes.  Satellite ejected gas and ICS
 * are moved to the central here; satellite stripping (strip_from_satellite)
 * and the addition of the infall to the central (add_infall_to_hot) are
 * called per substep from evolve_galaxies().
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
                // the satellite's own halo) and is now being brought in.  Each
                // parcel is booked once, at the first snapshot after infall (the
                // satellite's ICS is zeroed below and satellites never gain new
                // ICS), so ICS that a progenitor group built in-situ is re-booked
                // as accreted when its group falls in.
                galaxies[centralgal].ICS_accrete += galaxies[i].ICS;
                // Inherit the satellite's mass-weighted deposit-time accumulator
                galaxies[centralgal].ICS_sum_mt += galaxies[i].ICS_sum_mt;
                // Zero out satellite's history (absorbed into central's accretion channel)
                galaxies[i].ICS_disrupt = 0.0;
                galaxies[i].ICS_accrete = 0.0;
                galaxies[i].ICS_sum_mt = 0.0;
                // the ICS history goes with the ICS (SaveFullICS)
                move_ics_history(&galaxies[centralgal], &galaxies[i], run_params);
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
            // the part from lost subhaloes goes with the ICS
            galaxies[centralgal].ICS_lost += galaxies[i].ICS_lost;
            galaxies[i].ICS_lost = 0.0;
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
        galaxies[centralgal].ICS_lost = 0.0;
        if(run_params->SaveFullICS) {
            for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
                galaxies[centralgal].SFHMassICSDisrupt[snap] = galaxies[centralgal].SFHMassICSAccrete[snap] = 0.0f;
                galaxies[centralgal].MHMetalsICSDisrupt[snap] = galaxies[centralgal].MHMetalsICSAccrete[snap] = 0.0f;
            }
        }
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
 * Called once per substep from evolve_galaxies().  The excess is the
 * satellite's baryons above reionization_modifier * BaryonFrac * Mvir; it is
 * taken from the satellite's hot-phase reservoir (CGMgas in Regime 0, HotGas
 * in Regime 1; no fallback between them).  Each call removes
 * excess * (1 - exp(-dt / t_strip)), with dt = dT / nsteps and
 * t_strip = Rvir / Vvir of the satellite.  As in SAGE, Rvir and Vvir are
 * refreshed only when Mvir grows (core_build_model.c), so for a satellite
 * losing mass this is 1 / (10 H(z)) at its last growth, roughly at infall.  The fractions
 * multiply to 1 - exp(-dT / t_strip) per snapshot for any nsteps and compose
 * across snapshots, so the stripping depends only on elapsed time, not on the
 * substep count or the snapshot spacing.  (SAGE removed excess / nsteps,
 * about 64% of the excess per snapshot whatever its length.)  Cold-gas ram
 * pressure is separate: ram_pressure_strip_cold_gas().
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

    const double excess = satBaryons - reionization_modifier * run_params->BaryonFrac * galaxies[gal].Mvir;
    const double dt = galaxies[gal].dT / nsteps;
    double strip_fraction = 1.0;   /* no dynamical time to wait for: the whole excess goes */
    if(galaxies[gal].Rvir > 0.0 && galaxies[gal].Vvir > 0.0) {
        const double t_strip = galaxies[gal].Rvir / galaxies[gal].Vvir;   /* satellite's t_dyn at its last Mvir growth [code time] */
        strip_fraction = 1.0 - exp(-dt / t_strip);
    }
    double strippedGas = excess * strip_fraction;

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

        // Credit exactly the metals debited above (they differ from
        // strippedGas * metallicity when the metallicity cap engages).
        if(give_to_cgm) {
            galaxies[centralgal].CGMgas       += strippedGas;
            galaxies[centralgal].MetalsCGMgas += strippedGasMetals;
        } else {
            galaxies[centralgal].HotGas       += strippedGas;
            galaxies[centralgal].MetalsHotGas += strippedGasMetals;
        }
    }
}

/* DarkSAGEMode 1: remove `mass` of cold gas from the outermost annuli inwards, as ram pressure
 * truncates the disc from outside.  Only DiscGas is changed here; the caller re-syncs the annulus
 * metals, dust and hydrogen phases to the bulk reservoirs afterwards. */
static void remove_outer_annulus_gas(struct GALAXY *g, double mass)
{
    for(int i = N_BINS - 1; i >= 0 && mass > 0.0; i--) {
        if(g->DiscGas[i] <= 0.0f) continue;
        const double take = (mass < g->DiscGas[i]) ? mass : g->DiscGas[i];
        g->DiscGas[i] = (take < g->DiscGas[i]) ? (float)(g->DiscGas[i] - take) : 0.0f;
        mass -= take;
    }
}

/* DarkSAGEMode 2-3: Gunn & Gott per annulus, as DarkSage's ram_pressure_stripping() with
 * RamPressureOn = 1.  An annulus is emptied where P_ram >= 2 pi G Sigma_disc Sigma_gas, with
 * Sigma_disc counting the disc stars only when the gas and stellar discs are coplanar; if the
 * innermost annulus goes, all the gas goes; otherwise an annulus is shielded by the satellite's
 * own hot gas unless the satellite's cold gas and stars outweigh it or the annulus lies beyond
 * the hot gas (<r^2> = R2_hot_av).  Returns the gas removed and its metals and dust. */
static double ram_pressure_strip_annuli(struct GALAXY *s, const double P_ram, double *metals_out,
                                        double *dust_out, const struct params *run_params)
{
    const int coplanar = darksage_discs_coplanar(s);
    const double sat_hot = s->HotGas + s->CGMgas;
    double mass = 0.0, metals = 0.0, dust = 0.0;

    for(int i = 0; i < N_BINS; i++) {
        const double r_in = s->DiscRadii[i], r_out = s->DiscRadii[i+1];
        const double area = M_PI * (r_out * r_out - r_in * r_in);
        if(area <= 0.0 || s->DiscGas[i] <= 0.0f) continue;
        const double sigma_gas = s->DiscGas[i] / area;
        const double sigma_disc = sigma_gas + (coplanar ? s->DiscStars[i] / area : 0.0);
        const double P_grav = 2.0 * M_PI * run_params->G * sigma_disc * sigma_gas;
        if(P_ram < P_grav) continue;

        const int strip_all = (i == 0);
        const double r_ann2 = 0.5 * (r_out * r_out + r_in * r_in);
        if(!strip_all && !((s->ColdGas + s->StellarMass) > sat_hot || r_ann2 > s->R2_hot_av)) continue;

        for(int k = (strip_all ? 0 : i); k <= (strip_all ? N_BINS - 1 : i); k++) {
            mass += s->DiscGas[k];
            metals += s->DiscGasMetals[k];
            dust += s->DiscDust[k];
            s->DiscGas[k] = s->DiscGasMetals[k] = s->DiscDust[k] = 0.0f;
            s->DiscH2[k] = s->DiscHI[k] = 0.0f;
        }
        if(strip_all) break;
    }
    *metals_out = metals;
    *dust_out = dust;
    return mass;
}

/* Smallest move of the ram-pressure truncation radius that strips gas again,
 * in disc scale lengths (well above float rounding of the stored radius). */
#define RPS_RATCHET_TOL 1.0e-6

/* Mass fraction of an exponential disc inside x = r / r_d. */
static double exp_disc_mass_inside(const double x)
{
    return 1.0 - (1.0 + x) * exp(-x);
}

/*
 * ram_pressure_strip_cold_gas -- RamPressureStrippingOn: strip cold gas from a
 * satellite by the ram pressure of its host's hot-phase gas (Gunn & Gott 1972).
 *
 * Physical setup:
 *   The medium is all of the host central's hot-phase gas, each reservoir in
 *   the profile its cooling recipe assumes: HotGas as the singular isothermal
 *   sphere rho = HotGas / (4 pi Rvir r^2) of the hot-halo recipe, and CGMgas
 *   as the Carr et al. (2023) alpha = 1.4 power law of the CGM recipe
 *   (cgm_gas_density()).  A CGM-regime host therefore strips through its CGM,
 *   and a hot-regime host through its HotGas plus any residual CGM.  Both are
 *   evaluated at the satellite's physical distance r from the central (no
 *   stripping beyond Rvir).  The ram pressure is P_ram = rho v^2, with v the
 *   satellite's velocity relative to the central.
 *
 * Restoring pressure, by disc model:
 *   DarkSAGEMode 0 and 1 -- the bulk disc.  The satellite's cold gas and disc
 *   stars are exponential discs with the common scale radius
 *   r_d = DiskScaleRadius, so 2 pi G Sigma_disc(r) Sigma_gas(r) =
 *   P0 exp(-2 r / r_d), with P0 = 2 pi G Sigma_gas,0 (Sigma_gas,0 + Sigma_*,0).
 *   Gas beyond x_s = r_s / r_d = 0.5 ln(P0 / P_ram) is stripped (all of it if
 *   P_ram >= P0).  The truncation is a ratchet, RamPressureRadius = x_t: the
 *   gas left inside x_t fills the truncated disc, so its central surface
 *   density is ColdGas / (2 pi r_d^2 m(x_t)), with m(x) the mass fraction of
 *   an exponential disc inside x, and only the gas between x_s and x_t is
 *   removed, ColdGas * (1 - m(x_s) / m(x_t)), when x_s < x_t.  At fixed
 *   pressure a second call removes nothing, so the stripping does not depend
 *   on the substep count.  A ratchet of 0 means the whole disc went, so cold
 *   gas found later is a new, untruncated disc.  In DarkSAGEMode 1 the gas leaves the outermost
 *   annuli, which are then re-synced to the bulk (metals, dust, H2, HI), so
 *   mode 1 stays identical to DarkSAGEMode 0.
 *   DarkSAGEMode 2 and 3 -- the annuli, whose discs set the radii: Gunn & Gott
 *   per annulus as DarkSage does (ram_pressure_strip_annuli()).  A stripped
 *   annulus is empty, so repeated calls at the same pressure strip nothing.
 *
 * Destination:
 *   As in DarkSage, the stripped gas joins the satellite's own hot-phase
 *   reservoir (CGMgas in Regime 0, HotGas otherwise), from which
 *   strip_from_satellite() passes the baryon excess to the central.
 *
 * References:
 *   - Gunn & Gott (1972), ApJ 176, 1 -- the ram-pressure stripping criterion.
 *   - DarkSage (Stevens et al. 2016), ram_pressure_stripping(): the same
 *     criterion per annulus, with the host's hot gas.
 *
 * Invariants:
 *   Gas, metals and dust are moved, not created; ColdGas >= 0; with
 *   DarkSAGEMode the annuli still sum to the bulk reservoirs.
 */
void ram_pressure_strip_cold_gas(const int centralgal, const int gal, struct GALAXY *galaxies,
                                 const struct params *run_params)
{
    struct GALAXY *s = &galaxies[gal];
    const struct GALAXY *c = &galaxies[centralgal];
    const double r_d = s->DiskScaleRadius;

    if(s->ColdGas <= 0.0 || c->HotGas + c->CGMgas <= 0.0 || c->Rvir <= 0.0) return;

    /* Step 1: ram pressure of the host's hot-phase gas at the satellite's position:
     * HotGas in the isothermal profile, CGMgas in the Carr et al. (2023) profile */
    const double r = darksage_satellite_radius(c, s, run_params);
    if(r <= 0.0 || r > c->Rvir) return;
    double v2 = 0.0;
    for(int k = 0; k < 3; k++) {
        const double dv = s->Vel[k] - c->Vel[k];
        v2 += dv * dv;
    }
    const double rho_hot = (c->HotGas > 0.0) ? c->HotGas / (4.0 * M_PI * c->Rvir * r * r) : 0.0;
    const double rho_cgm = cgm_gas_density(c, r);
    const double P_ram = (rho_hot + rho_cgm) * v2;
    if(P_ram <= 0.0) return;

    /* Step 2: the gas stripped (and, from the annuli, its metals and dust) */
    double stripped, metals, dust;
    const int annuli = (run_params->DarkSAGEMode >= 2);
    if(annuli) {
        stripped = ram_pressure_strip_annuli(s, P_ram, &metals, &dust, run_params);
        if(stripped <= 0.0) return;
        /* annuli emptied: all the cold gas goes (the float ColdGas and annulus sum differ by rounding) */
        double left = 0.0;
        for(int i = 0; i < N_BINS; i++) left += s->DiscGas[i];
        if(left <= 0.0 || stripped > s->ColdGas) stripped = s->ColdGas;
    } else {
        if(r_d <= 0.0) return;
        /* central restoring pressure of the (possibly already truncated) exponential disc;
         * a ratchet of 0 means the whole disc was stripped, so any cold gas
         * held now arrived since and forms a new, untruncated disc */
        const int truncated = (s->RamPressureRadius > 0.0f);
        const double x_t = s->RamPressureRadius;
        const double m_t = truncated ? exp_disc_mass_inside(x_t) : 1.0;
        if(m_t <= 0.0) return;
        const double area = 2.0 * M_PI * r_d * r_d;
        const double sigma_gas0 = s->ColdGas / (area * m_t);
        const double disc_stars = s->StellarMass - s->BulgeMass;
        const double sigma_star0 = (disc_stars > 0.0) ? disc_stars / area : 0.0;
        const double P0 = 2.0 * M_PI * run_params->G * sigma_gas0 * (sigma_gas0 + sigma_star0);

        /* stripping radius, and the gas between it and the old truncation */
        const double x_s = (P_ram >= P0) ? 0.0 : 0.5 * log(P0 / P_ram);
        /* the tolerance stops float rounding of the stored radius and ColdGas
         * from stripping a sliver again at the same pressure */
        if(truncated && x_s >= x_t - RPS_RATCHET_TOL) return;
        s->RamPressureRadius = (float)x_s;   /* recorded even if the gas removed rounds to zero */
        stripped = s->ColdGas * (1.0 - exp_disc_mass_inside(x_s) / m_t);
        if(stripped <= 0.0) return;
        if(stripped > s->ColdGas) stripped = s->ColdGas;
        metals = (stripped >= s->ColdGas) ? s->MetalsColdGas
               : get_metallicity(s->ColdGas, s->MetalsColdGas) * stripped;
        dust = (s->ColdGas > 0.0) ? s->ColdDust * (stripped / s->ColdGas) : 0.0;
    }
    if(metals > s->MetalsColdGas) metals = s->MetalsColdGas;
    if(dust > s->ColdDust) dust = s->ColdDust;

    /* Step 3: move the gas, its metals and dust to the satellite's hot-phase reservoir */
    const int to_cgm = (run_params->CGMrecipeOn == 1 && s->Regime == 0);
    float *hot_gas    = to_cgm ? &s->CGMgas       : &s->HotGas;
    float *hot_metals = to_cgm ? &s->MetalsCGMgas : &s->MetalsHotGas;
    float *hot_dust   = to_cgm ? &s->CGMDust      : &s->HotDust;
    if(stripped >= s->ColdGas) {
        /* all of it: move exactly what the reservoir holds, so no metals or dust are lost or made */
        stripped = s->ColdGas;
        metals = s->MetalsColdGas;
        dust = s->ColdDust;
        s->ColdGas = s->MetalsColdGas = 0.0f;
        s->ColdDust = 0.0f;
    } else {
        s->ColdGas -= stripped;
        s->MetalsColdGas -= metals;
        s->ColdDust -= dust;
        if(s->MetalsColdGas < 0.0f) s->MetalsColdGas = 0.0f;
        if(s->ColdDust < 0.0f) s->ColdDust = 0.0f;
    }
    *hot_gas += stripped;
    *hot_metals += metals;
    *hot_dust += dust;
    clamp_phases_to_hydrogen(s);

    /* Step 4: keep the annuli consistent with the bulk reservoirs */
    if(run_params->DarkSAGEMode == 1) {
        remove_outer_annulus_gas(s, (s->ColdGas > 0.0f) ? stripped : HUGE_VAL);   /* none left: all of it */
    }
    if(run_params->DarkSAGEMode >= 1) {
        darksage_sync_disc_metals(gal, galaxies, run_params);   /* gas and star metals, and dust */
        darksage_sync_disc_phases(gal, galaxies);
    }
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