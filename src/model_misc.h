/*
 * model_misc.h -- galaxy utilities, plus umbrella include for the physics
 * helper modules that were split out of model_misc.c.
 *
 * Declares galaxy initialisation, disk/bulge size calculations, and small
 * shared helpers, and pulls in model_regimes.h (CGM/FFB classification),
 * model_halo_properties.h (virial properties, concentration), and
 * model_h2_chemistry.h (H2 fraction prescriptions) so existing consumers
 * keep a single include.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

    #include "core_allvars.h"

    #include "model_h2_chemistry.h"
    #include "model_halo_properties.h"
    #include "model_regimes.h"

    /* Cap on the effective supernova coupling eps_eff = FeedbackEjectionEfficiency
     * * f_FIRE, and on the equivalent reheating budget.  2.0 means the feedback
     * energy may not exceed E_FB = m_* eta_SN E_SN, i.e. the entire supernova
     * budget released by the stars driving the outflow; 1.0 would cap it at half.
     * This is an energy-conservation bound rather than a tuning knob. */
    static const double MAX_SN_ENERGY_COUPLING = 2.0;

    /*
     * Divisors for the per-substep Sfr* accumulators.
     *
     * The Sfr* arrays hold STEPS fixed bins but receive one entry per substep, and
     * evolve_galaxies() integrates over SubstepsUsed substeps, which the adaptive scheme
     * and SubstepResolution can push above or below STEPS. Several substeps then land in
     * the same bin, so the bin sum is a sum over *substeps*, and the mean rate across the
     * snapshot is that sum divided by SubstepsUsed. Dividing by STEPS instead reports an
     * SFR scaled by SubstepsUsed / STEPS -- verified on Millennium as exactly 0.5x, 2.0x
     * and 3.0x for SubstepResolution 0.5, 2.0 and 3.0.
     *
     * The ColdGas/metals accumulators are assignments rather than sums, so exactly
     * min(SubstepsUsed, STEPS) distinct bins ever carry a value; that count is their
     * divisor. Both reduce to STEPS when SubstepsUsed == STEPS, which is every run where
     * the adaptive path does not fire, so default output is unchanged.
     */
    static inline int sfr_rate_divisor(const int substeps_used)
    {
        return (substeps_used > 0) ? substeps_used : STEPS;
    }

    static inline int sfr_metallicity_divisor(const int substeps_used)
    {
        const int n = sfr_rate_divisor(substeps_used);
        return (n < STEPS) ? n : STEPS;
    }

    /*
     * Deposit metals (or gas + metals) into a galaxy's hot-phase reservoir,
     * routed by regime: CGMgas when the CGM recipe is active and the galaxy
     * is CGM-regime (Regime == 0), HotGas otherwise. These helpers replace
     * the identical if/else ladder previously repeated at every deposit site;
     * the += operations are unchanged, so results are bit-identical.
     */
    static inline void add_metals_to_hot_reservoir(struct GALAXY *central, const struct params *run_params, const double metals)
    {
        if(run_params->CGMrecipeOn == 1 && central->Regime == 0) {
            central->MetalsCGMgas += metals;
        } else {
            central->MetalsHotGas += metals;
        }
    }

    static inline void add_gas_to_hot_reservoir(struct GALAXY *central, const struct params *run_params, const double gas, const double metals)
    {
        if(run_params->CGMrecipeOn == 1 && central->Regime == 0) {
            central->CGMgas += gas;
            central->MetalsCGMgas += metals;
        } else {
            central->HotGas += gas;
            central->MetalsHotGas += metals;
        }
    }

    /* SAGE26's instantaneous metal yield; DustySAGEMode 2 replaces it with Dusty-SAGE's delayed
     * yields (model_dust.c), so it is 0 there */
    /*
     * ICS history (SaveFullICS): the intracluster stars binned by the snapshot
     * in which they formed, split into the same two channels as ICS_disrupt
     * and ICS_accrete, so the Disrupt bins sum to ICS_disrupt and the Accrete
     * bins to ICS_accrete.
     *
     * move_ics_history -- src's ICS is carried into dst's ICS (in infall_recipe,
     * add_galaxies_together or a disruption): as for ICS_accrete, both of src's
     * channels join dst's Accrete history, and src's histories are cleared.
     */
    static inline void move_ics_history(struct GALAXY *dst, struct GALAXY *src, const struct params *run_params)
    {
        if(!run_params->SaveFullICS) return;
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            dst->SFHMassICSAccrete[snap] += src->SFHMassICSDisrupt[snap] + src->SFHMassICSAccrete[snap];
            src->SFHMassICSDisrupt[snap] = src->SFHMassICSAccrete[snap] = 0.0f;
        }
        if(run_params->SaveFullMH) {
            for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
                dst->MHMetalsICSAccrete[snap] += src->MHMetalsICSDisrupt[snap] + src->MHMetalsICSAccrete[snap];
                src->MHMetalsICSDisrupt[snap] = src->MHMetalsICSAccrete[snap] = 0.0f;
            }
        }
    }

    /*
     * add_stars_to_ics_history -- src's stars are disrupted into dst's ICS: as
     * for ICS_disrupt, src's disk and bulge histories (which sum to its
     * StellarMass) join dst's Disrupt history.  src is not output afterwards,
     * so its stellar histories are left as they are.
     */
    static inline void add_stars_to_ics_history(struct GALAXY *dst, const struct GALAXY *src, const struct params *run_params)
    {
        if(!run_params->SaveFullICS) return;
        for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
            dst->SFHMassICSDisrupt[snap] += src->SFHMassDisk[snap] + src->SFHMassBulge[snap];
        }
        if(run_params->SaveFullMH) {
            for(int snap = 0; snap < run_params->SimMaxSnaps; snap++) {
                dst->MHMetalsICSDisrupt[snap] += src->MHMetalsDisk[snap] + src->MHMetalsBulge[snap];
            }
        }
    }

    static inline double sage26_yield(const struct params *run_params)
    {
        return (run_params->DustySAGEMode == 2) ? 0.0 : run_params->Yield;
    }

    /* DustySAGEMode: dust-to-gas ratio of a reservoir (0 when empty).  Dust moves with gas at this
     * ratio wherever SAGE26 moves gas (Dusty-SAGE). */
    static inline double dust_to_gas(const double gas, const double dust)
    {
        return (gas > 0.0 && dust > 0.0) ? dust / gas : 0.0;
    }

    /* Move the dust carried by `mass` of gas leaving a reservoir of `gas` with *dust_from into
     * *dust_to (NULL: the dust leaves the model with the gas).  Call before the gas moves.
     * Returns the dust moved. */
    static inline double dust_move(float *dust_from, const double gas, const double mass, float *dust_to)
    {
        double d = (mass > 0.0) ? dust_to_gas(gas, *dust_from) * mass : 0.0;
        if(d > *dust_from) d = *dust_from;
        if(d <= 0.0) return 0.0;
        *dust_from -= (float)d;
        if(dust_to != NULL) *dust_to += (float)d;
        return d;
    }

    /* Deposit dust into the hot-phase reservoir the gas goes to (add_gas_to_hot_reservoir()) */
    static inline void add_dust_to_hot_reservoir(struct GALAXY *central, const struct params *run_params, const double dust)
    {
        if(dust <= 0.0) return;
        if(run_params->CGMrecipeOn == 1 && central->Regime == 0) {
            central->CGMDust += dust;
        } else {
            central->HotDust += dust;
        }
    }

    /*
     * SF prescriptions that track molecular gas (H2gas/H1gas): every
     * prescription except 0 (Croton+06 cold-gas threshold) and 2
     * (Somerville+25 cold-gas efficiency). SFprescription is validated to
     * [0, 8] at parameter-read time, so the two-term form is exact.
     */
    static inline int sf_prescription_tracks_h2(const int sfprescription)
    {
        return sfprescription != 0 && sfprescription != 2;
    }

    /* BR06 pressure-based H2 family: 1 (BR06) and 3 (Somerville+25 + BR06). */
    static inline int sf_prescription_is_br06(const int sfprescription)
    {
        return sfprescription == 1 || sfprescription == 3;
    }

    /*
     * Effective supernova energy coupling for the FIRE ejection term.
     *
     * The FIRE branch sets E_FB = eps_halo * f_FIRE * 0.5 * m_* * eta_SN E_SN, so
     * the coupling eps_eff = FeedbackEjectionEfficiency * f_FIRE inherits the FIRE
     * redshift and velocity scaling and is unbounded: at low V_vir and high z it
     * exceeds 2, i.e. the ejection term spends more than the total supernova energy
     * m_* eta_SN E_SN released by the stars that drive it.
     *
     * The coupling is therefore capped at MAX_SN_ENERGY_COUPLING.  This is an
     * energy-conservation bound, not a tuning knob -- it constrains the model to
     * the energy actually available rather than truncating the empirical FIRE
     * mass-loading scaling, which is applied unmodified in eta_reheat.
     */
    static inline double sn_energy_coupling(const double fire_scaling, const struct params *run_params)
    {
        const double eps_eff = run_params->FeedbackEjectionEfficiency * fire_scaling;
        if(eps_eff > MAX_SN_ENERGY_COUPLING) {
            return MAX_SN_ENERGY_COUPLING;
        }
        return eps_eff;
    }

    /*
     * Optional energy-conservation bound on the reheating term.
     *
     * mdot_reheat = eta_reheat * mdot_* carries no energy check of its own: the
     * FIRE scaling is applied unmodified however much energy the resulting
     * outflow would require.  Where the model ejects, the total energy spent is
     * exactly E_FB and is already bounded by sn_energy_coupling(); the residual
     * is the non-ejecting regime (V_vir above the ejection threshold), where the
     * reheating cost 0.5*eta_reheat*V_vir^2 -- the same convention as E_lift --
     * grows linearly with V_vir and is unbounded.
     *
     * The mass loading is therefore capped so that this cost cannot exceed the
     * same MAX_SN_ENERGY_COUPLING budget used for the ejection term.
     */
    static inline double capped_eta_reheat(const double eta_reheat, const double vvir,
                                           const struct params *run_params)
    {
        if(vvir <= 0.0) {
            return eta_reheat;
        }
        const double esn_per_mass = run_params->EtaSNcode * run_params->EnergySNcode;
        const double eta_max = MAX_SN_ENERGY_COUPLING * esn_per_mass / (vvir * vvir);
        return (eta_reheat > eta_max) ? eta_max : eta_reheat;
    }

    /* functions in model_misc.c */
    extern void init_galaxy(const int p, const int halonr, int *galaxycounter, const struct halo_data *halos, struct GALAXY *galaxies, const struct params *run_params);
    extern double get_metallicity(const double gas, const double metals);
    extern double get_disk_radius(const int halonr, const int p, const struct halo_data *halos, const struct GALAXY *galaxies);
    extern double get_bulge_radius(const int p, struct GALAXY *galaxies, const struct params *run_params);
    extern double dmax(const double x, const double y);
    extern int galaxy_store_floats(const struct params *run_params);
    extern void galaxy_attach_store(struct GALAXY *g, float *slot, const struct params *run_params);
    extern float *galaxy_slot(float *store, const int i, const struct params *run_params);
    extern void galaxy_copy(struct GALAXY *dst, float *dst_slot, const struct GALAXY *src, const struct params *run_params);
    extern struct GALAXY *galaxy_array_resize(struct GALAXY *gals, float **store, const int oldmax, const int newmax,
                                              const struct params *run_params);
    extern void update_instability_bulge_radius(const int p, const double delta_mass,
                                     const double old_disk_radius,
                                     struct GALAXY *galaxies, const struct params *run_params);


#ifdef __cplusplus
}
#endif
