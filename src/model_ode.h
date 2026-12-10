/*
 * model_ode.h -- coupled ODE integration of the baryon cycle (ODEModeOn = 1).
 *
 * With ODEModeOn = 1 the continuous processes of one snapshot interval
 * (infall, stripping, reincorporation, hot and CGM cooling, AGN radio
 * accretion and heating, star formation, supernova feedback, recycling and
 * metal enrichment) are solved together as one system of ordinary
 * differential equations for all galaxies of a halo, instead of being applied
 * one after another in fixed substeps. Discrete events (mergers, disruption,
 * disc instability) happen once per snapshot, before the solve, following
 * SHARK (Lagos et al. 2018, Sec. 4.4.13). See docs/developer/ODE_MODE_DESIGN.md.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include "core_allvars.h"

    /*
     * Layout of one galaxy's slice of the ODE state vector. Slot s of a halo
     * occupies y[s * ODE_NVAR + var]. Masses are in code units (10^10 Msun/h);
     * the accumulators integrate a rate over the solve and are used only for
     * output (SFR, outflow rate, radio accretion, cooling and heating power).
     */
    enum ode_var {
        ODE_COLD = 0,      /* ColdGas */
        ODE_STARS,         /* StellarMass (disc + bulge; only the disc forms stars here) */
        ODE_HOT,           /* HotGas */
        ODE_CGM,           /* CGMgas */
        ODE_EJECTED,       /* EjectedMass */
        ODE_BH,            /* BlackHoleMass */
        ODE_Z_COLD,        /* MetalsColdGas */
        ODE_Z_STARS,       /* MetalsStellarMass */
        ODE_Z_HOT,         /* MetalsHotGas */
        ODE_Z_CGM,         /* MetalsCGMgas */
        ODE_Z_EJECTED,     /* MetalsEjectedMass */
        ODE_ACC_SF,        /* stars formed, before recycling (SfrDisk) */
        ODE_ACC_REHEAT,    /* SN-reheated cold gas (OutflowRate) */
        ODE_ACC_RADIO,     /* radio-mode BH accretion (RadioModeBHaccretionMass) */
        ODE_ACC_COOL_E,    /* 0.5 * mdot_cool * Vvir^2 (Cooling) */
        ODE_ACC_HEAT_E,    /* 0.5 * mdot_heat * Vvir^2 (Heating) */
        ODE_NVAR
    };

    /*
     * Everything the right-hand side needs that does not change during a
     * solve. index[s] is the galaxy index of slot s in galaxies[]; slot 0 is
     * always the central. scratch[s] is a private copy of that galaxy whose
     * evolving fields are overwritten from the state before calling v1.0.0
     * helper functions that read a struct GALAXY (e.g. the H2 fraction), so
     * the real galaxies[] are never touched by the right-hand side.
     */
    struct ode_halo {
        int nslot;                       /* number of galaxies in the system */
        const int *index;                /* galaxy index of each slot; index[0] = central */
        const struct GALAXY *galaxies;   /* fixed properties (Mvir, Rvir, Vvir, Regime, r_heat, ...) */
        struct GALAXY *scratch;          /* one private copy per slot */
        double infall_rate;              /* positive infall onto the central [mass / code time] */
        const double *strip_rate;        /* per slot: satellite-to-central stripping rate; 0 for the central */
        const struct params *run_params;
    };

    /*
     * Rate functions. Each returns the instantaneous rate of the v1.0.0
     * recipe it copies, evaluated on the given state, without changing
     * anything. All rates are in code mass per code time.
     */
    extern double ode_reincorporation_rate(const struct GALAXY *g, const double ejected,
                                           const struct params *run_params);
    extern double ode_cgm_cooling_rate(const struct GALAXY *g, const double cgm, const double metals_cgm,
                                       const struct params *run_params);
    extern void ode_hot_cooling_rates(const struct GALAXY *g, const double hot, const double metals_hot,
                                      const double bh, const struct params *run_params,
                                      double *cool_rate, double *accretion_rate, double *heating_rate);
    extern double ode_sfr(struct GALAXY *scratch, const double cold, const double metals_cold,
                          const double stars, const struct params *run_params);
    extern void ode_feedback_rates(const struct GALAXY *g, const double sfr, const struct params *run_params,
                                   double *reheat_rate, double *eject_rate);

    /* Right-hand side in the form GSL odeiv2 expects; params is a struct ode_halo. */
    extern int ode_rhs(double t, const double y[], double f[], void *params);

    /* Copy the halo's galaxies into / out of the state vector y (length nslot * ODE_NVAR). */
    extern void ode_pack(const struct ode_halo *h, double y[]);
    extern void ode_unpack(const struct ode_halo *h, const double y[], struct GALAXY *galaxies);

    /*
     * Integrate y over dt with GSL's adaptive Cash-Karp RK(4,5) stepper at
     * relative tolerance rel_tol. Returns EXIT_SUCCESS or EXIT_FAILURE.
     */
    extern int ode_integrate(struct ode_halo *h, double y[], const double dt, const double rel_tol);

#ifdef __cplusplus
}
#endif
