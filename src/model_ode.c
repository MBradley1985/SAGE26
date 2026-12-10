/*
 * model_ode.c -- coupled ODE integration of the baryon cycle (ODEModeOn = 1).
 *
 * Placeholder: every function returns zero or does nothing, so that the
 * tests in tests/test_ode_mode.c compile and can be seen to fail before the
 * physics is written. See docs/developer/ODE_MODE_DESIGN.md.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "core_allvars.h"
#include "model_ode.h"

double ode_reincorporation_rate(const struct GALAXY *g, const double ejected, const struct params *run_params)
{
    (void)g; (void)ejected; (void)run_params;
    return 0.0;
}

double ode_cgm_cooling_rate(const struct GALAXY *g, const double cgm, const double metals_cgm,
                            const struct params *run_params)
{
    (void)g; (void)cgm; (void)metals_cgm; (void)run_params;
    return 0.0;
}

void ode_hot_cooling_rates(const struct GALAXY *g, const double hot, const double metals_hot,
                           const double bh, const struct params *run_params,
                           double *cool_rate, double *accretion_rate, double *heating_rate)
{
    (void)g; (void)hot; (void)metals_hot; (void)bh; (void)run_params;
    *cool_rate = *accretion_rate = *heating_rate = 0.0;
}

double ode_sfr(struct GALAXY *scratch, const double cold, const double metals_cold,
               const double stars, const struct params *run_params)
{
    (void)scratch; (void)cold; (void)metals_cold; (void)stars; (void)run_params;
    return 0.0;
}

void ode_feedback_rates(const struct GALAXY *g, const double sfr, const struct params *run_params,
                        double *reheat_rate, double *eject_rate)
{
    (void)g; (void)sfr; (void)run_params;
    *reheat_rate = *eject_rate = 0.0;
}

int ode_rhs(double t, const double y[], double f[], void *params)
{
    (void)t; (void)y;
    const struct ode_halo *h = (const struct ode_halo *)params;
    for(int i = 0; i < h->nslot * ODE_NVAR; i++) f[i] = 0.0;
    return 0;
}

void ode_pack(const struct ode_halo *h, double y[])
{
    for(int i = 0; i < h->nslot * ODE_NVAR; i++) y[i] = 0.0;
}

void ode_unpack(const struct ode_halo *h, const double y[], struct GALAXY *galaxies)
{
    (void)h; (void)y; (void)galaxies;
}

int ode_integrate(struct ode_halo *h, double y[], const double dt, const double rel_tol)
{
    (void)h; (void)y; (void)dt; (void)rel_tol;
    return EXIT_SUCCESS;
}
