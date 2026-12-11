/*
 * model_cooling_heating.h -- public interface for cooling and AGN heating.
 *
 * Declares the regime-aware cooling entry points (hot-halo and CGM modes),
 * gas-deposition helpers, and the AGN radio-mode heating functions used by
 * evolve_galaxies() in core_build_model.c.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

    #include "core_allvars.h"

    /* functions in model_cooling_heating.c */
    extern double cooling_recipe(const int gal, const double dt, struct GALAXY *galaxies, const struct params *run_params);
    extern double cooling_recipe_regime_aware(const int gal, const double dt, struct GALAXY *galaxies, const struct params *run_params);
    /* density of g's CGMgas at radius r in the Carr et al. (2023) profile of the CGM recipe */
    extern double cgm_gas_density(const struct GALAXY *g, const double r);
    extern double cooling_recipe_cgm(const int gal, const double dt, struct GALAXY *galaxies, const struct params *run_params);
    extern double cooling_recipe_hot(const int gal, const double dt, struct GALAXY *galaxies, const struct params *run_params);
    extern void cool_gas_onto_galaxy(const int centralgal, const double coolingGas, struct GALAXY *galaxies);
    extern void darksage_deposit_cooling(const int gal, const double mass, const double metals, const double dust, const int quasi_static,
                                         struct GALAXY *galaxies, const struct params *run_params);
    extern double do_AGN_heating(double coolingGas, const int centralgal, const double dt, const double x, const double rcool,
                                 struct GALAXY *galaxies, const struct params *run_params);
#ifdef __cplusplus
}
#endif
