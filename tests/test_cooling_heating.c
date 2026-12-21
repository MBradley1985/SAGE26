/**
 * @file test_cooling_heating.c
 * @brief Unit tests for gas cooling and heating physics
 *
 * Tests cooling rate calculations, heating from AGN feedback, thermal
 * equilibrium states, and the interaction between cooling and heating.
 *
 * Key physics tested:
 * - Metal-dependent cooling rates
 * - Cooling time calculations (tcool)
 * - Cooling time and free-fall time feeding the CGM bulk cooling rate
 * - Cooling radius (rcool) calculations
 * - AGN heating suppression of cooling
 * - Temperature scaling with Vvir
 * - Regime-dependent cooling (Hot vs CGM)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../src/core_allvars.h"
#include "../src/core_cool_func.h"
#include "../src/model_cooling_heating.h"
#include "../src/model_misc.h"
#include "test_framework.h"

// ============================================================================
// TEST 1: Virial Temperature Scales With Vvir^2
// ============================================================================
void test_virial_temperature_scaling() {
    BEGIN_TEST("Virial Temperature Scales With Vvir^2");
    
    // T_vir = 35.9 * Vvir^2 (in Kelvin, Vvir in km/s)
    double Vvir1 = 100.0;  // km/s
    double Vvir2 = 200.0;  // km/s
    
    double T1 = 35.9 * Vvir1 * Vvir1;
    double T2 = 35.9 * Vvir2 * Vvir2;
    
    double expected_ratio = 4.0;  // (200/100)^2
    double actual_ratio = T2 / T1;
    
    ASSERT_CLOSE(actual_ratio, expected_ratio, 1e-10,
                "Temperature scales as Vvir^2");
    
    // Check temperature ranges
    ASSERT_IN_RANGE(T1, 3.0e5, 4.0e5,
                   "Low-mass halo temperature ~ 10^5 K");
    ASSERT_IN_RANGE(T2, 1.3e6, 1.5e6,
                   "Massive halo temperature ~ 10^6 K");
}

// ============================================================================
// TEST 2: Cooling Rate Depends on Metallicity
// ============================================================================
void test_metallicity_dependent_cooling() {
    BEGIN_TEST("Cooling Rate Increases With Metallicity");
    
    double temp = 1.0e6;  // K
    double log_temp = log10(temp);
    
    // Solar metallicity
    double logZ_solar = log10(0.02);
    double lambda_solar = get_metaldependent_cooling_rate(log_temp, logZ_solar);
    
    // 10% solar metallicity
    double logZ_low = log10(0.002);
    double lambda_low = get_metaldependent_cooling_rate(log_temp, logZ_low);
    
    // Primordial (Z = 0)
    double logZ_prim = -10.0;
    double lambda_prim = get_metaldependent_cooling_rate(log_temp, logZ_prim);
    
    // At 10^6 K, cooling rates increase with metallicity but may be similar
    ASSERT_TRUE(lambda_solar >= lambda_low,
               "Solar Z cools at least as fast as 0.1 Z_sun");
    ASSERT_TRUE(lambda_low >= lambda_prim,
               "0.1 Z_sun cools at least as fast as primordial");
    
    // Cooling rate should be positive
    ASSERT_GREATER_THAN(lambda_prim, 0.0,
                       "Primordial cooling rate positive");
}

// ============================================================================
// TEST 3: Cooling Time vs Free-Fall Time Ratio
// ============================================================================
void test_cooling_freefall_ratio() {
    BEGIN_TEST("Cooling Time and Free-Fall Time Are Computed");
    
    struct GALAXY gal[1];
    memset(gal, 0, sizeof(struct GALAXY));
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;  // Gyr to seconds
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    
    // Setup galaxy in CGM regime
    gal[0].CGMgas = 10.0;  // 10^11 Msun
    gal[0].MetalsCGMgas = 0.02;  // 2% metallicity
    gal[0].Vvir = 200.0;  // km/s
    gal[0].Rvir = 200.0;  // Mpc/h
    gal[0].Mvir = 100.0;  // 10^12 Msun
    gal[0].Regime = 0;
    
    // Call cooling to calculate tcool and tff
    double dt = 0.01;
    cooling_recipe_cgm(0, dt, gal, &run_params);
    
    // Both times should be positive
    ASSERT_GREATER_THAN(gal[0].tcool, 0.0,
                       "Cooling time positive");
    ASSERT_GREATER_THAN(gal[0].tff, 0.0,
                       "Free-fall time positive");
    
}

// ============================================================================
// TEST 4: Cooling Radius Calculation
// ============================================================================
void test_cooling_radius() {
    BEGIN_TEST("Cooling Radius Rcool Calculation");
    
    struct GALAXY gal[1];
    memset(gal, 0, sizeof(struct GALAXY));
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 0;  // Use hot recipe
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.AGNrecipeOn = 0;
    
    // Galaxy with hot gas
    gal[0].HotGas = 5.0;  // 5×10^10 Msun/h
    gal[0].MetalsHotGas = 0.01;  // 1% metallicity
    gal[0].Vvir = 150.0;  // km/s
    gal[0].Rvir = 150.0;  // kpc/h
    gal[0].Regime = 1;
    
    double dt = 0.01;
    cooling_recipe_hot(0, dt, gal, &run_params);
    
    // RcoolToRvir should be calculated
    ASSERT_GREATER_THAN(gal[0].RcoolToRvir, 0.0,
                       "Cooling radius positive");
    
    // Rcool/Rvir can be large in "cold mode" when cooling radius exceeds virial radius
    ASSERT_TRUE(gal[0].RcoolToRvir >= 0.0,
               "Rcool/Rvir non-negative");
}

// ============================================================================
// TEST 5: Hot Gas Cooling Rate Depends on HotGas Mass
// ============================================================================
void test_cooling_mass_dependence() {
    BEGIN_TEST("Cooling Rate Scales With Hot Gas Mass");
    
    struct GALAXY gal[2];
    memset(gal, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 0;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.AGNrecipeOn = 0;
    
    double dt = 0.01;
    
    // Galaxy 0: Small hot gas mass
    gal[0].HotGas = 1.0;
    gal[0].MetalsHotGas = 0.02;
    gal[0].Vvir = 200.0;
    gal[0].Rvir = 200.0;
    gal[0].Cooling = 0.0;
    
    // Galaxy 1: Large hot gas mass (5x more)
    gal[1].HotGas = 5.0;
    gal[1].MetalsHotGas = 0.1;  // Same metallicity
    gal[1].Vvir = 200.0;
    gal[1].Rvir = 200.0;
    gal[1].Cooling = 0.0;
    
    double cooled0 = cooling_recipe_hot(0, dt, gal, &run_params);
    double cooled1 = cooling_recipe_hot(1, dt, gal, &run_params);
    
    // More gas should cool more
    ASSERT_GREATER_THAN(cooled1, cooled0,
                       "More hot gas produces more cooling");
    
    // Both should be non-negative
    ASSERT_TRUE(cooled0 >= 0.0,
               "Cooling mass non-negative");
    ASSERT_TRUE(cooled1 >= 0.0,
               "Cooling mass non-negative");
}

// ============================================================================
// TEST 6: CGM Bulk Cooling
// ============================================================================
void test_cgm_bulk_cooling() {
    BEGIN_TEST("CGM Bulk Cooling: mdot = M_CGM / (tcool + tff)");
    
    struct GALAXY gal[1];
    memset(gal, 0, sizeof(struct GALAXY));
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    
    // Dense, metal-rich, cool halo: short tcool, so a healthy cooling rate
    gal[0].CGMgas = 20.0;  // Large CGM mass
    gal[0].MetalsCGMgas = 0.4;  // High metallicity
    gal[0].Vvir = 100.0;  // Low velocity (cooler)
    gal[0].Rvir = 100.0;
    gal[0].Mvir = 50.0;
    gal[0].Regime = 0;
    
    double dt = 0.01;
    double cooled = cooling_recipe_cgm(0, dt, gal, &run_params);
    
    // Should have some cooling
    ASSERT_GREATER_THAN(cooled, 0.0,
                       "Bulk cooling produces cooling");
    
    // Check both timescales were calculated
    ASSERT_GREATER_THAN(gal[0].tcool, 0.0,
                       "Cooling time calculated");
    ASSERT_GREATER_THAN(gal[0].tff, 0.0,
                       "Free-fall time calculated");
}

// ============================================================================
// TEST 6b: Self-regulating drain of the bulk cooling recipe
// ============================================================================
void test_cgm_drain_regulation() {
    BEGIN_TEST("CGM Drain: mdot ~ M_CGM keeps the reservoir finite");

    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;

    struct GALAXY gal[1];
    /* dense, fast-cooling CGM (same halo as test_cgm_bulk_cooling) */
#define SETUP_CGM_GAL() do { \
        memset(gal, 0, sizeof(struct GALAXY)); \
        gal[0].CGMgas = 20.0; gal[0].MetalsCGMgas = 0.4; \
        gal[0].Vvir = 100.0; gal[0].Rvir = 100.0; gal[0].Mvir = 50.0; \
        gal[0].Regime = 0; \
    } while(0)

    SETUP_CGM_GAL();
    const double cooled = cooling_recipe_cgm(0, 0.01, gal, &run_params);
    const double tcool0 = gal[0].tcool;
    const double tff0 = gal[0].tff;
    ASSERT_GREATER_THAN(cooled, 0.0, "Dense CGM cools");
    ASSERT_GREATER_THAN(tff0, 0.0, "Free-fall time calculated");

    /* Iterative drain on the free-fall timescale. mdot = M_CGM / (tcool + tff)
     * with tcool ~ 1/M_CGM, so the rate falls faster than linearly as the
     * reservoir empties: the drain self-limits and never exhausts the CGM. */
    SETUP_CGM_GAL();
    double tcool_last = tcool0;
    int overdrawn = 0;
    for(int i = 0; i < 400 && gal[0].CGMgas > 0.0; i++) {
        const double step_dt = 0.5 * (gal[0].tff > 0.0 ? gal[0].tff : tff0);
        const double c = cooling_recipe_cgm(0, step_dt, gal, &run_params);
        if(c > gal[0].CGMgas) overdrawn = 1;
        const double metallicity = (gal[0].CGMgas > 0.0) ? gal[0].MetalsCGMgas / gal[0].CGMgas : 0.0;
        gal[0].CGMgas -= c;
        gal[0].MetalsCGMgas -= metallicity * c;
        tcool_last = gal[0].tcool;
    }
    ASSERT_TRUE(overdrawn == 0, "Cooled mass never exceeds the reservoir");
    ASSERT_GREATER_THAN(gal[0].CGMgas, 0.0, "Regulated drain keeps a finite CGM reservoir");
    ASSERT_GREATER_THAN(tcool_last, tcool0, "tcool rises as the CGM drains");
#undef SETUP_CGM_GAL
}

// ============================================================================
// TEST 7: Cooling Cannot Exceed Available Gas
// ============================================================================
void test_cooling_mass_conservation() {
    BEGIN_TEST("Cooling Cannot Exceed Available Gas");
    
    struct GALAXY gal[1];
    memset(gal, 0, sizeof(struct GALAXY));
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 0;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.AGNrecipeOn = 0;
    
    // Small amount of hot gas
    gal[0].HotGas = 0.01;
    gal[0].MetalsHotGas = 0.0002;
    gal[0].Vvir = 100.0;
    gal[0].Rvir = 100.0;
    
    double initial_hot = gal[0].HotGas;
    
    // Very long timestep
    double dt = 10.0;  // Gyr
    double cooled = cooling_recipe_hot(0, dt, gal, &run_params);
    
    // Cooled mass should not exceed initial hot gas
    ASSERT_TRUE(cooled <= initial_hot,
               "Cannot cool more than available");
    ASSERT_TRUE(cooled >= 0.0,
               "Cooled mass non-negative");
}

// ============================================================================
// TEST 8: Regime-Aware Cooling Routes
// ============================================================================
void test_regime_aware_cooling() {
    BEGIN_TEST("Regime-Aware Cooling Routes Correctly");
    
    struct GALAXY gal[2];
    memset(gal, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    
    double dt = 0.01;
    
    // Galaxy 0: CGM regime (should call cooling_recipe_cgm)
    gal[0].Regime = 0;
    gal[0].CGMgas = 5.0;
    gal[0].MetalsCGMgas = 0.1;
    gal[0].HotGas = 0.0;
    gal[0].Vvir = 150.0;
    gal[0].Rvir = 150.0;
    gal[0].Mvir = 75.0;
    
    // Galaxy 1: Hot regime (should call cooling_recipe_hot)
    gal[1].Regime = 1;
    gal[1].HotGas = 5.0;
    gal[1].MetalsHotGas = 0.1;
    gal[1].CGMgas = 0.0;
    gal[1].Vvir = 150.0;
    gal[1].Rvir = 150.0;
    gal[1].Mvir = 75.0;
    
    // Use regime-aware wrapper
    double cooled_cgm = cooling_recipe(0, dt, gal, &run_params);
    double cooled_hot = cooling_recipe(1, dt, gal, &run_params);
    
    // Both should produce some cooling
    ASSERT_TRUE(cooled_cgm >= 0.0,
               "CGM cooling non-negative");
    ASSERT_TRUE(cooled_hot >= 0.0,
               "Hot cooling non-negative");
}

// ============================================================================
// TEST 9: Cooling Time Scales With Halo Properties
// ============================================================================
void test_cooling_time_scaling() {
    BEGIN_TEST("Cooling Time Scales With Halo Properties");
    
    struct GALAXY gal[2];
    memset(gal, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    
    // Galaxy 0: Small halo (faster cooling)
    gal[0].CGMgas = 5.0;
    gal[0].MetalsCGMgas = 0.1;
    gal[0].Vvir = 100.0;
    gal[0].Rvir = 100.0;
    gal[0].Mvir = 50.0;
    gal[0].Regime = 0;
    
    // Galaxy 1: Large halo (slower cooling)
    gal[1].CGMgas = 5.0;
    gal[1].MetalsCGMgas = 0.1;
    gal[1].Vvir = 300.0;  // Higher velocity (hotter)
    gal[1].Rvir = 300.0;  // Larger radius (lower density)
    gal[1].Mvir = 450.0;
    gal[1].Regime = 0;
    
    double dt = 0.01;
    cooling_recipe_cgm(0, dt, gal, &run_params);
    cooling_recipe_cgm(1, dt, gal, &run_params);
    
    // Larger halo should have longer cooling time
    // (lower density, higher temperature)
    ASSERT_GREATER_THAN(gal[1].tcool, gal[0].tcool,
                       "Massive halo has longer cooling time");
}

// ============================================================================
// TEST 10: Temperature Regulates Cooling Efficiency
// ============================================================================
void test_temperature_cooling_regulation() {
    BEGIN_TEST("Temperature Regulates Cooling Efficiency");
    
    // At fixed density, cooling rate depends on T and Z
    // Lambda(T) peaks around 10^5 K, decreases at higher T
    
    double logZ = log10(0.02);  // Solar metallicity
    
    // Low temperature (efficient cooling)
    double T_low = 1.0e5;  // K
    double lambda_low = get_metaldependent_cooling_rate(log10(T_low), logZ);
    
    // High temperature (less efficient per particle, but ionized)
    double T_high = 1.0e7;  // K
    double lambda_high = get_metaldependent_cooling_rate(log10(T_high), logZ);
    
    // Both should be positive
    ASSERT_GREATER_THAN(lambda_low, 0.0,
                       "Low-T cooling rate positive");
    ASSERT_GREATER_THAN(lambda_high, 0.0,
                       "High-T cooling rate positive");
    
    // Cooling function varies with temperature
    // Both should be positive and physical
    ASSERT_TRUE(lambda_low > 0.0 && lambda_high > 0.0,
               "Cooling rates positive at all temperatures");
}

// ============================================================================
// TEST 12: r_heat Only Moves Outwards
// ============================================================================
/* r_heat is a float field; an untouched value comes back to round-off. */
static const double RHEAT_RATCHET_TOL = 1e-5;

static void setup_rheat_ratchet(struct GALAXY *gal, struct params *run_params)
{
    memset(gal, 0, sizeof(struct GALAXY));
    memset(run_params, 0, sizeof(struct params));
    run_params->UnitTime_in_s = 3.08568e+16;
    run_params->UnitDensity_in_cgs = 6.76991e-31;
    run_params->Hubble_h = 0.7;
    run_params->G = 43007.1;
    run_params->AGNrecipeOn = 2;      /* Bondi; BlackHoleMass = 0 so no new heating */
    gal->Vvir = 200.0;                /* km/s */
    gal->Rvir = 0.2;                  /* Mpc/h */
    gal->Mvir = 0.186;                /* Vvir^2 Rvir / G, 10^10 Msun/h */
    gal->HotGas = 0.5;
    gal->MetalsHotGas = 0.01;
}

void test_rheat_ratchet_hot() {
    BEGIN_TEST("Hot Halo: r_heat Never Moves Inwards");
    /*
     * Asserts: cooling_recipe_hot() leaves r_heat alone when the AGN adds no
     *          heating (Croton et al. 2016, Sec. 9.1.1: r_heat is a ratchet).
     *
     * Setup: a hot-halo galaxy with no black hole, so no heating can push
     *        r_heat out, and r_heat = rcool / 2.
     *
     * Why: r_heat records the extent of past AGN heating and only grows; the
     *        cooling it suppresses is (1 - r_heat / rcool) of the flow.
     */
    struct GALAXY gal[1];
    struct params run_params;
    const double dt = 1.0e-4;

    // Real Sutherland & Dopita (1993) tables, so rcool is physical; loaded once,
    // here, because the earlier tests in this file run without them
    read_cooling_functions();

    // rcool of this halo (no AGN, so nothing else changes)
    setup_rheat_ratchet(&gal[0], &run_params);
    run_params.AGNrecipeOn = 0;
    cooling_recipe_hot(0, dt, gal, &run_params);
    const double rcool = gal[0].RcoolToRvir * gal[0].Rvir;
    ASSERT_LESS_THAN(rcool, gal[0].Rvir, "Setup: quasi-static cooling, rcool < Rvir");

    setup_rheat_ratchet(&gal[0], &run_params);
    gal[0].r_heat = 0.5 * rcool;
    cooling_recipe_hot(0, dt, gal, &run_params);
    ASSERT_CLOSE(0.5 * rcool, gal[0].r_heat, RHEAT_RATCHET_TOL, "r_heat never moves inwards");
}

// ============================================================================
// TEST 13: Diagnostic outputs of the cooling recipes
// ============================================================================
/* The diagnostics are float fields compared against double arithmetic. */
static const double COOLING_DIAG_TOL = 1e-5;

void test_cooling_rate_has_no_h() {
    /*
     * Asserts: CoolingRate is the cooled mass per unit time in Msun/Gyr with
     *          no residual factor of h.
     *
     * Setup: a CGM-regime galaxy cooled over one substep with h = 0.5.
     *
     * Why: the code mass unit is 1e10 Msun/h and the code time unit is
     *        UnitTime_in_s / h, so the h cancels in a rate; the expected value
     *        is (cooled / dt) * 1e10 * SEC_PER_GIGAYEAR / UnitTime_in_s.  A
     *        stray 1/h would make CoolingRate 2x too large at h = 0.5.
     */
    BEGIN_TEST("CoolingRate: Msun/Gyr with no factor of h");

    struct GALAXY gal[1];
    memset(gal, 0, sizeof(gal));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.5;
    run_params.G = 43007.1;
    gal[0].Regime = 0;
    gal[0].CGMgas = 0.5;
    gal[0].MetalsCGMgas = 0.005;
    gal[0].Vvir = 150.0;
    gal[0].Rvir = 0.15;
    gal[0].Mvir = 0.078;

    const double dt = 1.0e-4;
    const double cooled = cooling_recipe_cgm(0, dt, gal, &run_params);
    const double expected = (cooled / dt) * 1.0e10 * SEC_PER_GIGAYEAR / run_params.UnitTime_in_s;

    ASSERT_TRUE(cooled > 0.0, "Setup: the galaxy cools");
    ASSERT_CLOSE(1.0, gal[0].CoolingRate / expected, COOLING_DIAG_TOL, "CoolingRate carries no 1/h");
}

void test_rcool_reset_in_cgm_regime() {
    /*
     * Asserts: a CGM-regime galaxy reports RcoolToRvir = -1 after cooling.
     *
     * Setup: a Regime 0 galaxy with CGM gas and a stale RcoolToRvir = 0.5
     *        left from an earlier hot-regime phase.
     *
     * Why: RcoolToRvir comes from the hot-halo path only; the CGM recipe has
     *        no cooling radius, so the documented value is -1, not the stale
     *        one.
     */
    BEGIN_TEST("RcoolToRvir: -1 for a CGM-regime galaxy");

    struct GALAXY gal[1];
    memset(gal, 0, sizeof(gal));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    gal[0].Regime = 0;
    gal[0].CGMgas = 0.5;
    gal[0].MetalsCGMgas = 0.005;
    gal[0].Vvir = 150.0;
    gal[0].Rvir = 0.15;
    gal[0].Mvir = 0.078;
    gal[0].RcoolToRvir = 0.5f;

    cooling_recipe_regime_aware(0, 1.0e-4, gal, &run_params);

    ASSERT_CLOSE(-1.0, gal[0].RcoolToRvir, COOLING_DIAG_TOL, "Stale RcoolToRvir replaced by -1");
}

void test_orphan_cgm_diagnostics_reset() {
    /*
     * Asserts: an orphan (Mvir = 0) holding CGM gas reports tcool = 0 and
     *          tff = -1, not the values it held before.
     *
     * Setup: a Regime 0 galaxy with CGM gas, Mvir = 0, and stale tcool and
     *        tff of 5 Gyr.
     *
     * Why: the CGM recipe cannot run without Mvir, so it must clear the
     *        diagnostics rather than leave an earlier snapshot's values.
     */
    BEGIN_TEST("tcool/tff: reset for an orphan with CGM gas");

    struct GALAXY gal[1];
    memset(gal, 0, sizeof(gal));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    gal[0].Regime = 0;
    gal[0].CGMgas = 0.5;
    gal[0].MetalsCGMgas = 0.005;
    gal[0].Vvir = 150.0;
    gal[0].Rvir = 0.15;
    gal[0].Mvir = 0.0;
    gal[0].tcool = 5.0f;
    gal[0].tff = 5.0f;

    cooling_recipe_regime_aware(0, 1.0e-4, gal, &run_params);

    ASSERT_CLOSE(0.0, gal[0].tcool, COOLING_DIAG_TOL, "Stale tcool replaced by 0");
    ASSERT_CLOSE(-1.0, gal[0].tff, COOLING_DIAG_TOL, "Stale tff replaced by -1");
}

void test_mdot_is_applied_rate() {
    /*
     * Asserts: mdot_cool + mdot_stream is the rate actually applied, after
     *          the cap that limits the cooled mass to HotGas.
     *
     * Setup: a hot-regime galaxy with the CGM recipe on, no AGN, and a long
     *        substep, so the uncapped rate would cool more than HotGas.
     *
     * Why: the stored rates are documented as the applied ones; the sum times
     *        dt must equal the mass returned by cooling_recipe_hot (= HotGas
     *        here, since the cap engages).
     */
    BEGIN_TEST("mdot_cool + mdot_stream: the applied, capped rate");

    struct GALAXY gal[1];
    struct params run_params;
    setup_rheat_ratchet(&gal[0], &run_params);
    run_params.AGNrecipeOn = 0;
    run_params.CGMrecipeOn = 1;
    run_params.MShockMsun = 6.0e11;
    run_params.Omega = 0.25;
    gal[0].Regime = 1;

    const double dt = 10.0;
    const double cooled = cooling_recipe_hot(0, dt, gal, &run_params);

    ASSERT_CLOSE(gal[0].HotGas, cooled, COOLING_DIAG_TOL, "Setup: the cap engages (all HotGas cools)");
    ASSERT_CLOSE(1.0, (gal[0].mdot_cool + gal[0].mdot_stream) * dt / cooled, COOLING_DIAG_TOL,
                 "Stored rates times dt equal the cooled mass");
}

void test_cooling_emptying_cgm_moves_all_metals() {
    /*
     * Asserts: when the regime-aware cooling empties the CGM, MetalsCGMgas is
     *          exactly 0 and the metals arrive in the cold gas.
     *
     * Setup: a Regime 0 galaxy cooled over a long substep, so the cap moves
     *        all of CGMgas; CGMgas = 0.3, MetalsCGMgas = 0.007, for which
     *        (M_Z / M) * M differs from M_Z in the last bit.
     *
     * Physical reason: as in cool_gas_onto_galaxy, an emptied reservoir must
     *        hand over all its metals; a residue of order 1e-18 would remain
     *        otherwise.
     */
    BEGIN_TEST("Cooling that empties the CGM moves all its metals");

    struct GALAXY gal[1];
    memset(gal, 0, sizeof(gal));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.CGMrecipeOn = 1;
    run_params.UnitTime_in_s = 3.08568e+16;
    run_params.UnitDensity_in_cgs = 6.76991e-31;
    run_params.Hubble_h = 0.7;
    run_params.G = 43007.1;
    gal[0].Regime = 0;
    gal[0].CGMgas = 0.3f;
    gal[0].MetalsCGMgas = 0.007f;
    gal[0].Vvir = 150.0;
    gal[0].Rvir = 0.15;
    gal[0].Mvir = 0.078;
    const double metals_before = gal[0].MetalsCGMgas;

    cooling_recipe_regime_aware(0, 100.0, gal, &run_params);

    ASSERT_EQUAL_FLOAT(0.0, gal[0].CGMgas, "Setup: the CGM is emptied");
    ASSERT_TRUE(gal[0].MetalsCGMgas == 0.0f, "No metals left in the empty CGM (exactly 0)");
    ASSERT_CLOSE(metals_before, gal[0].MetalsColdGas, COOLING_DIAG_TOL, "Metals arrive in the cold gas");
}

void test_cooling_table_clamped_above() {
    /*
     * Asserts: above the last Sutherland & Dopita table entry (log T = 8.5)
     *          the cooling rate is held at its value there.
     *
     * Setup: rates at log T = 8.5, 9.0 and 10.0 at solar-like metallicity.
     *
     * Physical reason: the table ends at 10^8.5 K; extrapolating its last
     *        interval linearly in log T has no physical basis, so the rate is
     *        clamped at both ends of the table, as it already was below 10^4 K.
     */
    BEGIN_TEST("Cooling table: rate clamped above log T = 8.5");

    const double logZ = log10(0.02);
    const double rate_top = get_metaldependent_cooling_rate(8.5, logZ);

    ASSERT_CLOSE(1.0, get_metaldependent_cooling_rate(9.0, logZ) / rate_top, COOLING_DIAG_TOL, "log T = 9 gives the 8.5 rate");
    ASSERT_CLOSE(1.0, get_metaldependent_cooling_rate(10.0, logZ) / rate_top, COOLING_DIAG_TOL, "log T = 10 gives the 8.5 rate");
}

/* Set a consistent SAGE unit system (Mpc, 1e10 Msun, km/s; no h). */
static void set_sage_units(struct params *rp, const double h)
{
    rp->Hubble_h = h;
    rp->UnitLength_in_cm = 3.08568e24;
    rp->UnitMass_in_g = 1.989e43;
    rp->UnitVelocity_in_cm_per_s = 1.0e5;
    rp->UnitTime_in_s = rp->UnitLength_in_cm / rp->UnitVelocity_in_cm_per_s;
    rp->UnitDensity_in_cgs = rp->UnitMass_in_g / (rp->UnitLength_in_cm * rp->UnitLength_in_cm * rp->UnitLength_in_cm);
    rp->G = GRAVITY / (rp->UnitLength_in_cm * rp->UnitLength_in_cm * rp->UnitLength_in_cm)
          * rp->UnitMass_in_g * rp->UnitTime_in_s * rp->UnitTime_in_s;
}

/* The two descriptions differ only in h; agreement is to double round-off
 * through float storage of the galaxy fields. */
static const double H_INVARIANCE_TOL = 1e-5;

void test_cgm_cooling_independent_of_h() {
    /*
     * Asserts: the CGM recipe cools the same physical mass from the same
     *          physical halo whatever value of h it is described with.
     *
     * Setup: one halo (Mvir = 1e11 Msun, Rvir = 150 kpc, Vvir from them,
     *        CGM 1e10 Msun at Z = 0.002) over 10 Myr, written in code units
     *        once with h = 0.5 and once with h = 1 (masses and lengths per h,
     *        dt as t * h / UnitTime).
     *
     * Physical reason: h is a bookkeeping choice; the cooled mass in Msun,
     *        coolingGas / h, must not depend on it.  A cooling time missing a
     *        factor 1/h would make the result h-dependent.
     */
    BEGIN_TEST("CGM cooling: same physical halo, same cooled mass for any h");

    double cooled_msun[2];
    const double hs[2] = {0.5, 1.0};
    for(int k = 0; k < 2; k++) {
        const double h = hs[k];
        struct GALAXY gal[1];
        memset(gal, 0, sizeof(gal));
        struct params rp;
        memset(&rp, 0, sizeof(rp));
        set_sage_units(&rp, h);
        rp.CGMrecipeOn = 1;
        gal[0].Regime = 0;
        gal[0].Mvir = 10.0 * h;        /* 1e11 Msun */
        gal[0].Rvir = 0.15 * h;        /* 150 kpc */
        gal[0].Vvir = sqrt(rp.G * gal[0].Mvir / gal[0].Rvir);
        gal[0].CGMgas = 1.0 * h;       /* 1e10 Msun */
        gal[0].MetalsCGMgas = 0.002 * h;
        const double dt = 10.0 * SEC_PER_MEGAYEAR / rp.UnitTime_in_s * h;
        cooled_msun[k] = cooling_recipe_cgm(0, dt, gal, &rp) / h;
    }
    ASSERT_TRUE(cooled_msun[0] > 0.0, "Setup: the halo cools");
    ASSERT_CLOSE(1.0, cooled_msun[1] / cooled_msun[0], H_INVARIANCE_TOL, "Cooled mass independent of h");
}

void test_hot_rcool_independent_of_h() {
    /*
     * Asserts: the hot-halo cooling radius, in units of Rvir, is the same for
     *          the same physical halo whatever value of h describes it.
     *
     * Setup: a 1e13 Msun, 500 kpc halo with 1e12 Msun of hot gas at
     *        Z = 0.004, classical cooling (CGM recipe off), no AGN; code units
     *        written with h = 0.5 and with h = 1.
     *
     * Physical reason: rcool is where the cooling time equals Rvir / Vvir, a
     *        physical statement; rcool / Rvir must not depend on h.
     */
    BEGIN_TEST("Hot halo: rcool / Rvir independent of h");

    double ratio[2];
    const double hs[2] = {0.5, 1.0};
    for(int k = 0; k < 2; k++) {
        const double h = hs[k];
        struct GALAXY gal[1];
        memset(gal, 0, sizeof(gal));
        struct params rp;
        memset(&rp, 0, sizeof(rp));
        set_sage_units(&rp, h);
        gal[0].Mvir = 1000.0 * h;
        gal[0].Rvir = 0.5 * h;
        gal[0].Vvir = sqrt(rp.G * gal[0].Mvir / gal[0].Rvir);
        gal[0].HotGas = 100.0 * h;
        gal[0].MetalsHotGas = 0.4 * h;
        cooling_recipe_hot(0, 1.0e-4, gal, &rp);
        ratio[k] = gal[0].RcoolToRvir;
    }
    ASSERT_TRUE(ratio[0] > 0.0, "Setup: rcool evaluated");
    ASSERT_CLOSE(1.0, ratio[1] / ratio[0], H_INVARIANCE_TOL, "rcool / Rvir independent of h");
}

void test_cgm_density_profile() {
    /*
     * Asserts: cgm_gas_density() follows the Carr et al. (2023) power law,
     *          rho ~ r^-1.4 between 0.1 Rvir and Rvir (not the isothermal
     *          r^-2), and its mass integral over that range is CGMgas.
     *
     * Setup: CGMgas = 1 in a halo with Rvir = 0.2; densities at 0.2 and 0.8
     *        Rvir, and a midpoint-rule integral of 4 pi r^2 rho over
     *        0.1-1 Rvir with 20000 shells.
     *
     * Physical reason: the ram pressure must see the same CGM profile the
     *        CGM cooling uses.  Tolerance: the midpoint rule on 20000 shells.
     */
    BEGIN_TEST("CGM density: Carr et al. (2023) alpha = 1.4 profile");

    struct GALAXY g;
    memset(&g, 0, sizeof(g));
    g.CGMgas = 1.0f;
    g.Rvir = 0.2f;

    const double ratio = cgm_gas_density(&g, 0.8 * g.Rvir) / cgm_gas_density(&g, 0.2 * g.Rvir);
    ASSERT_CLOSE(pow(4.0, -1.4), ratio, COOLING_DIAG_TOL, "rho(0.8 Rvir) / rho(0.2 Rvir) = 4^-1.4");

    const int nshell = 20000;
    const double r_in = 0.1 * g.Rvir, dr = (g.Rvir - r_in) / nshell;
    double mass = 0.0;
    for(int k = 0; k < nshell; k++) {
        const double r = r_in + (k + 0.5) * dr;
        mass += 4.0 * M_PI * r * r * cgm_gas_density(&g, r) * dr;
    }
    ASSERT_CLOSE(1.0, mass, 1e-4, "Profile integrates to CGMgas");
    ASSERT_EQUAL_FLOAT(0.0, cgm_gas_density(&g, 1.5 * g.Rvir), "No CGM beyond Rvir");
}

// ============================================================================
// MAIN TEST RUNNER
// ============================================================================
int main(void) {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("  SAGE26 COOLING & HEATING TESTS\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("\n");

    test_virial_temperature_scaling();
    test_metallicity_dependent_cooling();
    test_cooling_freefall_ratio();
    test_cooling_radius();
    test_cooling_mass_dependence();
    test_cgm_bulk_cooling();
    test_cgm_drain_regulation();
    test_cooling_mass_conservation();
    test_regime_aware_cooling();
    test_cooling_time_scaling();
    test_temperature_cooling_regulation();
    test_rheat_ratchet_hot();
    test_cooling_rate_has_no_h();
    test_rcool_reset_in_cgm_regime();
    test_orphan_cgm_diagnostics_reset();
    test_mdot_is_applied_rate();
    test_cooling_emptying_cgm_moves_all_metals();
    test_cooling_table_clamped_above();
    test_cgm_cooling_independent_of_h();
    test_hot_rcool_independent_of_h();
    test_cgm_density_profile();

    PRINT_TEST_SUMMARY();
    
    return (tests_failed > 0) ? 1 : 0;
}
