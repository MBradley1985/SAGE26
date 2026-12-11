/*
 * SATELLITE GAS STRIPPING TESTS
 * 
 * Tests for strip_from_satellite(): environmental gas stripping from
 * satellites on the t_strip timescale.
 * - Stripping criterion (gas exceeds expected for halo mass)
 * - Mass loss rates from stripping
 * - Gas transfer from satellite to central
 * - Environmental quenching
 * - Regime-dependent stripping (CGM vs Hot)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "test_framework.h"
#include "../src/core_allvars.h"
#include "../src/model_misc.h"
#include "../src/model_infall.h"

/* Substep count handed to strip_from_satellite(): it removes the satellite's
 * baryon excess divided by this, so a value > 1 means gradual stripping. */
#define NSTEPS 10

void test_stripping_removes_gas_from_satellite() {
    BEGIN_TEST("Stripping Removes Gas from Satellite");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    // Central galaxy
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.1;
    
    // Satellite with excess gas (will be stripped)
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0;  // Small halo
    galaxies[1].HotGas = 5.0;  // Too much gas for this halo
    galaxies[1].MetalsHotGas = 0.05;
    galaxies[1].StellarMass = 0.5;
    galaxies[1].ColdGas = 0.2;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double initial_sat_hot = galaxies[1].HotGas;
    double initial_cen_hot = galaxies[0].HotGas;
    
    // Apply stripping
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    // Satellite should lose gas
    ASSERT_LESS_THAN(galaxies[1].HotGas, initial_sat_hot,
                    "Satellite hot gas decreased from stripping");
    
    // Central should gain gas
    ASSERT_GREATER_THAN(galaxies[0].HotGas, initial_cen_hot,
                       "Central hot gas increased from stripping");
}

void test_stripping_conserves_mass() {
    BEGIN_TEST("Stripping Conserves Total Gas Mass");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.1;
    
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0;
    galaxies[1].HotGas = 5.0;
    galaxies[1].MetalsHotGas = 0.05;
    galaxies[1].StellarMass = 0.5;
    galaxies[1].ColdGas = 0.2;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double initial_total_hot = galaxies[0].HotGas + galaxies[1].HotGas;
    double initial_total_metals = galaxies[0].MetalsHotGas + galaxies[1].MetalsHotGas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    double final_total_hot = galaxies[0].HotGas + galaxies[1].HotGas;
    double final_total_metals = galaxies[0].MetalsHotGas + galaxies[1].MetalsHotGas;
    
    ASSERT_CLOSE(initial_total_hot, final_total_hot, 1e-5,
                "Total hot gas conserved during stripping");
    ASSERT_CLOSE(initial_total_metals, final_total_metals, 1e-5,
                "Total metals conserved during stripping");
}

void test_regime_dependent_stripping() {
    BEGIN_TEST("Stripping from Correct Reservoir by Regime");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    // Test CGM regime stripping
    {
        struct GALAXY galaxies[2];
        memset(galaxies, 0, sizeof(struct GALAXY) * 2);
        
        galaxies[0].Regime = 0;
        galaxies[0].CGMgas = 5.0;
        galaxies[0].MetalsCGMgas = 0.05;
        
        galaxies[1].Regime = 0;
        galaxies[1].Mvir = 10.0;
        galaxies[1].CGMgas = 3.0;
        galaxies[1].MetalsCGMgas = 0.03;
        galaxies[1].StellarMass = 0.5;
        galaxies[1].ColdGas = 0.2;
        galaxies[1].BlackHoleMass = 0.01;
        galaxies[1].HotGas = 0.0;
        galaxies[1].ICS = 0.0;
        galaxies[1].EjectedMass = 0.0;
        
        double initial_sat_cgm = galaxies[1].CGMgas;
        double initial_sat_hot = galaxies[1].HotGas;
        
        strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
        
        // In CGM regime, should strip from CGMgas, not HotGas
        if(galaxies[1].CGMgas < initial_sat_cgm) {
            ASSERT_EQUAL_FLOAT(galaxies[1].HotGas, initial_sat_hot,
                              "Regime 0: HotGas unchanged, strips from CGM");
        }
    }
    
    // Test Hot regime stripping
    {
        struct GALAXY galaxies[2];
        memset(galaxies, 0, sizeof(struct GALAXY) * 2);
        
        galaxies[0].Regime = 1;
        galaxies[0].HotGas = 10.0;
        galaxies[0].MetalsHotGas = 0.1;
        
        galaxies[1].Regime = 1;
        galaxies[1].Mvir = 10.0;
        galaxies[1].HotGas = 5.0;
        galaxies[1].MetalsHotGas = 0.05;
        galaxies[1].StellarMass = 0.5;
        galaxies[1].ColdGas = 0.2;
        galaxies[1].BlackHoleMass = 0.01;
        galaxies[1].CGMgas = 0.0;
        galaxies[1].ICS = 0.0;
        galaxies[1].EjectedMass = 0.0;
        
        double initial_sat_hot = galaxies[1].HotGas;
        double initial_sat_cgm = galaxies[1].CGMgas;
        
        strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
        
        // In Hot regime, should strip from HotGas
        if(galaxies[1].HotGas < initial_sat_hot) {
            ASSERT_EQUAL_FLOAT(galaxies[1].CGMgas, initial_sat_cgm,
                              "Regime 1: CGMgas unchanged, strips from Hot");
        }
    }
}

void test_no_stripping_if_gas_balanced() {
    BEGIN_TEST("No Stripping if Gas Matches Halo Mass");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.1;
    
    // Satellite with balanced gas
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 100.0;  // Large halo
    galaxies[1].HotGas = 15.0;  // Appropriate for this mass
    galaxies[1].MetalsHotGas = 0.15;
    galaxies[1].StellarMass = 5.0;
    galaxies[1].ColdGas = 1.0;
    galaxies[1].BlackHoleMass = 0.1;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double initial_sat_hot = galaxies[1].HotGas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    // With balanced baryons, minimal or no stripping
    ASSERT_CLOSE(galaxies[1].HotGas, initial_sat_hot, 0.5,
                "Minimal stripping when gas matches halo mass");
}

void test_stripping_transfers_metals() {
    BEGIN_TEST("Stripping Transfers Metals with Gas");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.05;  // 0.5% metallicity
    
    // Satellite with metal-rich gas
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0;
    galaxies[1].HotGas = 5.0;
    galaxies[1].MetalsHotGas = 0.15;  // 3% metallicity (metal-rich)
    galaxies[1].StellarMass = 0.5;
    galaxies[1].ColdGas = 0.2;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double Z_sat_before = get_metallicity(galaxies[1].HotGas, galaxies[1].MetalsHotGas);
    double initial_cen_metals = galaxies[0].MetalsHotGas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    // Central should gain metals
    ASSERT_GREATER_THAN(galaxies[0].MetalsHotGas, initial_cen_metals,
                       "Central gains metals from metal-rich stripped gas");
    
    // Satellite metallicity should stay roughly constant (same reservoir stripped)
    double Z_sat_after = get_metallicity(galaxies[1].HotGas, galaxies[1].MetalsHotGas);
    if(galaxies[1].HotGas > 0.1) {
        ASSERT_CLOSE(Z_sat_after, Z_sat_before, 0.01,
                    "Satellite metallicity preserved during stripping");
    }
}

void test_environmental_quenching() {
    BEGIN_TEST("Gas Stripping Leads to Quenching");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 0;
    galaxies[0].CGMgas = 5.0;
    galaxies[0].MetalsCGMgas = 0.05;
    
    // Satellite with CGM that will be stripped
    galaxies[1].Regime = 0;
    galaxies[1].Mvir = 5.0;
    galaxies[1].CGMgas = 2.0;  // Excess CGM
    galaxies[1].MetalsCGMgas = 0.02;
    galaxies[1].ColdGas = 0.5;  // Still has cold gas for SF
    galaxies[1].MetalsColdGas = 0.01;
    galaxies[1].StellarMass = 1.0;
    galaxies[1].HotGas = 0.0;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    
    double initial_cgm = galaxies[1].CGMgas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    // CGM should be reduced
    if(galaxies[1].CGMgas < initial_cgm) {
        // Loss of CGM reservoir reduces future cooling/gas supply
        ASSERT_LESS_THAN(galaxies[1].CGMgas, initial_cgm * 0.9,
                        "Significant CGM stripping occurred");
        
        // Cold gas remains (not stripped directly)
        ASSERT_CLOSE(galaxies[1].ColdGas, 0.5, 1e-3,
                    "Cold gas not directly stripped (protected in disk)");
    }
}

void test_no_stripping_below_mass_threshold() {
    BEGIN_TEST("No Stripping Below Minimum Gas Mass");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.1;
    
    // Satellite with minimal gas
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0;
    galaxies[1].HotGas = 0.001;  // Tiny amount
    galaxies[1].MetalsHotGas = 0.00001;
    galaxies[1].StellarMass = 1.0;
    galaxies[1].ColdGas = 0.1;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double initial_sat_hot = galaxies[1].HotGas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    // Should strip at most what's available
    ASSERT_TRUE(galaxies[1].HotGas >= 0.0,
               "Hot gas stays non-negative");
    ASSERT_TRUE(galaxies[1].HotGas <= initial_sat_hot,
               "Can't strip more than available");
}

void test_stripping_timescale() {
    BEGIN_TEST("Stripping Occurs Gradually (STEPS Factor)");
    
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;
    
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0;
    galaxies[0].MetalsHotGas = 0.1;
    
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0;
    galaxies[1].HotGas = 5.0;
    galaxies[1].MetalsHotGas = 0.05;
    galaxies[1].StellarMass = 0.5;
    galaxies[1].ColdGas = 0.2;
    galaxies[1].BlackHoleMass = 0.01;
    galaxies[1].ICS = 0.0;
    galaxies[1].EjectedMass = 0.0;
    galaxies[1].CGMgas = 0.0;
    
    double initial_hot = galaxies[1].HotGas;
    
    strip_from_satellite(0, 1, 0.0, NSTEPS, galaxies, &run_params);
    
    double stripped = initial_hot - galaxies[1].HotGas;
    
    // Should strip a fraction per timestep, not all at once
    // (divided by STEPS in code)
    if(stripped > 0.0) {
        ASSERT_LESS_THAN(stripped, initial_hot,
                        "Doesn't strip all gas in one step");
    }
}

/* Helper: strip a satellite's HotGas over `ncalls` substeps of a snapshot split
 * into `nsteps`, and return the HotGas remaining. The satellite's only baryon
 * reservoir is HotGas, so the whole excess sits in it. */
static double strip_hotgas(int nsteps, int ncalls) {
    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(struct GALAXY) * 2);

    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.CGMrecipeOn = 0;
    run_params.BaryonFrac = 0.17;
    run_params.ReionizationOn = 0;

    galaxies[0].Regime = 1;
    galaxies[1].Mvir = 10.0;           // BF*Mvir = 1.7
    galaxies[1].HotGas = 5.0;          // excess = 3.3
    galaxies[1].MetalsHotGas = 0.05;

    for(int i = 0; i < ncalls; i++) {
        strip_from_satellite(0, 1, 0.0, nsteps, galaxies, &run_params);
    }
    return galaxies[1].HotGas;
}

void test_stripping_removes_excess_over_nsteps() {
    BEGIN_TEST("One substep strips excess/nsteps");

    const double excess0 = 5.0 - 0.17 * 10.0;      // 3.3
    const double hot = strip_hotgas(NSTEPS, 1);

    // A single substep removes exactly 1/nsteps of the current baryon excess.
    ASSERT_CLOSE(5.0 - excess0 / NSTEPS, hot, 1e-5,
                 "Strips exactly excess/nsteps in one substep");
}

void test_stripping_converges_to_baryon_floor() {
    BEGIN_TEST("Repeated stripping decays towards BF*Mvir");

    const double h_few  = strip_hotgas(NSTEPS, 1);
    const double h_many = strip_hotgas(NSTEPS, 50);

    // Each call re-measures the excess, so the gas decays geometrically towards
    // the BF*Mvir floor and never crosses it.
    ASSERT_LESS_THAN(h_many, h_few, "More substeps leave less HotGas");
    ASSERT_GREATER_THAN(h_many, 1.7 - 1e-4, "Never strips below the BF*Mvir floor");
    ASSERT_CLOSE(1.7, h_many, 0.05, "Converges onto the BF*Mvir floor");
}

/* Metal totals are sums of a few floats of O(0.1). */
static const double STRIP_METAL_TOL = 1e-6;

void test_stripping_conserves_metals_at_metallicity_cap() {
    /*
     * Asserts: stripping conserves metals even when the satellite's metals
     *          exceed its gas, so that get_metallicity caps Z at 1.
     *
     * Setup: a hot-regime satellite with HotGas = 0.1, MetalsHotGas = 0.5 and
     *        a large baryon excess, stripped in one substep.
     *
     * Physical reason: the central must receive exactly the metals the
     *        satellite loses.  The debit is capped at the satellite's metals
     *        and the gas at its hot gas; crediting strippedGas * Z instead
     *        would give the central only 0.1 of the 0.5 removed.
     */
    BEGIN_TEST("Stripping conserves metals when Z is capped at 1");

    struct GALAXY galaxies[2];
    memset(galaxies, 0, sizeof(galaxies));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.CGMrecipeOn = 1;
    run_params.BaryonFrac = 0.17;

    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0f;
    galaxies[0].MetalsHotGas = 0.1f;
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 1.0f;
    galaxies[1].HotGas = 0.1f;
    galaxies[1].MetalsHotGas = 0.5f;
    galaxies[1].StellarMass = 2.0f;
    const double metals_before = galaxies[0].MetalsHotGas + galaxies[1].MetalsHotGas;

    strip_from_satellite(0, 1, 0.0, 1, galaxies, &run_params);

    ASSERT_CLOSE(metals_before, galaxies[0].MetalsHotGas + galaxies[1].MetalsHotGas, STRIP_METAL_TOL,
                 "Metals conserved by stripping");
}

/* Sums of a few float masses of O(1). */
static const double STRIP_MODE_TOL = 1e-6;

/* A hot-regime satellite with a baryon excess, its own t_dyn = Rvir / Vvir, and dT. */
static void setup_mode_satellite(struct GALAXY *galaxies, struct params *run_params, const int mode)
{
    memset(galaxies, 0, 2 * sizeof(struct GALAXY));
    memset(run_params, 0, sizeof(*run_params));
    run_params->CGMrecipeOn = 1;
    run_params->BaryonFrac = 0.17;
    run_params->StrippingMode = mode;
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 10.0f;
    galaxies[1].Regime = 1;
    galaxies[1].Mvir = 10.0f;            /* baryon floor 1.7 */
    galaxies[1].HotGas = 3.0f;
    galaxies[1].StellarMass = 0.5f;      /* excess 3.5 - 1.7 = 1.8 */
    galaxies[1].Rvir = 0.1f;
    galaxies[1].Vvir = 100.0f;           /* t_dyn = 1e-3 code units */
    galaxies[1].dT = 1.0e-3;             /* one dynamical time */
}

void test_stripping_mode1_independent_of_substeps() {
    /*
     * Asserts: with StrippingMode 1 the gas stripped over one snapshot is the
     *          same for 1 and 4 substeps and equals excess * (1 - exp(-dT/t)).
     *
     * Setup: excess 1.8, t_dyn = dT; one call with nsteps = 1, and four calls
     *        with nsteps = 4 on a fresh copy.
     *
     * Physical reason: each substep removes 1 - exp(-dt/t) of the current
     *        excess, and only stripping changes the excess here, so the
     *        fractions multiply to 1 - exp(-dT/t) = 0.632 for any substep
     *        count.  (Mode 0 gives 100% for 1 substep and 68% for 4.)
     */
    BEGIN_TEST("StrippingMode 1: stripping independent of the substep count");

    struct GALAXY g1[2], g4[2], m1[2], m4[2];
    struct params rp1, rp4, rm1, rm4;
    setup_mode_satellite(g1, &rp1, 1);
    setup_mode_satellite(g4, &rp4, 1);
    setup_mode_satellite(m1, &rm1, 0);
    setup_mode_satellite(m4, &rm4, 0);

    strip_from_satellite(0, 1, 0.0, 1, g1, &rp1);
    strip_from_satellite(0, 1, 0.0, 1, m1, &rm1);
    for(int k = 0; k < 4; k++) {
        strip_from_satellite(0, 1, 0.0, 4, g4, &rp4);
        strip_from_satellite(0, 1, 0.0, 4, m4, &rm4);
    }

    const double expected = 1.8 * (1.0 - exp(-1.0));
    ASSERT_CLOSE(expected, 3.0 - g1[1].HotGas, STRIP_MODE_TOL, "1 substep: excess * (1 - e^-1)");
    ASSERT_CLOSE(expected, 3.0 - g4[1].HotGas, STRIP_MODE_TOL, "4 substeps: the same");
    ASSERT_TRUE(fabs((3.0 - m1[1].HotGas) - (3.0 - m4[1].HotGas)) > 0.1, "Mode 0 differs between 1 and 4 substeps");
}

/* A satellite of a hot host, inside Rvir and moving through its hot gas. */
static void setup_rps_satellite(struct GALAXY *galaxies, struct params *run_params, const double v_rel)
{
    memset(galaxies, 0, 2 * sizeof(struct GALAXY));
    memset(run_params, 0, sizeof(*run_params));
    run_params->CGMrecipeOn = 1;
    run_params->StrippingMode = 2;
    run_params->G = 43.0071;             /* (Mpc/h) (km/s)^2 / (1e10 Msun/h) */
    run_params->BoxSize = 100.0;
    run_params->AA[0] = 1.0;
    galaxies[0].Regime = 1;
    galaxies[0].HotGas = 1000.0f;        /* 1e13 Msun/h of hot gas */
    galaxies[0].Rvir = 1.0f;
    galaxies[1].Regime = 1;
    galaxies[1].Pos[0] = 0.5f;           /* r = 0.5 Mpc/h */
    galaxies[1].Vel[0] = (float)v_rel;
    galaxies[1].ColdGas = 1.0f;
    galaxies[1].MetalsColdGas = 0.01f;
    galaxies[1].StellarMass = 2.0f;
    galaxies[1].DiskScaleRadius = 0.005f;
    galaxies[1].RamPressureRadius = -1.0f;
}

void test_ram_pressure_ratchet() {
    /*
     * Asserts: ram pressure strips part of a satellite's cold gas into its own
     *          hot gas, conserving gas and metals, and a second call at the
     *          same pressure strips nothing more (the truncation ratchet).
     *
     * Setup: a 1e10 Msun/h gas disc (r_d = 5 kpc/h) with 2e10 Msun/h of disc
     *        stars, 0.5 Mpc/h from the centre of a 1e13 Msun/h hot halo,
     *        moving at 1000 km/s; and the same at 1e5 km/s.
     *
     * Physical reason: the outer disc, where 2 pi G Sigma_disc Sigma_gas falls
     *        below rho v^2, is removed; the remaining disc is truncated at
     *        r_s, so the same pressure cannot strip it again.  A very high
     *        pressure exceeds the central restoring pressure and strips all.
     */
    BEGIN_TEST("StrippingMode 2: ram pressure strips once per pressure, conserving mass");

    struct GALAXY g[2];
    struct params rp;
    setup_rps_satellite(g, &rp, 1000.0);
    ram_pressure_strip_cold_gas(0, 1, g, &rp);
    const double cold_after_one = g[1].ColdGas;
    ASSERT_TRUE(cold_after_one > 0.0 && cold_after_one < 1.0, "Part of the cold gas is stripped");
    ASSERT_CLOSE(1.0, g[1].ColdGas + g[1].HotGas, STRIP_MODE_TOL, "Gas conserved (to the satellite's hot gas)");
    ASSERT_CLOSE(0.01, g[1].MetalsColdGas + g[1].MetalsHotGas, STRIP_MODE_TOL, "Metals conserved");
    ASSERT_TRUE(g[1].RamPressureRadius > 0.0f, "Truncation radius recorded");

    ram_pressure_strip_cold_gas(0, 1, g, &rp);
    ASSERT_CLOSE(cold_after_one, g[1].ColdGas, STRIP_MODE_TOL, "Same pressure again: nothing more stripped");

    setup_rps_satellite(g, &rp, 1.0e5);
    ram_pressure_strip_cold_gas(0, 1, g, &rp);
    ASSERT_TRUE(g[1].ColdGas == 0.0f, "Overwhelming pressure strips all the cold gas");
}

void test_ram_pressure_in_cgm_host() {
    /*
     * Asserts: a satellite of a CGM-regime host (CGMgas, no HotGas) is ram-
     *          pressure stripped through the host's CGM, and the stripped gas
     *          goes to the satellite's CGMgas when the satellite is Regime 0.
     *
     * Setup: as test_ram_pressure_ratchet, but the host holds 1000 of CGMgas
     *        and no HotGas, and both galaxies are Regime 0.
     *
     * Physical reason: the medium is all of the host's hot-phase gas, the CGM
     *        in its Carr et al. (2023) profile; the satellite's stripped gas
     *        joins the reservoir its own regime uses.
     */
    BEGIN_TEST("StrippingMode 2: ram pressure through a CGM-regime host");

    struct GALAXY g[2];
    struct params rp;
    setup_rps_satellite(g, &rp, 1000.0);
    g[0].HotGas = 0.0f;
    g[0].CGMgas = 1000.0f;
    g[0].Regime = 0;
    g[1].Regime = 0;
    ram_pressure_strip_cold_gas(0, 1, g, &rp);

    ASSERT_TRUE(g[1].ColdGas < 1.0f, "Cold gas stripped by the host's CGM");
    ASSERT_CLOSE(1.0, g[1].ColdGas + g[1].CGMgas, STRIP_MODE_TOL, "Stripped gas joins the satellite's CGMgas");
    ASSERT_EQUAL_FLOAT(0.0, g[1].HotGas, "Nothing goes to the satellite's HotGas");
}

int main() {
    BEGIN_TEST_SUITE("Satellite Gas Stripping");

    test_stripping_removes_gas_from_satellite();
    test_stripping_conserves_mass();
    test_regime_dependent_stripping();
    test_no_stripping_if_gas_balanced();
    test_stripping_transfers_metals();
    test_environmental_quenching();
    test_no_stripping_below_mass_threshold();
    test_stripping_timescale();
    test_stripping_removes_excess_over_nsteps();
    test_stripping_converges_to_baryon_floor();
    test_stripping_conserves_metals_at_metallicity_cap();
    test_stripping_mode1_independent_of_substeps();
    test_ram_pressure_ratchet();
    test_ram_pressure_in_cgm_host();

    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();

    return TEST_EXIT_CODE();
}
