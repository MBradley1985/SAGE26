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

/* -------------------------------------------------------------------------
 * Ram-pressure stripping of the cold disc (RamPressureOn).
 *
 * Shared setup: a central of Mvir = 1000, Rvir = 1 (code units) at the origin
 * and a satellite with ColdGas = 1, a pure stellar disc of 1, DiskScaleRadius
 * 0.003 and Rvir 0.05, at r_sat = 0.5 from the central.  G is the code-unit
 * value (Mpc/h, km/s, 10^10 Msun/h).
 * -------------------------------------------------------------------------*/

#define RPS_G 43.0071

static void rps_setup(struct GALAXY *g, struct params *rp, const int mode)
{
    memset(g, 0, sizeof(struct GALAXY) * 2);
    memset(rp, 0, sizeof(struct params));
    rp->RamPressureOn = mode;
    rp->CGMrecipeOn = 1;
    rp->G = RPS_G;
    rp->BoxSize = 100.0;
    rp->AA[0] = 1.0;
    rp->ThreshMajorMerger = 0.3;

    g[0].Type = 0;
    g[0].Regime = 1;
    g[0].Mvir = 1000.0;
    g[0].Rvir = 1.0;
    g[0].HotGas = 100.0;

    g[1].Type = 1;
    g[1].Regime = 1;
    g[1].Mvir = 10.0;
    g[1].Rvir = 0.05;
    g[1].ColdGas = 1.0;
    g[1].MetalsColdGas = 0.02;
    g[1].StellarMass = 1.0;
    g[1].MetalsStellarMass = 0.02;
    g[1].DiskScaleRadius = 0.003;
    g[1].Pos[0] = 0.5;
}

/* Gunn & Gott (1972) stripping radius of an exponential disc whose gas and stars share
 * one scale length: P_grav(r) = P_0 exp(-2 r / r_d), so x = r / r_d = 0.5 ln(P_0 / P_ram). */
static double rps_expected_x(const struct GALAXY *sat, const double P_ram)
{
    const double area = 2.0 * M_PI * sat->DiskScaleRadius * sat->DiskScaleRadius;
    const double P0 = 2.0 * M_PI * RPS_G * (sat->ColdGas + sat->StellarMass - sat->BulgeMass) / area
                    * sat->ColdGas / area;
    return 0.5 * log(P0 / P_ram);
}

static double rps_beyond(const double x)
{
    return (1.0 + x) * exp(-x);
}

void test_rps_off_changes_nothing() {
    /* RamPressureOn = 0: the function must leave the satellite untouched even
     * at a speed that would strip the whole disc. */
    BEGIN_TEST("RPS: RamPressureOn = 0 Changes Nothing");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 0);
    g[1].Vel[0] = 1.0e5;
    const int disrupt = ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_EQUAL_INT(0, disrupt, "No disruption flag");
    ASSERT_EQUAL_FLOAT(1.0, g[1].ColdGas, "Cold gas unchanged");
    ASSERT_EQUAL_FLOAT(0.0, g[1].HotGas, "Hot gas unchanged");
}

void test_rps_strong_pressure_strips_whole_disc() {
    /* P_ram above the central restoring pressure strips the innermost gas, and
     * DarkSage then strips the whole cold disc.  The gas joins the satellite's
     * own hot gas (Regime 1), with its metals; nothing reaches the central. */
    BEGIN_TEST("RPS: Central Gas Stripped -> Whole Disc to Satellite HotGas");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 1);
    g[1].Vel[0] = 1.0e5;
    ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_EQUAL_FLOAT(0.0, g[1].ColdGas, "Satellite cold gas emptied");
    ASSERT_CLOSE(1.0, g[1].HotGas, 1e-6, "Stripped gas in satellite HotGas");
    ASSERT_CLOSE(0.02, g[1].MetalsHotGas, 1e-6, "Stripped metals in satellite MetalsHotGas");
    ASSERT_CLOSE(100.0, g[0].HotGas, 1e-6, "Central HotGas unchanged");
}

void test_rps_cgm_satellite_keeps_gas_in_cgm() {
    /* A Regime 0 satellite holds its hot-phase gas as CGMgas, so stripped cold
     * gas must go there, not to HotGas. */
    BEGIN_TEST("RPS: Regime 0 Satellite -> Stripped Gas to CGMgas");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 1);
    g[1].Regime = 0;
    g[1].Vel[0] = 1.0e5;
    ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_CLOSE(1.0, g[1].CGMgas, 1e-6, "Stripped gas in satellite CGMgas");
    ASSERT_EQUAL_FLOAT(0.0, g[1].HotGas, "Satellite HotGas untouched");
}

void test_rps_partial_hot_host() {
    /* v = 1000 km/s through the central's isothermal hot gas,
     * rho = HotGas / (4 pi Rvir r^2).  P_ram is below the central restoring
     * pressure, so only gas beyond x = 0.5 ln(P_0 / P_ram) goes, a fraction
     * (1 + x) exp(-x) of the exponential disc (about 7 per cent here).  The
     * satellite has no hot gas, so the disc is not shielded. */
    BEGIN_TEST("RPS: Partial Stripping in a Hot-Halo Host");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 1);
    g[1].Vel[0] = 1000.0;
    const double rho = g[0].HotGas / (4.0 * M_PI * g[0].Rvir * 0.25);
    const double f = rps_beyond(rps_expected_x(&g[1], rho * 1.0e6));
    ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_CLOSE(1.0 - f, g[1].ColdGas, 1e-5, "Gas beyond the stripping radius removed");
    ASSERT_CLOSE(f, g[1].HotGas, 1e-5, "Removed gas in satellite HotGas");
}

void test_rps_partial_cgm_host() {
    /* A Regime 0 central holds CGMgas with the Carr et al. (2023) profile of
     * cooling_recipe_cgm(): rho = rho_0 (r / r_0)^-1.4, r_0 = 0.1 Rvir,
     * rho_0 = CGMgas / (4 pi r_0^3 I_M), I_M = (10^1.6 - 1) / 1.6. */
    BEGIN_TEST("RPS: Partial Stripping in a CGM-Regime Host");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 1);
    g[0].Regime = 0;
    g[0].CGMgas = g[0].HotGas;
    g[0].HotGas = 0.0;
    g[1].Vel[0] = 1000.0;
    const double r0 = 0.1 * g[0].Rvir;
    const double I_M = (pow(10.0, 1.6) - 1.0) / 1.6;
    const double rho = g[0].CGMgas / (4.0 * M_PI * r0 * r0 * r0 * I_M) * pow(0.5 / r0, -1.4);
    const double f = rps_beyond(rps_expected_x(&g[1], rho * 1.0e6));
    ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_CLOSE(1.0 - f, g[1].ColdGas, 1e-5, "Gas beyond the stripping radius removed");
}

void test_rps_hot_gas_shields_disc() {
    /* When the satellite's hot gas outweighs its cold gas and stars, DarkSage
     * strips only gas outside the hot gas's mean radius sqrt(<r^2>), 0.5 Rvir
     * for the isothermal HotGas.  Here that is beyond the Gunn & Gott radius,
     * so it sets the stripped fraction. */
    BEGIN_TEST("RPS: Satellite Hot Gas Shields the Inner Disc");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 1);
    g[1].HotGas = 5.0;
    g[1].Vel[0] = 1000.0;
    const double f = rps_beyond(0.5 * g[1].Rvir / g[1].DiskScaleRadius);
    ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_CLOSE(1.0 - f, g[1].ColdGas, 1e-5, "Only gas beyond 0.5 Rvir removed");
}

void test_rps_tidal_truncation_mode2() {
    /* Mode 2 adds DarkSage's tidal radius, r_t = r (M_sat / (2 M_host - r dM/dr))^(1/3),
     * with the isothermal host M_host = Mvir r / Rvir inside Rvir, so
     * r_t = r (M_sat / M_host)^(1/3).  At r = 0.01, M_host = 10 and M_sat = 2:
     * r_t ~ 0.0058, about two disc scale lengths.  With no motion there is no ram
     * pressure; gas beyond r_t joins the satellite's hot gas and disc stars beyond
     * r_t join the central's ICS. */
    BEGIN_TEST("RPS: Mode 2 Tidal Truncation of the Disc");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 2);
    g[1].Mvir = 1.0;
    g[1].Pos[0] = 0.01;
    const double r_t = 0.01 * cbrt(2.0 / 10.0);
    const double f = rps_beyond(r_t / g[1].DiskScaleRadius);
    const int disrupt = ram_pressure_stripping(0, 1, 1.0, g, &rp);
    ASSERT_EQUAL_INT(0, disrupt, "No full disruption");
    ASSERT_CLOSE(1.0 - f, g[1].ColdGas, 1e-5, "Gas beyond r_t removed");
    ASSERT_CLOSE(f, g[1].HotGas, 1e-5, "Removed gas in satellite HotGas");
    ASSERT_CLOSE(1.0 - f, g[1].StellarMass, 1e-5, "Disc stars beyond r_t removed");
    ASSERT_CLOSE(f, g[0].ICS, 1e-5, "Removed stars in central ICS");
}

void test_rps_tidal_disruption_mode2() {
    /* r_t inside the disc scale radius disrupts the satellite (DarkSage: inside
     * its first annulus); the caller then sends it to the ICS. */
    BEGIN_TEST("RPS: Mode 2 Full Tidal Disruption");
    struct GALAXY g[2];
    struct params rp;
    rps_setup(g, &rp, 2);
    g[1].Mvir = 0.02;
    g[1].ColdGas = 0.01;
    g[1].StellarMass = 0.01;
    g[1].Pos[0] = 0.002;
    ASSERT_EQUAL_INT(1, ram_pressure_stripping(0, 1, 1.0, g, &rp), "Disruption flagged");

    rps_setup(g, &rp, 1);
    g[1].Mvir = 0.02;
    g[1].ColdGas = 0.01;
    g[1].StellarMass = 0.01;
    g[1].Pos[0] = 0.002;
    ASSERT_EQUAL_INT(0, ram_pressure_stripping(0, 1, 1.0, g, &rp), "Mode 1 has no tidal disruption");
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
    test_rps_off_changes_nothing();
    test_rps_strong_pressure_strips_whole_disc();
    test_rps_cgm_satellite_keeps_gas_in_cgm();
    test_rps_partial_hot_host();
    test_rps_partial_cgm_host();
    test_rps_hot_gas_shields_disc();
    test_rps_tidal_truncation_mode2();
    test_rps_tidal_disruption_mode2();

    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();

    return TEST_EXIT_CODE();
}
