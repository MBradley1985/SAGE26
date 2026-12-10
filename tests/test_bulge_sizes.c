/*
 * BULGE SIZE PHYSICS TESTS
 * 
 * Tests for:
 * - Bulge size scaling relations (Shen et al. 2003)
 * - Separate tracking of merger vs instability bulges (Tonini et al. 2016)
 * - Radius evolution during disk instability
 * - Mass-weighted radius combination
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "test_framework.h"
#include "../src/core_allvars.h"
#include "../src/model_misc.h"
#include "../src/model_disk_instability.h"

void test_shen_scaling_relation() {
    BEGIN_TEST("Shen et al. 2003 Scaling Relation");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    run_params.BulgeSizeOn = 1;  // Simple Shen relation
    
    // Test the scaling: log(R/kpc) = 0.56 log(M/Msun) - 5.54
    // For M = 1e11 Msun: log(R) = 0.56 × 11 - 5.54 = 0.62 → R = 4.17 kpc
    
    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    
    // M = 1e11 Msun = 10 × 10^10 Msun/h (with h=0.7) = 14.3 code units
    double M_target_Msun = 1e11;
    gal.BulgeMass = M_target_Msun / (1e10 / run_params.Hubble_h);
    
    double R_bulge = get_bulge_radius(0, &gal, &run_params);
    
    // Expected: R = 4.17 kpc = 0.00417 Mpc/h = 0.00292 Mpc (for h=0.7)
    double expected_R_Mpc_h = 4.17e-3 * run_params.Hubble_h;  // kpc → Mpc/h
    
    ASSERT_CLOSE(expected_R_Mpc_h, R_bulge, 0.05, 
                 "Bulge radius matches Shen+2003 for M=1e11 Msun");
    
    // Test that radius scales as M^0.56
    gal.BulgeMass *= 10.0;  // Increase mass by 10x
    double R_bulge_10x = get_bulge_radius(0, &gal, &run_params);
    
    double expected_ratio = pow(10.0, 0.56);  // = 3.63
    double actual_ratio = R_bulge_10x / R_bulge;
    
    ASSERT_CLOSE(expected_ratio, actual_ratio, 0.05,
                 "Radius scales as M^0.56");
}

void test_two_regime_shen() {
    BEGIN_TEST("Two-Regime Shen Relation (Dwarfs vs Giants)");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    run_params.BulgeSizeOn = 2;  // Two-regime Shen
    
    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    
    // Test low-mass regime (M < 2e10 Msun)
    // log(R/kpc) = 0.14 log(M/Msun) - 1.21
    double M_dwarf_Msun = 1e10;
    gal.BulgeMass = M_dwarf_Msun / (1e10 / run_params.Hubble_h);
    
    double R_dwarf = get_bulge_radius(0, &gal, &run_params);
    
    // Expected: log(R) = 0.14 × 10 - 1.21 = 0.19 → R = 1.55 kpc
    double expected_R_dwarf = 1.55e-3 * run_params.Hubble_h;
    
    ASSERT_CLOSE(expected_R_dwarf, R_dwarf, 0.05,
                 "Dwarf bulge radius in low-mass regime");
    
    // Test high-mass regime (M > 2e10 Msun)
    // log(R/kpc) = 0.56 log(M/Msun) - 5.54
    double M_giant_Msun = 1e11;
    gal.BulgeMass = M_giant_Msun / (1e10 / run_params.Hubble_h);
    
    double R_giant = get_bulge_radius(0, &gal, &run_params);
    
    // Expected: log(R) = 0.56 × 11 - 5.54 = 0.62 → R = 4.17 kpc
    double expected_R_giant = 4.17e-3 * run_params.Hubble_h;
    
    ASSERT_CLOSE(expected_R_giant, R_giant, 0.05,
                 "Giant bulge radius in high-mass regime");
    
    // Different slopes mean ratio changes with mass
    ASSERT_TRUE(R_giant / R_dwarf > 2.0, "Giants have larger radii than dwarfs");
}

void test_tonini_separate_bulges() {
    BEGIN_TEST("Tonini et al. 2016 - Separate Merger/Instability Bulges");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    run_params.BulgeSizeOn = 3;  // Tonini mode
    
    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    
    // Set up a galaxy with both merger and instability bulges
    gal.MergerBulgeMass = 0.3;       // 3e10 Msun/h
    gal.InstabilityBulgeMass = 0.2;  // 2e10 Msun/h
    gal.BulgeMass = 0.5;             // Total
    
    // Set component radii
    gal.MergerBulgeRadius = 0.005;      // 5 kpc/h
    gal.InstabilityBulgeRadius = 0.003; // 3 kpc/h
    gal.DiskScaleRadius = 0.015;        // 15 kpc/h
    
    double R_combined = get_bulge_radius(0, &gal, &run_params);
    
    // Expected: R = (M_merger × R_merger + M_inst × R_inst) / M_total
    //             = (0.3 × 0.005 + 0.2 × 0.003) / 0.5
    //             = (0.0015 + 0.0006) / 0.5 = 0.0042
    double expected_R = (0.3 * 0.005 + 0.2 * 0.003) / 0.5;
    
    ASSERT_CLOSE(expected_R, R_combined, 0.01,
                 "Combined bulge radius is mass-weighted average");
    
    // Merger component should dominate since it's more massive
    ASSERT_TRUE(R_combined > gal.InstabilityBulgeRadius,
               "Combined radius > instability radius (merger-dominated)");
}

void test_instability_bulge_growth() {
    BEGIN_TEST("Instability Bulge Radius Evolution (Tonini eq. 15)");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    run_params.BulgeSizeOn = 3;
    
    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    
    // Initial state
    gal.InstabilityBulgeMass = 0.1;
    gal.InstabilityBulgeRadius = 0.002;  // 2 kpc/h
    gal.DiskScaleRadius = 0.015;         // 15 kpc/h
    
    double M_old = gal.InstabilityBulgeMass;
    double R_old = gal.InstabilityBulgeRadius;
    double old_disk_radius = gal.DiskScaleRadius;

    // Add mass from disk instability
    double delta_mass = 0.05;
    gal.InstabilityBulgeMass += delta_mass;

    update_instability_bulge_radius(0, delta_mass, old_disk_radius, &gal, &run_params);
    
    // Expected: R_new = (R_old × M_old + ΔM × 0.2 × R_disk) / M_new
    double expected_R = (R_old * M_old + delta_mass * 0.2 * gal.DiskScaleRadius) / 
                        (M_old + delta_mass);
    
    ASSERT_CLOSE(expected_R, gal.InstabilityBulgeRadius, 0.01,
                 "Instability bulge radius updates correctly");
    
    // Radius should increase when mass is added
    ASSERT_GREATER_THAN(gal.InstabilityBulgeRadius, R_old,
                       "Bulge radius increases with added mass");
}

void test_zero_mass_bulges() {
    BEGIN_TEST("Zero-Mass Bulge Handling");
    
    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    
    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    
    // Test all modes with zero mass
    for(int mode = 0; mode <= 3; mode++) {
        run_params.BulgeSizeOn = mode;
        gal.BulgeMass = 0.0;
        gal.MergerBulgeMass = 0.0;
        gal.InstabilityBulgeMass = 0.0;
        
        double R = get_bulge_radius(0, &gal, &run_params);
        
        char msg[128];
        snprintf(msg, sizeof(msg), "Mode %d: Zero mass → zero radius", mode);
        ASSERT_EQUAL_FLOAT(0.0, R, msg);
    }
}

void test_disk_radius_after_instability() {
    BEGIN_TEST("Disk Radius Conserved After Instability");

    struct params run_params;
    memset(&run_params, 0, sizeof(struct params));
    run_params.Hubble_h = 0.7;
    run_params.BulgeSizeOn = 3;  // Tonini mode
    run_params.AGNrecipeOn = 0;  // Disable AGN to simplify test
    run_params.G = 43.0;         // Gravitational constant in code units

    // Set up galaxy array (check_disk_instability expects array)
    struct GALAXY gal[2];
    memset(gal, 0, sizeof(struct GALAXY) * 2);

    // Set up an unstable disk:
    // Mcrit = Vmax^2 * 3 * R_disk / G
    // For instability: disk_mass > Mcrit
    // With Vmax=50, R_disk=0.01, G=43: Mcrit = 50^2 * 3 * 0.01 / 43 = 1.74
    // So disk_mass=3.0 > Mcrit=1.74 → unstable
    gal[0].ColdGas = 0.0;           // No cold gas (avoid starburst complexity)
    gal[0].StellarMass = 3.0;       // All in disk initially
    gal[0].BulgeMass = 0.0;         // No existing bulge
    gal[0].InstabilityBulgeMass = 0.0;
    gal[0].DiskScaleRadius = 0.01;  // 10 kpc/h
    gal[0].Vmax = 50.0;             // Low Vmax → makes disk unstable
    gal[0].Rvir = 0.2;              // 200 kpc/h - for safety bounds
    gal[0].MetalsStellarMass = 0.06; // 2% metallicity
    gal[0].MetalsBulgeMass = 0.0;

    // Record initial values
    double initial_disk_radius = gal[0].DiskScaleRadius;
    double initial_disk_mass = gal[0].StellarMass - gal[0].BulgeMass + gal[0].ColdGas;
    double initial_bulge_mass = gal[0].BulgeMass;
    double initial_instability_bulge = gal[0].InstabilityBulgeMass;

    // Calculate expected Mcrit to verify instability will occur
    double Mcrit = gal[0].Vmax * gal[0].Vmax * 3.0 * gal[0].DiskScaleRadius / run_params.G;
    double expected_unstable = initial_disk_mass - Mcrit;

    // Verify our setup creates instability
    ASSERT_GREATER_THAN(initial_disk_mass, Mcrit,
                       "Test setup: disk mass exceeds Mcrit (unstable)");

    // Call the REAL check_disk_instability function
    check_disk_instability(0, 0, 0, 0.0, 0.001, 0, gal, &run_params);

    // Disk scale radius is unchanged: remaining disk retains same specific angular
    // momentum per unit mass, so r_d stays constant (Mo, Mao & White 1998 framework).
    ASSERT_EQUAL_FLOAT(gal[0].DiskScaleRadius, initial_disk_radius,
                    "Disk radius unchanged after instability (constant j/m)");

    // Verify bulge mass increased
    ASSERT_GREATER_THAN(gal[0].BulgeMass, initial_bulge_mass,
                       "Bulge mass increased from instability");

    // Verify instability bulge specifically increased (Tonini tracking)
    ASSERT_GREATER_THAN(gal[0].InstabilityBulgeMass, initial_instability_bulge,
                       "InstabilityBulgeMass tracks transferred mass");

    // Verify mass conservation: total stellar mass unchanged
    double final_stellar = gal[0].StellarMass;
    ASSERT_CLOSE(initial_disk_mass + initial_bulge_mass, final_stellar, 1e-6,
                "Total stellar mass conserved during instability");

    // Verify the amount transferred is approximately correct
    double transferred = gal[0].InstabilityBulgeMass - initial_instability_bulge;
    ASSERT_CLOSE(expected_unstable, transferred, 0.01,
                "Transferred mass matches (disk_mass - Mcrit)");

    printf("  ℹ Mcrit=%.3f, disk_mass=%.3f, transferred=%.3f\n",
           Mcrit, initial_disk_mass, transferred);
    printf("  ℹ Disk radius: %.4f → %.4f (%.1f%% reduction)\n",
           initial_disk_radius, gal[0].DiskScaleRadius,
           100.0 * (1.0 - gal[0].DiskScaleRadius / initial_disk_radius));
}

void test_negative_component_mass_zeroes_radius() {
    /*
     * Asserts: under BulgeSizeOn 3, a bulge component whose mass is not
     *          positive has its stored radius zeroed.
     *
     * Setup: MergerBulgeMass slightly negative (as float rounding could leave
     *        it), a stale MergerBulgeRadius, and a normal instability bulge.
     *
     * Physical reason: a component with no mass has no size; a stale radius
     *        would otherwise persist and re-enter the mass-weighted mean the
     *        next time that component gains mass.  The test is <= 0, so a
     *        negative mass is treated like a zero one.
     */
    BEGIN_TEST("Bulge radius: non-positive component mass zeroes its radius");

    struct GALAXY gal;
    memset(&gal, 0, sizeof(gal));
    struct params run_params;
    memset(&run_params, 0, sizeof(run_params));
    run_params.BulgeSizeOn = 3;
    run_params.Hubble_h = 0.73;

    gal.MergerBulgeMass = -1.0e-9f;
    gal.MergerBulgeRadius = 0.005f;
    gal.InstabilityBulgeMass = 0.1f;
    gal.InstabilityBulgeRadius = 0.002f;
    gal.DiskScaleRadius = 0.01f;

    get_bulge_radius(0, &gal, &run_params);

    ASSERT_EQUAL_FLOAT(0.0, gal.MergerBulgeRadius, "Stale merger-bulge radius is zeroed");
    ASSERT_TRUE(gal.InstabilityBulgeRadius > 0.0, "Instability-bulge radius is kept");
}

int main() {
    BEGIN_TEST_SUITE("Bulge Size Physics");
    
    test_shen_scaling_relation();
    test_two_regime_shen();
    test_tonini_separate_bulges();
    test_instability_bulge_growth();
    test_zero_mass_bulges();
    test_disk_radius_after_instability();
    test_negative_component_mass_zeroes_radius();
    
    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();
    
    return TEST_EXIT_CODE();
}
