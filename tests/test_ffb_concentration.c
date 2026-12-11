/*
 * FFB & CONCENTRATION TESTS
 *
 * Tests for feedback-free burst regime determination and
 * halo concentration calculations added in SAGE26:
 * - Li+24 sigmoid-based FFB classification (mode 1)
 * - BK25 g_max with log-normal concentration scatter (mode 2)
 * - Concentration methods (Ishiyama+21 table, Vmax/Vvir, infall freeze)
 * - EnhancedStarFormationOn modes 0-2
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "test_framework.h"
#include "../src/core_allvars.h"
#include "../src/model_misc.h"
#include "../src/model_regimes.h"

/* ──────────────────────────────────────────────────────────────────
 *  Helper: set up run_params with Millennium cosmology + code units
 * ────────────────────────────────────────────────────────────────── */
static void init_millennium_params(struct params *rp)
{
    memset(rp, 0, sizeof(struct params));
    rp->Hubble_h            = 0.73;
    rp->Omega               = 0.25;
    rp->BaryonFrac          = 0.17;
    rp->UnitLength_in_cm    = 3.08568e24;   /* Mpc/h */
    rp->UnitMass_in_g       = 1.989e43;     /* 10^10 Msun */
    rp->UnitVelocity_in_cm_per_s = 1e5;     /* km/s */
    rp->UnitTime_in_s       = rp->UnitLength_in_cm / rp->UnitVelocity_in_cm_per_s;
    rp->UnitDensity_in_cgs  = rp->UnitMass_in_g
                            / (rp->UnitLength_in_cm * rp->UnitLength_in_cm * rp->UnitLength_in_cm);
    rp->G = GRAVITY / rp->UnitLength_in_cm
           * rp->UnitMass_in_g * rp->UnitTime_in_s * rp->UnitTime_in_s;
    rp->EnergySNcode = rp->EnergySN / rp->UnitMass_in_g
                     / rp->UnitVelocity_in_cm_per_s / rp->UnitVelocity_in_cm_per_s;
    rp->ConcentrationScatter = 0.2;
}

/* ═══════════════════════════════════════════════════════════════════
 *  1.  FFB threshold mass  (calculate_ffb_threshold_mass)
 * ═══════════════════════════════════════════════════════════════════ */
void test_ffb_threshold_mass_scaling()
{
    BEGIN_TEST("FFB threshold mass scales as (1+z)^{-6.2}");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    double M_z8  = calculate_ffb_threshold_mass(8.0,  &rp);
    double M_z10 = calculate_ffb_threshold_mass(10.0, &rp);
    double M_z12 = calculate_ffb_threshold_mass(12.0, &rp);

    /* Higher redshift → lower threshold */
    ASSERT_GREATER_THAN(M_z8, M_z10, "M_thresh(z=8) > M_thresh(z=10)");
    ASSERT_GREATER_THAN(M_z10, M_z12, "M_thresh(z=10) > M_thresh(z=12)");

    /* Check the power-law ratio: M(z1)/M(z2) = ((1+z1)/(1+z2))^{-6.2} */
    double expected_ratio = pow((1.0 + 8.0) / (1.0 + 10.0), -6.2);
    double actual_ratio = M_z8 / M_z10;
    ASSERT_CLOSE(expected_ratio, actual_ratio, 1e-6,
                 "Threshold mass ratio matches (1+z)^{-6.2} power law");

    /* Threshold mass should be positive at all redshifts */
    ASSERT_GREATER_THAN(M_z8, 0.0, "M_thresh(z=8) > 0");
    ASSERT_GREATER_THAN(M_z12, 0.0, "M_thresh(z=12) > 0");
}

void test_ffb_threshold_mass_absolute()
{
    BEGIN_TEST("FFB threshold mass matches Li+24 normalization");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    /* At z=9 the normalisation factor (1+z)/10 = 1, so
       log10(M_code) = 0.8 + log10(h) → M_code = 10^(0.8+log10(0.73))
       M_sun/h = M_code * 1e10
       log10(M_sun/h) = 10.8 + log10(h) */
    double M_z9 = calculate_ffb_threshold_mass(9.0, &rp);
    double logM_z9 = log10(M_z9 * 1e10);  /* log10(Msun/h) */
    double expected = 10.8 + log10(0.73);

    ASSERT_CLOSE(expected, logM_z9, 1e-6,
                 "log10(M_thresh) = 10.8 + log10(h) at z=9");
}

/* ═══════════════════════════════════════════════════════════════════
 *  2.  FFB fraction / sigmoid  (calculate_ffb_fraction)
 * ═══════════════════════════════════════════════════════════════════ */
void test_ffb_sigmoid_midpoint()
{
    BEGIN_TEST("Sigmoid is 0.5 at threshold mass");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn  = 1;

    double z = 10.0;
    double M_thresh = calculate_ffb_threshold_mass(z, &rp);
    double f = calculate_ffb_fraction(M_thresh, z, &rp);

    ASSERT_CLOSE(0.5, f, 1e-6, "f_ffb = 0.5 at Mvir = Mvir_ffb");
}

void test_ffb_sigmoid_symmetry()
{
    BEGIN_TEST("Sigmoid is symmetric around threshold");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn  = 1;

    double z = 10.0;
    double M_thresh = calculate_ffb_threshold_mass(z, &rp);
    double delta = 0.15;  /* width parameter used in code */

    double M_above = M_thresh * pow(10.0, delta);
    double M_below = M_thresh * pow(10.0, -delta);

    double f_above = calculate_ffb_fraction(M_above, z, &rp);
    double f_below = calculate_ffb_fraction(M_below, z, &rp);

    /* S(x) + S(-x) = 1 for a logistic sigmoid */
    ASSERT_CLOSE(1.0, f_above + f_below, 1e-6,
                 "f(M+delta) + f(M-delta) = 1 (sigmoid symmetry)");
}

void test_ffb_sigmoid_monotonic()
{
    BEGIN_TEST("Sigmoid increases with mass");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn  = 1;

    double z = 10.0;
    double M_thresh = calculate_ffb_threshold_mass(z, &rp);

    double f_lo  = calculate_ffb_fraction(M_thresh * 0.5, z, &rp);
    double f_mid = calculate_ffb_fraction(M_thresh,       z, &rp);
    double f_hi  = calculate_ffb_fraction(M_thresh * 2.0, z, &rp);

    ASSERT_GREATER_THAN(f_mid, f_lo,  "f(M_thresh) > f(0.5 M_thresh)");
    ASSERT_GREATER_THAN(f_hi,  f_mid, "f(2 M_thresh) > f(M_thresh)");
}

void test_ffb_disabled_returns_zero()
{
    BEGIN_TEST("FFB fraction is 0 when EnhancedStarFormationOn=0");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 0;

    double f = calculate_ffb_fraction(100.0, 10.0, &rp);
    ASSERT_EQUAL_DOUBLE(0.0, f, "f_ffb = 0 when FFB disabled");
}

void test_ffb_invalid_mass()
{
    BEGIN_TEST("FFB fraction handles zero/negative mass");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn  = 1;

    double f_zero = calculate_ffb_fraction(0.0, 10.0, &rp);
    double f_neg  = calculate_ffb_fraction(-1.0, 10.0, &rp);

    ASSERT_EQUAL_DOUBLE(0.0, f_zero, "f_ffb = 0 for Mvir = 0");
    ASSERT_EQUAL_DOUBLE(0.0, f_neg,  "f_ffb = 0 for Mvir < 0");
}

/* ═══════════════════════════════════════════════════════════════════
 *  3.  Concentration from Vmax/Vvir  (concentration_from_vmax_vvir)
 * ═══════════════════════════════════════════════════════════════════ */
void test_concentration_vmax_vvir_known_values()
{
    BEGIN_TEST("Vmax/Vvir concentration recovers known NFW values");

    /* For an NFW halo with concentration c, the circular velocity ratio is:
       (Vmax/Vvir)^2 = 0.2162 * c / mu(c)
       Test with c=5: mu(5) = ln(6) - 5/6 = 0.9585
       (Vmax/Vvir)^2 = 0.2162 * 5 / 0.9585 = 1.1279
       Vmax/Vvir = 1.0621 */
    double c_target = 5.0;
    double mu = log(1.0 + c_target) - c_target / (1.0 + c_target);
    double ratio = sqrt(0.21621 * c_target / mu);

    double c_recovered = concentration_from_vmax_vvir(ratio * 100.0, 100.0);

    ASSERT_CLOSE(c_target, c_recovered, 1e-4,
                 "Recover c=5 from Vmax/Vvir");

    /* Test with c=10 */
    c_target = 10.0;
    mu = log(1.0 + c_target) - c_target / (1.0 + c_target);
    ratio = sqrt(0.21621 * c_target / mu);
    c_recovered = concentration_from_vmax_vvir(ratio * 100.0, 100.0);

    ASSERT_CLOSE(c_target, c_recovered, 1e-4,
                 "Recover c=10 from Vmax/Vvir");

    /* Test with c=20 */
    c_target = 20.0;
    mu = log(1.0 + c_target) - c_target / (1.0 + c_target);
    ratio = sqrt(0.21621 * c_target / mu);
    c_recovered = concentration_from_vmax_vvir(ratio * 100.0, 100.0);

    ASSERT_CLOSE(c_target, c_recovered, 1e-4,
                 "Recover c=20 from Vmax/Vvir");
}

void test_concentration_vmax_vvir_monotonic()
{
    BEGIN_TEST("Concentration increases with Vmax/Vvir");

    double c1 = concentration_from_vmax_vvir(100.0, 100.0);  /* Vmax/Vvir = 1.0 */
    double c2 = concentration_from_vmax_vvir(110.0, 100.0);  /* Vmax/Vvir = 1.1 */
    double c3 = concentration_from_vmax_vvir(120.0, 100.0);  /* Vmax/Vvir = 1.2 */

    ASSERT_GREATER_THAN(c2, c1, "c(1.1) > c(1.0)");
    ASSERT_GREATER_THAN(c3, c2, "c(1.2) > c(1.1)");
}

void test_concentration_vmax_vvir_edge_cases()
{
    BEGIN_TEST("Concentration handles edge cases");

    double c_zero_vvir = concentration_from_vmax_vvir(100.0, 0.0);
    double c_zero_vmax = concentration_from_vmax_vvir(0.0, 100.0);
    double c_neg       = concentration_from_vmax_vvir(-50.0, 100.0);

    ASSERT_EQUAL_DOUBLE(0.0, c_zero_vvir, "c = 0 when Vvir = 0");
    ASSERT_EQUAL_DOUBLE(0.0, c_zero_vmax, "c = 0 when Vmax = 0");
    ASSERT_EQUAL_DOUBLE(0.0, c_neg,       "c = 0 when Vmax < 0");

    /* Vmax < Vvir → unphysical for NFW, returns 0 */
    double c_sub = concentration_from_vmax_vvir(90.0, 100.0);
    ASSERT_EQUAL_DOUBLE(0.0, c_sub, "c = 0 when Vmax/Vvir < 1 (unresolved)");
}

/* Bisection to 60 halvings of [2.16, 200]; the residual is round-off. */
static const double NFW_ROOT_TOL = 1e-6;

void test_concentration_vmax_vvir_near_unity()
{
    /*
     * Asserts: for Vmax/Vvir just above 1 the inversion returns the root on
     *          the rising branch of A c / mu(c), not the bracket end c = 1.
     *
     * Setup: Vmax/Vvir = 1.001, inside the range the old [1, 200] bracket
     *        locked to c = 1.
     *
     * Why: A c / mu(c) has a minimum of 0.99997 at c = 2.1626, so every ratio
     *        >= 1 has one root with c > 2.1626; the returned c must satisfy
     *        A c / mu(c) = (Vmax/Vvir)^2.
     */
    BEGIN_TEST("Vmax/Vvir concentration: ratio just above 1");

    const double ratio = 1.001;
    const double c = concentration_from_vmax_vvir(ratio * 100.0, 100.0);
    const double mu = log(1.0 + c) - c / (1.0 + c);

    ASSERT_GREATER_THAN(c, 2.16, "Root lies on the rising branch");
    ASSERT_CLOSE(ratio * ratio, 0.21621 * c / mu, NFW_ROOT_TOL, "Returned c solves the NFW relation");
}

/* ═══════════════════════════════════════════════════════════════════
 *  5.  Concentration selection (get_halo_concentration)
 * ═══════════════════════════════════════════════════════════════════ */
void test_concentration_off()
{
    BEGIN_TEST("ConcentrationOn=0 returns 0");

    struct params rp;
    init_millennium_params(&rp);
    rp.ConcentrationOn = 0;

    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    gal.Mvir = 10.0;
    gal.Rvir = 0.1;
    gal.Vmax = 150.0;
    gal.Vvir = 130.0;

    double c = get_halo_concentration(0, 0.0, &gal, &rp);
    ASSERT_EQUAL_DOUBLE(0.0, c, "Concentration = 0 when disabled");
}

void test_concentration_mode2_uses_vmax_vvir()
{
    BEGIN_TEST("ConcentrationOn=2 uses Vmax/Vvir for all types");

    struct params rp;
    init_millennium_params(&rp);
    rp.ConcentrationOn = 2;

    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    gal.Mvir = 10.0;
    gal.Rvir = 0.1;
    gal.Vmax = 110.0;
    gal.Vvir = 100.0;
    gal.Type = 0;  /* central */

    double c_cen = get_halo_concentration(0, 5.0, &gal, &rp);
    double c_direct = concentration_from_vmax_vvir(110.0, 100.0);

    ASSERT_CLOSE(c_direct, c_cen, 1e-10,
                 "Mode 2 central matches concentration_from_vmax_vvir");

    /* Satellite should also use live Vmax/Vvir (not infall) */
    gal.Type = 1;
    gal.infallVmax = 120.0;
    gal.infallVvir = 100.0;

    double c_sat = get_halo_concentration(0, 5.0, &gal, &rp);
    ASSERT_CLOSE(c_direct, c_sat, 1e-10,
                 "Mode 2 satellite uses live Vmax/Vvir (not infall)");
}

void test_concentration_mode3_infall_freeze()
{
    BEGIN_TEST("ConcentrationOn=3 uses infall Vmax/Vvir for satellites");

    struct params rp;
    init_millennium_params(&rp);
    rp.ConcentrationOn = 3;

    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    gal.Mvir = 10.0;
    gal.Rvir = 0.1;
    gal.Vmax = 110.0;
    gal.Vvir = 100.0;
    gal.infallVmax = 130.0;
    gal.infallVvir = 105.0;

    /* Central should use live values */
    gal.Type = 0;
    double c_cen = get_halo_concentration(0, 5.0, &gal, &rp);
    double c_live = concentration_from_vmax_vvir(110.0, 100.0);
    ASSERT_CLOSE(c_live, c_cen, 1e-10,
                 "Mode 3 central uses live Vmax/Vvir");

    /* Satellite should use infall values */
    gal.Type = 1;
    double c_sat = get_halo_concentration(0, 5.0, &gal, &rp);
    double c_infall = concentration_from_vmax_vvir(130.0, 105.0);
    ASSERT_CLOSE(c_infall, c_sat, 1e-10,
                 "Mode 3 satellite uses infall Vmax/Vvir");

    /* Confirm satellite concentration differs from central */
    ASSERT_TRUE(fabs(c_cen - c_sat) > 0.1,
                "Satellite and central concentrations differ in mode 3");
}

/* ═══════════════════════════════════════════════════════════════════
 *  6.  Ishiyama+21 lookup table  (interpolate_concentration_ishiyama21)
 * ═══════════════════════════════════════════════════════════════════ */
void test_ishiyama21_physical_values()
{
    BEGIN_TEST("Ishiyama+21 table returns physical concentrations");

    struct params rp;
    init_millennium_params(&rp);

    /* Milky Way mass at z=0: ~10^12 Msun/h → logM = 12 */
    double c_mw = interpolate_concentration_ishiyama21(12.0, 0.0, &rp);
    ASSERT_IN_RANGE(c_mw, 4.0, 15.0,
                    "MW-mass halo at z=0: c in [4,15]");

    /* Cluster mass at z=0: ~10^15 Msun/h → logM = 15 */
    double c_cl = interpolate_concentration_ishiyama21(15.0, 0.0, &rp);
    ASSERT_IN_RANGE(c_cl, 2.0, 8.0,
                    "Cluster-mass halo at z=0: c in [2,8]");

    /* Dwarf mass at z=0: ~10^10 Msun/h → logM = 10 */
    double c_dw = interpolate_concentration_ishiyama21(10.0, 0.0, &rp);
    ASSERT_IN_RANGE(c_dw, 5.0, 25.0,
                    "Dwarf halo at z=0: c in [5,25]");
}

void test_ishiyama21_mass_trend()
{
    BEGIN_TEST("Ishiyama+21: concentration decreases with mass at z=0");

    struct params rp;
    init_millennium_params(&rp);

    double c_10 = interpolate_concentration_ishiyama21(10.0, 0.0, &rp);
    double c_12 = interpolate_concentration_ishiyama21(12.0, 0.0, &rp);
    double c_14 = interpolate_concentration_ishiyama21(14.0, 0.0, &rp);

    ASSERT_GREATER_THAN(c_10, c_12, "c(10^10) > c(10^12) at z=0");
    ASSERT_GREATER_THAN(c_12, c_14, "c(10^12) > c(10^14) at z=0");
}

void test_ishiyama21_redshift_trend()
{
    BEGIN_TEST("Ishiyama+21: concentration decreases with redshift");

    struct params rp;
    init_millennium_params(&rp);

    double c_z0 = interpolate_concentration_ishiyama21(12.0, 0.0, &rp);
    double c_z2 = interpolate_concentration_ishiyama21(12.0, 2.0, &rp);
    double c_z5 = interpolate_concentration_ishiyama21(12.0, 5.0, &rp);

    ASSERT_GREATER_THAN(c_z0, c_z2, "c(z=0) > c(z=2) at 10^12 Msun/h");
    ASSERT_GREATER_THAN(c_z2, c_z5, "c(z=2) > c(z=5) at 10^12 Msun/h");
}





/* ═══════════════════════════════════════════════════════════════════
 *  8.  FFB regime determination (determine_and_store_ffb_regime)
 * ═══════════════════════════════════════════════════════════════════ */
void test_ffb_mode0_all_normal()
{
    BEGIN_TEST("EnhancedStarFormationOn=0 sets all FFBRegime=0");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 0;

    struct GALAXY gals[3];
    memset(gals, 0, sizeof(gals));
    for(int i = 0; i < 3; i++) {
        gals[i].Mvir = 100.0;
        gals[i].Rvir = 0.5;
        gals[i].FFBRegime = 1;  /* pre-set to 1 to verify it gets cleared */
    }

    determine_and_store_ffb_regime(3, 10.0, gals, &rp);

    ASSERT_EQUAL_INT(0, gals[0].FFBRegime, "Galaxy 0: FFBRegime=0 when mode off");
    ASSERT_EQUAL_INT(0, gals[1].FFBRegime, "Galaxy 1: FFBRegime=0 when mode off");
    ASSERT_EQUAL_INT(0, gals[2].FFBRegime, "Galaxy 2: FFBRegime=0 when mode off");
}

void test_ffb_satellites_keep_infall_regime()
{
    /*
     * Asserts: determine_and_store_ffb_regime() classifies centrals only; a
     *          satellite keeps the FFBRegime it already has.
     *
     * Setup: Li+24 mode at z = 10; a central and a satellite both 100x above
     *        the FFB threshold mass, with FFBRegime preset to 0, and a
     *        satellite far below the threshold with FFBRegime preset to 1.
     *
     * Physical reason: f_ffb -> 1 far above the threshold, so the central
     *        becomes FFB.  A satellite's subhalo mass does not measure the
     *        halo the criterion refers to, so its flag must not change in
     *        either direction.
     */
    BEGIN_TEST("FFB classification: centrals only, satellites keep their flag");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    const double z = 10.0;
    const double M_big = 100.0 * calculate_ffb_threshold_mass(z, &rp);

    struct GALAXY gals[3];
    memset(gals, 0, sizeof(gals));
    gals[0].Type = 0; gals[0].Mvir = M_big; gals[0].Rvir = 0.05; gals[0].FFBRegime = 0;
    gals[1].Type = 1; gals[1].Mvir = M_big; gals[1].Rvir = 0.05; gals[1].FFBRegime = 0;
    gals[2].Type = 1; gals[2].Mvir = 1e-6 * M_big; gals[2].Rvir = 0.01; gals[2].FFBRegime = 1;

    determine_and_store_ffb_regime(3, z, gals, &rp);

    ASSERT_EQUAL_INT(1, gals[0].FFBRegime, "Massive central becomes FFB");
    ASSERT_EQUAL_INT(0, gals[1].FFBRegime, "Massive satellite keeps FFBRegime = 0");
    ASSERT_EQUAL_INT(1, gals[2].FFBRegime, "Low-mass satellite keeps FFBRegime = 1");
}

void test_ffb_mode1_sigmoid_limits()
{
    BEGIN_TEST("EnhancedStarFormationOn=1 follows the Li+24 sigmoid");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    const double z = 10.0;
    const double M_thresh = calculate_ffb_threshold_mass(z, &rp);

    /* A single galaxy's outcome at the threshold depends on its draw.  The
     * limits do not: far above the threshold f_ffb -> 1 and every draw
     * succeeds; far below it f_ffb -> 0 and none do. */
    srand(12345);

    struct GALAXY gal;
    for(int i = 0; i < 50; i++) {
        memset(&gal, 0, sizeof(struct GALAXY));
        set_fixed_regime_draws(&gal, 1000003LL * (i + 1), 0);
        gal.Mvir = M_thresh * 100.0;   /* f_ffb indistinguishable from 1 */
        gal.Rvir = 0.1;
        determine_and_store_ffb_regime(1, z, &gal, &rp);
        if(gal.FFBRegime != 1) {
            ASSERT_EQUAL_INT(1, gal.FFBRegime, "Halo far above threshold is always FFB");
            break;
        }
    }
    ASSERT_EQUAL_INT(1, gal.FFBRegime, "Halo far above threshold is always FFB");

    for(int i = 0; i < 50; i++) {
        memset(&gal, 0, sizeof(struct GALAXY));
        set_fixed_regime_draws(&gal, 1000003LL * (i + 1), 0);
        gal.Mvir = M_thresh * 0.01;    /* f_ffb indistinguishable from 0 */
        gal.Rvir = 0.1;
        determine_and_store_ffb_regime(1, z, &gal, &rp);
        if(gal.FFBRegime != 0) {
            ASSERT_EQUAL_INT(0, gal.FFBRegime, "Halo far below threshold is never FFB");
            break;
        }
    }
    ASSERT_EQUAL_INT(0, gal.FFBRegime, "Halo far below threshold is never FFB");
}

void test_ffb_same_seed_reproduces()
{
    BEGIN_TEST("FFB classification depends on the halo and snapshot, not the rand() seed");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    const double z = 10.0;
    const double M_thresh = calculate_ffb_threshold_mass(z, &rp);

    /* Draws are set at creation from the creating halo's MostBoundID and
     * snapshot, so the classification must not change when the rand() seed
     * does. */
    const int N = 64;
    struct GALAXY gals[64];
    int first[64];

    for(int pass = 0; pass < 2; pass++) {
        srand(pass == 0 ? 99 : 12345);
        memset(gals, 0, sizeof(gals));
        for(int i = 0; i < N; i++) {
            gals[i].Mvir = M_thresh;   /* right at f_ffb = 0.5 */
            gals[i].Rvir = 0.1;
            gals[i].MostBoundID = 1000003LL * (i + 1);
            set_fixed_regime_draws(&gals[i], gals[i].MostBoundID, 0);
        }
        determine_and_store_ffb_regime(N, z, gals, &rp);
        if(pass == 0) {
            for(int i = 0; i < N; i++) first[i] = gals[i].FFBRegime;
        } else {
            int mismatches = 0;
            for(int i = 0; i < N; i++) {
                if(first[i] != gals[i].FFBRegime) mismatches++;
            }
            ASSERT_EQUAL_INT(0, mismatches, "A different seed gives the same classification");
        }
    }

    /* At the threshold the sigmoid is 0.5, so both outcomes must appear. */
    int n_ffb = 0;
    for(int i = 0; i < N; i++) n_ffb += gals[i].FFBRegime;
    ASSERT_GREATER_THAN((double)n_ffb, 0.0, "Some threshold halos are FFB");
    ASSERT_LESS_THAN((double)n_ffb, (double)N, "Not all threshold halos are FFB");
}

void test_ffb_regime_does_not_gate()
{
    BEGIN_TEST("FFB applies regardless of the halo's CGM/hot regime");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    const double z = 10.0;
    const double M_thresh = calculate_ffb_threshold_mass(z, &rp);

    /* The old FFBIgnoreRegime=0 behaviour excluded hot-regime haloes; the
     * published setting was 1 and is now the only behaviour, so a hot-regime
     * halo well above the threshold must still be classified FFB. */
    srand(2024);

    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    gal.Mvir = M_thresh * 100.0;
    gal.Rvir = 0.5;
    gal.Regime = 1;              /* hot regime */

    determine_and_store_ffb_regime(1, z, &gal, &rp);
    ASSERT_EQUAL_INT(1, gal.FFBRegime, "Hot-regime halo above threshold is FFB");
}

void test_ffb_merged_galaxies_skipped()
{
    BEGIN_TEST("Merged galaxies (mergeType>0) are skipped");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 1;

    double z = 10.0;
    double M_thresh = calculate_ffb_threshold_mass(z, &rp);

    struct GALAXY gal;
    memset(&gal, 0, sizeof(struct GALAXY));
    gal.Mvir = M_thresh * 10.0;
    gal.Rvir = 0.1;
    gal.Regime = 0;
    gal.mergeType = 1;            /* merged */
    gal.FFBRegime = 99;           /* sentinel value */

    determine_and_store_ffb_regime(1, z, &gal, &rp);

    /* mergeType > 0 is skipped, so FFBRegime should be untouched */
    ASSERT_EQUAL_INT(99, gal.FFBRegime,
                     "Merged galaxy's FFBRegime is not modified");
}

void test_ffb_mode2_basic_threshold()
{
    BEGIN_TEST("EnhancedStarFormationOn=2 uses BK25 g_max with Ishiyama+21 table");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 2;

    /* Both halos sit orders of magnitude from g_crit, so the concentration
     * scatter (a factor <2.6 in c either way) cannot flip either verdict. */
    srand(101);

    /* Massive halo at high z: g_max >> g_crit → FFB */
    struct GALAXY gal_big;
    memset(&gal_big, 0, sizeof(struct GALAXY));
    gal_big.Mvir = 100.0;   /* 10^12 Msun/h */
    gal_big.Rvir = 0.02;    /* very compact */
    gal_big.Regime = 0;

    determine_and_store_ffb_regime(1, 10.0, &gal_big, &rp);
    ASSERT_EQUAL_INT(1, gal_big.FFBRegime,
                     "Massive halo at z=10 is FFB");

    /* Small halo at low z: g_max << g_crit → not FFB */
    struct GALAXY gal_small;
    memset(&gal_small, 0, sizeof(struct GALAXY));
    gal_small.Mvir = 0.1;   /* 10^9 Msun/h */
    gal_small.Rvir = 0.03;
    gal_small.Regime = 0;

    determine_and_store_ffb_regime(1, 0.0, &gal_small, &rp);
    ASSERT_EQUAL_INT(0, gal_small.FFBRegime,
                     "Small halo at z=0 is not FFB");

    /* g_max is stored */
    ASSERT_GREATER_THAN(gal_big.g_max, 0.0,
                        "Mode 4 stores g_max for massive halo");
}

void test_ffb_mode2_scatter_splits_identical_halos()
{
    BEGIN_TEST("EnhancedStarFormationOn=2 scatter spreads g_max across identical halos");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 2;

    /* Every halo here is identical in mass and radius, so without scatter
     * they would all share one g_max and one FFBRegime.  Each is a different
     * halo (its own MostBoundID), so each gets its own concentration quantile,
     * which is exactly what turns the sharp BK25 threshold into a smooth
     * transition across the population. */
    srand(7);

    const int N = 64;
    struct GALAXY gals[64];
    memset(gals, 0, sizeof(gals));
    for(int i = 0; i < N; i++) {
        gals[i].Mvir = 10.0;    /* 10^11 Msun/h, near the threshold at z=10 */
        gals[i].Rvir = 0.015;   /* ~15 kpc/h */
        gals[i].MostBoundID = 1000003LL * (i + 1);
        set_fixed_regime_draws(&gals[i], gals[i].MostBoundID, 0);
    }

    determine_and_store_ffb_regime(N, 10.0, gals, &rp);

    double gmin = gals[0].g_max, gmax = gals[0].g_max;
    int n_ffb = 0;
    for(int i = 0; i < N; i++) {
        if(gals[i].g_max < gmin) gmin = gals[i].g_max;
        if(gals[i].g_max > gmax) gmax = gals[i].g_max;
        n_ffb += gals[i].FFBRegime;
    }

    ASSERT_GREATER_THAN(gmin, 0.0, "Every halo gets a positive g_max");
    ASSERT_GREATER_THAN(gmax, gmin, "Scatter spreads g_max across identical halos");

    printf("  g_max range [%.4e, %.4e] over %d identical halos, %d FFB\n",
           gmin, gmax, N, n_ffb);
}

void test_ffb_mode2_gmax_brackets_table_concentration()
{
    BEGIN_TEST("EnhancedStarFormationOn=2 scatters g_max about the Ishiyama+21 value");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 2;

    const double z = 10.0;
    const int N = 200;

    /* The scatter is always applied now, so g_max cannot be compared against a
     * single expected number.  It is still pinned: c = c_table * exp(sigma_c *
     * probit(u)) with u clamped to [1e-6, 1-1e-6], so probit(u) is bounded by
     * +/-4.7534 and g_max must lie between the values BK25 eq. 4 gives at the
     * two extreme concentrations.  Both sides of the table value must also be
     * populated, which is what shows the scatter is centred on it. */
    const double PROBIT_CLAMP = 4.753424308822899;   /* probit(1 - 1e-6) */
    const double SIGMA_C = 0.2;

    struct GALAXY gals[200];
    memset(gals, 0, sizeof(gals));
    for(int i = 0; i < N; i++) {
        gals[i].Mvir = 100.0;
        gals[i].Rvir = 0.05;
        gals[i].MostBoundID = 1000003LL * (i + 1);
        set_fixed_regime_draws(&gals[i], gals[i].MostBoundID, 0);
    }

    srand(4242);
    determine_and_store_ffb_regime(N, z, gals, &rp);

    const double Mvir = gals[0].Mvir;
    const double Rvir = gals[0].Rvir;
    const double logM = log10(Mvir * 1.0e10);
    double c_table = interpolate_concentration_ishiyama21(logM, z, &rp);
    if(c_table < 1.0) c_table = 1.0;
    const double g_vir = rp.G * Mvir / (Rvir * Rvir);

    /* g_max(c) = (g_vir / mu(c)) * (c^2 / 2), monotonically increasing in c. */
    double c_lo = c_table * exp(-SIGMA_C * PROBIT_CLAMP);
    if(c_lo < 1.0) c_lo = 1.0;
    const double c_hi = c_table * exp(SIGMA_C * PROBIT_CLAMP);
    const double g_lo = (g_vir / (log(1.0 + c_lo) - c_lo / (1.0 + c_lo))) * (c_lo * c_lo / 2.0);
    const double g_hi = (g_vir / (log(1.0 + c_hi) - c_hi / (1.0 + c_hi))) * (c_hi * c_hi / 2.0);
    const double g_table = (g_vir / (log(1.0 + c_table) - c_table / (1.0 + c_table)))
                           * (c_table * c_table / 2.0);

    int out_of_range = 0, below = 0, above = 0;
    for(int i = 0; i < N; i++) {
        if(gals[i].g_max < g_lo || gals[i].g_max > g_hi) out_of_range++;
        if(gals[i].g_max < g_table) below++;
        if(gals[i].g_max > g_table) above++;
    }

    ASSERT_EQUAL_INT(0, out_of_range,
                     "Every g_max lies within the clamped log-normal range");
    ASSERT_GREATER_THAN((double)below, 0.0, "Some halos scatter below the table value");
    ASSERT_GREATER_THAN((double)above, 0.0, "Some halos scatter above the table value");
}

void test_ffb_mode2_deterministic()
{
    BEGIN_TEST("EnhancedStarFormationOn=2 gives a galaxy the same draw whatever the rand() seed");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 2;

    /* Use a moderately sized halo so g_max stays within float range */
    struct GALAXY gal1, gal2;

    srand(31337);
    memset(&gal1, 0, sizeof(struct GALAXY));
    set_fixed_regime_draws(&gal1, 123456789LL, 20);
    gal1.Mvir = 1.0;     /* 10^10 Msun/h */
    gal1.Rvir = 0.05;    /* 50 kpc/h */
    determine_and_store_ffb_regime(1, 5.0, &gal1, &rp);

    /* A different seed, as a run with different galaxy counts would have:
       a galaxy created in the same halo at the same snapshot gets the same draw. */
    srand(2718);
    memset(&gal2, 0, sizeof(struct GALAXY));
    set_fixed_regime_draws(&gal2, 123456789LL, 20);
    gal2.Mvir = 1.0;
    gal2.Rvir = 0.05;
    determine_and_store_ffb_regime(1, 5.0, &gal2, &rp);

    ASSERT_EQUAL_INT(gal1.FFBRegime, gal2.FFBRegime,
                     "Same creating halo and snapshot give the same FFBRegime");
    ASSERT_EQUAL_DOUBLE((double)gal1.g_max, (double)gal2.g_max,
                        "Same creating halo and snapshot give the same g_max");

    /* The draw belongs to the galaxy: a new host halo ID (the next snapshot)
       does not change it. */
    gal2.MostBoundID = 987654321LL;
    determine_and_store_ffb_regime(1, 5.0, &gal2, &rp);
    ASSERT_EQUAL_DOUBLE((double)gal1.g_max, (double)gal2.g_max,
                        "The galaxy keeps its draw at the next snapshot");

    set_fixed_regime_draws(&gal2, 987654321LL, 20);
    determine_and_store_ffb_regime(1, 5.0, &gal2, &rp);
    ASSERT_TRUE(gal2.g_max != gal1.g_max, "A galaxy created in a different halo gets a different draw");
}

void test_ffb_li24_and_bk25_select_the_same_haloes()
{
    BEGIN_TEST("Li+24 (mode 1) and BK25 (mode 2) share each halo's draw");

    struct params rp;
    init_millennium_params(&rp);

    /* Haloes at the Li+24 threshold mass at z = 10, where both selection
       probabilities are near one half.  Rvir follows the 200c definition:
       R^3 = 2 G M / (200 H^2), with H in km/s per Mpc/h.  G is computed here
       rather than taken from rp.G: init_millennium_params divides by one power
       of the unit length, not three, which cancels in g_max/g_crit but not in R. */
    const double z = 10.0;
    const double M = calculate_ffb_threshold_mass(z, &rp);
    const double E2 = 0.25 * pow(1.0 + z, 3.0) + 0.75;
    const double H2 = 100.0 * 100.0 * E2;
    const double G_code = GRAVITY / pow(rp.UnitLength_in_cm, 3.0)
                        * rp.UnitMass_in_g * rp.UnitTime_in_s * rp.UnitTime_in_s;
    const double R = cbrt(2.0 * G_code * M / (200.0 * H2));

    const int n = 2000;
    int agree = 0, n_li = 0, n_bk = 0;
    for(int i = 0; i < n; i++) {
        struct GALAXY gal;
        memset(&gal, 0, sizeof(struct GALAXY));
        gal.Mvir = M;
        gal.Rvir = R;
        gal.MostBoundID = 1000003LL * (i + 1);
        set_fixed_regime_draws(&gal, gal.MostBoundID, 0);

        rp.EnhancedStarFormationOn = 1;
        determine_and_store_ffb_regime(1, z, &gal, &rp);
        const int li = gal.FFBRegime;
        rp.EnhancedStarFormationOn = 2;
        determine_and_store_ffb_regime(1, z, &gal, &rp);
        const int bk = gal.FFBRegime;

        n_li += li; n_bk += bk; agree += (li == bk);
    }
    printf("  Li+24 selects %d, BK25 selects %d, agree on %d of %d haloes\n",
           n_li, n_bk, agree, n);
    ASSERT_TRUE(n_li > n / 4 && n_li < 3 * n / 4, "Li+24 selects about half at its threshold");
    /* Independent draws would agree on about half; a shared draw agrees on
       all but the haloes between the two probabilities. */
    ASSERT_TRUE(agree > (8 * n) / 10, "The two criteria agree on more than 80% of haloes");
}



/* ═══════════════════════════════════════════════════════════════════
 *  main
 * ═══════════════════════════════════════════════════════════════════ */
void test_ffb_mode2_scatter_width_is_a_parameter()
{
    BEGIN_TEST("EnhancedStarFormationOn=2 scatter width is set by ConcentrationScatter");

    struct params rp;
    init_millennium_params(&rp);
    rp.EnhancedStarFormationOn = 2;

    /* The same halos and snapshot are classified at three widths, so each halo
     * keeps its draw.  With no scatter every identical halo has the table
     * concentration and one g_max; a wider scatter spreads them further. */
    const double z = 10.0;
    const int N = 64;
    const double widths[3] = {0.0, 0.2, 0.4};
    double spread[3];

    for(int w = 0; w < 3; w++) {
        rp.ConcentrationScatter = widths[w];
        struct GALAXY gals[64];
        memset(gals, 0, sizeof(gals));
        for(int i = 0; i < N; i++) {
            gals[i].Mvir = 10.0;
            gals[i].Rvir = 0.015;
            gals[i].MostBoundID = 1000003LL * (i + 1);
            set_fixed_regime_draws(&gals[i], gals[i].MostBoundID, 0);
        }
        determine_and_store_ffb_regime(N, z, gals, &rp);

        double gmin = gals[0].g_max, gmax = gals[0].g_max;
        for(int i = 0; i < N; i++) {
            if(gals[i].g_max < gmin) gmin = gals[i].g_max;
            if(gals[i].g_max > gmax) gmax = gals[i].g_max;
        }
        spread[w] = log(gmax / gmin);
    }

    ASSERT_CLOSE(0.0, spread[0], 1e-12, "No scatter gives every identical halo the same g_max");
    ASSERT_GREATER_THAN(spread[2], spread[1], "A wider scatter spreads g_max further");
}

/*
 * Asserts: a halo held at the Li+24 threshold (f_ffb = 0.5) keeps its FFB
 *          state, and a BK25 halo keeps its scattered concentration (g_max),
 *          over 40 snapshots.
 *
 * Setup: one galaxy created by set_fixed_regime_draws() at z = 10, Mvir at
 *        the Li+24 threshold mass, reclassified at snapshots 20-59 with a
 *        new MostBoundID each snapshot.
 *
 * Why: Li et al. (2024) eq. 3 gives the FFB fraction of the population; the
 *        draw renewed every snapshot up to v0.98 also moved a single halo in
 *        and out of FFB at constant mass, and redrew a BK25 halo's
 *        concentration every snapshot.
 */
void test_ffb_fixed_draw_holds()
{
    BEGIN_TEST("FFB draw: a halo at threshold keeps its FFB state and concentration");

    const double z = 10.0;
    for(int mode = 1; mode <= 2; mode++) {
        struct params rp;
        init_millennium_params(&rp);
        rp.EnhancedStarFormationOn = mode;
        struct GALAXY gal;
        memset(&gal, 0, sizeof(gal));
        set_fixed_regime_draws(&gal, 31337, 5);
        gal.Mvir = calculate_ffb_threshold_mass(z, &rp);
        gal.Rvir = 0.015;
        int changes = 0, last = -1;
        double g_first = -1.0, g_spread = 0.0;
        for(int s = 20; s < 60; s++) {
            gal.MostBoundID = 7919LL * s + 13;
            determine_and_store_ffb_regime(1, z, &gal, &rp);
            if(last >= 0) changes += (gal.FFBRegime != last);
            last = gal.FFBRegime;
            if(g_first < 0.0) g_first = gal.g_max;
            g_spread = fmax(g_spread, fabs(gal.g_max - g_first));
        }
        if(mode == 1) ASSERT_EQUAL_INT(0, changes, "Li+24: no FFB changes at constant mass");
        if(mode == 2) ASSERT_CLOSE(0.0, g_spread, 1e-30, "BK25: g_max constant");
    }
}

int main()
{
    BEGIN_TEST_SUITE("FFB & Concentration");

    /* FFB threshold mass */
    test_ffb_threshold_mass_scaling();
    test_ffb_threshold_mass_absolute();

    /* FFB sigmoid fraction */
    test_ffb_sigmoid_midpoint();
    test_ffb_sigmoid_symmetry();
    test_ffb_sigmoid_monotonic();
    test_ffb_disabled_returns_zero();
    test_ffb_invalid_mass();

    /* Concentration from Vmax/Vvir */
    test_concentration_vmax_vvir_known_values();
    test_concentration_vmax_vvir_monotonic();
    test_concentration_vmax_vvir_edge_cases();
    test_concentration_vmax_vvir_near_unity();

    /* Concentration mode selection */
    test_concentration_off();
    test_concentration_mode2_uses_vmax_vvir();
    test_concentration_mode3_infall_freeze();

    /* Ishiyama+21 lookup table */
    test_ishiyama21_physical_values();
    test_ishiyama21_mass_trend();
    test_ishiyama21_redshift_trend();

    /* FFB regime determination */
    test_ffb_mode0_all_normal();
    test_ffb_satellites_keep_infall_regime();
    test_ffb_mode1_sigmoid_limits();
    test_ffb_same_seed_reproduces();
    test_ffb_regime_does_not_gate();
    test_ffb_merged_galaxies_skipped();
    test_ffb_mode2_basic_threshold();
    test_ffb_mode2_scatter_splits_identical_halos();
    test_ffb_mode2_gmax_brackets_table_concentration();
    test_ffb_mode2_scatter_width_is_a_parameter();
    test_ffb_mode2_deterministic();
    test_ffb_fixed_draw_holds();
    test_ffb_li24_and_bk25_select_the_same_haloes();

    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();

    return TEST_EXIT_CODE();
}
