/*
 * model_dust.c -- dust production, growth, destruction and sputtering (DustySAGEMode >= 1).
 *
 * Follows Dusty-SAGE (Triani et al. 2020; source model_dust.c, core_init.c):
 *   - Production: element yields of AGB stars (Karakas 2010), SNII (Woosley & Weaver 1995, or
 *     Nomoto et al. 2006) and SNIa (Iwamoto et al. 1999, or Seitenzahl et al. 2013) from the
 *     galaxy's star-formation history, delayed by stellar lifetimes (Raiteri et al. 1996) and
 *     weighted by the IMF (Arrigoni et al. 2010 eqs. 9-11); a fraction of the C, N, O, Mg, Si,
 *     S, Ca and Fe condenses into dust (Popping et al. 2017 eqs. 4-6).
 *   - Mode 1: SAGE26's metals are unchanged and dust is a passive part of them; production is
 *     capped by the metals SAGE26 put into the cold gas in the substep.
 *   - Mode 2: the delayed yields replace SAGE26's metal production and dust is taken out of
 *     MetalsColdGas, as in Dusty-SAGE (MetalYieldsOn = 1).
 *   - DarkSAGEMode (no source: Dusty-SAGE has no annuli, DarkSage no dust): the annuli carry the
 *     cold dust, DiscDust, moving with their gas; the yields go to the annuli forming stars, and
 *     growth and destruction act on each annulus's gas, metals, H2 and star formation.
 *     DarkSAGEMode 1-2 share the galaxy-wide rates over the annuli, mode 3 sums the annuli's own.
 * Known source bugs fixed here (SAGE26_investigation.md Sec. 5): the yield metallicity bin is
 * the one containing Z (the source's test never matched, so zero-metallicity yields were always
 * used); the lookup time is a double (the source truncated it to an int); the lognormal IMF
 * term is squared; the Nomoto metallicity grid reads 0.004 (an octal 0004 in the source).
 * The yields are made once per galaxy per substep: the source also called its production in
 * every merger burst, making that substep's metals twice.  Also changed from the source: the
 * snapshot times are physical Myr (the source left out 1/h); mode-2 grain growth is limited by
 * all the cold metals, gas phase + dust (Asano et al. 2013), not the gas phase alone; satellites'
 * hot dust is sputtered too; a merged satellite's star-formation history joins the central's;
 * the growth, destruction and sputtering timescales and the sputtering density carry the h
 * factors of code time and density (the source left them out); and the yields read the current
 * snapshot's mean SFR so far, not its partial sum over the substeps done.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "core_allvars.h"
#include "macros.h"
#include "model_dust.h"
#include "model_misc.h"
#include "model_darksage_sf.h"

/* Mass ranges of the channels [Msun] (Dusty-SAGE produce_metals_dust()) */
static const double AGB_LOW = 1.0, AGB_UP = 6.0, BINARY_LOW = 3.0, BINARY_UP = 16.0, SN_UP = 40.0;
static const double SNIA_GAMMA = 2.0;     /* binary mass-ratio distribution exponent (Arrigoni+10 eq. 10) */
static const double SNIA_MU_MAX = 0.5;    /* maximum secondary-to-binary mass ratio */
enum { N_INTEG = 20 };                    /* points of the source's integration grids */
/* Growth, destruction and sputtering constants (Asano et al. 2013; Popping et al. 2017; source values) */
static const double DUST_ZREF = 0.02;
static const double DUST_SN_MLOW = 8.0;           /* lowest SN progenitor mass [Msun] */
static const double DUST_MSWEPT_MSUN = 1535.0;    /* ISM swept clean per SN at Z = 0 */
static const double DUST_SN_ETA = 0.1;            /* destruction efficiency */
static const double DUST_TVIR_COEFF = 35.9;       /* T = 35.9 Vvir^2 [K (km/s)^-2] */
static const double DUST_SPUTTER_T0 = 2.0e6;      /* [K] */
static const double DUST_SPUTTER_OMEGA = 2.5;
static const double DUST_SPUTTER_RATE_CGS = 3.2e-18;   /* [cm^4 s^-1] */
static const double DUST_SPUTTER_TAU0_MYR = 170.0;
static const double DUST_GRAIN_CM = 1.0e-5;       /* initial grain radius, 0.1 um */
static const double DUST_GRAIN_MIN_FRAC = 1.0e-3; /* grains shrink no further than this (the source asserts a > 0) */
/* Condensation efficiencies (Popping et al. 2017; fixed in the source) */
static const double DELTA_AGB = 0.2, DELTA_SN = 0.2;
/* Cold gas needed for yields to stay in the disc, and to make dust [10^10 Msun/h] (source) */
static const double YIELD_COLD_MIN = 5.0e-2, DUST_COLD_MIN = 1.0e-2;
/* Yield metallicity grids (Karakas 2010 and Woosley & Weaver 1995; Nomoto et al. 2006) */
static const double Z_GRID_7[DUST_METALGRID] = {0.0, 1e-4, 4e-4, 4e-3, 8e-3, 0.02, 0.05};
static const double Z_GRID_NOMOTO[4] = {0.0, 0.001, 0.004, 0.02};

/* Stellar lifetimes and IMF weights on the fixed mass grids of element_rates().  They depend on
 * the masses only, so dust_init() works them out once instead of every galaxy doing so every
 * substep. */
static double snia_mu[N_INTEG], snia_mbin[N_INTEG], snia_fmu[N_INTEG], snia_life[N_INTEG], snia_imf[N_INTEG];
static double agb_life[DUST_MAXYIELDS], agb_imf[DUST_MAXYIELDS], sn_life[DUST_MAXYIELDS], sn_imf[DUST_MAXYIELDS];

static double integrate(const double *x, const double *y, const int n, const double lo, const double hi);
static double imf(const double m);
static double lifetime(const double m);

/* Read a whitespace table with one header line; returns rows read (Dusty-SAGE read_table()) */
static int read_table(const char *fname, const int ncols, double tbl[][DUST_TABLE_COLS])
{
    FILE *f = fopen(fname, "r");
    if(f == NULL) {
        fprintf(stderr, "Error: could not open the dust yield table %s\n", fname);
        ABORT(EXIT_FAILURE);
    }
    if(fscanf(f, "%*[^\n]") < 0) { /* header line */ }
    int i = 0;
    while(i < DUST_TABLE_ROWS) {
        int ok = 1;
        for(int j = 0; j < ncols; j++) {
            if(fscanf(f, " %lf", &tbl[i][j]) != 1) { ok = 0; break; }
        }
        if(!ok) break;
        if(fscanf(f, "%*[^\n]") < 0) { /* rest of line */ }
        i++;
    }
    fclose(f);
    return i;
}

/* Store one metallicity column of a table: rows whose Z is z_grid[j], in order (core_init.c) */
static int grid_rows(double tbl[][DUST_TABLE_COLS], const int rows, const double z, int *idx)
{
    int n = 0;
    for(int i = 0; i < rows; i++) if(fabs(tbl[i][0] - z) < 1e-9) idx[n++] = i;
    return n;
}

void dust_init(struct params *run_params)
{
    static double tbl[DUST_TABLE_ROWS][DUST_TABLE_COLS];
    int idx[DUST_TABLE_ROWS];
    char fname[MAX_STRING_LEN];

    /* AGB: Karakas (2010), C = C12 + C13P + C13, N = N14P + N14, O = O16 */
    snprintf(fname, MAX_STRING_LEN - 1, ROOT_DIR "/src/auxdata/yields/table2d.dat");
    int rows = read_table(fname, 13, tbl);
    for(int j = 0; j < DUST_METALGRID; j++) {
        const int n = grid_rows(tbl, rows, Z_GRID_7[j], idx);
        if(j == 0) run_params->DustCountAGB = n;
        for(int k = 0; k < n; k++) {
            const double *r = tbl[idx[k]];
            run_params->DustMassAGB[k] = r[1];
            run_params->DustQAGB[0][k][j] = r[6] + r[7] + r[11];
            run_params->DustQAGB[1][k][j] = r[8] + r[12];
            run_params->DustQAGB[2][k][j] = r[9];
        }
    }

    /* SNII: element order C, O, Mg, Si, S, Ca, Fe */
    if(run_params->DustSNIIYields == 0) {   /* Woosley & Weaver (1995), C = C12 + C13s */
        snprintf(fname, MAX_STRING_LEN - 1, ROOT_DIR "/src/auxdata/yields/table4a.dat");
        rows = read_table(fname, 17, tbl);
        for(int j = 0; j < DUST_METALGRID; j++) {
            const int n = grid_rows(tbl, rows, Z_GRID_7[j], idx);
            if(j == 0) run_params->DustCountSN = n;
            for(int k = 0; k < n; k++) {
                const double *r = tbl[idx[k]];
                run_params->DustMassSN[k] = r[1];
                const double q[7] = {r[6] + r[15], r[7], r[9], r[10], r[11], r[12], r[13]};
                for(int e = 0; e < 7; e++) run_params->DustQSN[e][k][j] = q[e];
            }
        }
    } else {                                 /* Nomoto et al. (2006) */
        snprintf(fname, MAX_STRING_LEN - 1, ROOT_DIR "/src/auxdata/yields/Nomoto.dat");
        rows = read_table(fname, 13, tbl);
        for(int j = 0; j < 4; j++) {
            const int n = grid_rows(tbl, rows, Z_GRID_NOMOTO[j], idx);
            if(j == 0) run_params->DustCountSN = n;
            for(int k = 0; k < n; k++) {
                const double *r = tbl[idx[k]];
                run_params->DustMassSN[k] = r[1];
                const double q[7] = {r[2] + r[11], r[3], r[5], r[6], r[7], r[8], r[9]};
                for(int e = 0; e < 7; e++) run_params->DustQSN[e][k][j] = q[e];
            }
        }
    }

    /* SNIa: Cr, Fe, Ni per event */
    if(run_params->DustSNIaYields == 0) {   /* Iwamoto et al. (1999) */
        run_params->DustQSNIa[0] = 0.0168; run_params->DustQSNIa[1] = 0.587; run_params->DustQSNIa[2] = 0.0314;
    } else {                                 /* Seitenzahl et al. (2013) */
        run_params->DustQSNIa[0] = 0.00857; run_params->DustQSNIa[1] = 0.622; run_params->DustQSNIa[2] = 0.069;
    }

    /* Time since the first snapshot of each snapshot [Myr], physical like the stellar lifetimes
     * below (code time is s/h; the source left out the 1/h) */
    for(int i = 0; i < run_params->Snaplistlen && i < ABSOLUTEMAXSNAPS; i++) {
        run_params->DustTime[i] = (run_params->Age[0] - run_params->Age[i]) * run_params->UnitTime_in_s
                                / SEC_PER_MEGAYEAR / run_params->Hubble_h;
    }

    /* SNIa: binaries of total mass mbin and mass ratio mu (source grids), the mass-ratio
     * distribution f(mu) (Arrigoni et al. 2010 eq. 10) and the lifetime of the secondary */
    for(int i = 0; i < N_INTEG; i++) {
        snia_mbin[i] = BINARY_LOW + (BINARY_UP - BINARY_LOW) / (N_INTEG - i);
        snia_mu[i] = SNIA_MU_MAX / (N_INTEG - i);
        snia_fmu[i] = pow(2.0, 1.0 + SNIA_GAMMA) * (1.0 + SNIA_GAMMA) * pow(snia_mu[i], SNIA_GAMMA);
        snia_life[i] = lifetime(snia_mu[i] * snia_mbin[i]);
        snia_imf[i] = imf(snia_mbin[i]);
    }
    /* AGB and SNII: the yield tables' stellar masses */
    for(int k = 0; k < run_params->DustCountAGB; k++) {
        agb_life[k] = lifetime(run_params->DustMassAGB[k]);
        agb_imf[k] = imf(run_params->DustMassAGB[k]);
    }
    for(int k = 0; k < run_params->DustCountSN; k++) {
        sn_life[k] = lifetime(run_params->DustMassSN[k]);
        sn_imf[k] = imf(run_params->DustMassSN[k]);
    }
}

/* Integral of the straight-line interpolant of y(x) between lo and hi, clamped to the grid
 * (Dusty-SAGE integrate_arr(), which used a GSL linear spline: the same integral, here summed
 * as trapezoids so nothing is allocated; x must increase) */
static double integrate(const double *x, const double *y, const int n, const double lo, const double hi)
{
    if(n < 2 || hi <= lo) return 0.0;
    const double a = (lo < x[0]) ? x[0] : lo, b = (hi > x[n-1]) ? x[n-1] : hi;
    double q = 0.0;
    for(int i = 0; i < n - 1; i++) {
        /* the part of interval [x_i, x_i+1] inside [a, b] */
        const double l = (a > x[i]) ? a : x[i], h = (b < x[i+1]) ? b : x[i+1];
        if(h <= l) continue;
        const double slope = (y[i+1] - y[i]) / (x[i+1] - x[i]);
        q += 0.5 * ((y[i] + slope * (l - x[i])) + (y[i] + slope * (h - x[i]))) * (h - l);
    }
    return q;
}

/* IMF of Arrigoni et al. (2010) eq. 11: lognormal below 1 Msun (squared, a source bug fixed),
 * power law above */
static double imf(const double m)
{
    const double A = 0.9098, B = 0.2539, x = 1.3, sigma = 0.69, mc = 0.079;
    if(m < 1.0) {
        const double d = log10(m) - log10(mc);
        return A * exp(-d * d / (2.0 * sigma * sigma));
    }
    return B * pow(m, -x);
}

/* Stellar lifetime [Myr] of a star of mass m at Z = 0.02 (Raiteri et al. 1996 eq. 3) */
static double lifetime(const double m)
{
    const double lz = log10(0.02);
    const double a0 = 10.13 + 0.07547 * lz - 0.008084 * lz * lz;
    const double a1 = -4.424 - 0.7939 * lz - 0.1187 * lz * lz;
    const double a2 = 1.262 + 0.3385 * lz + 0.05417 * lz * lz;
    const double lm = log10(m);
    return pow(10.0, a0 + a1 * lm + a2 * lm * lm) / 1.0e6;
}

/* The galaxy's SFR when the stars of lifetime tau were born (0 before the first snapshot) */
static double sfr_at(const struct GALAXY *g, const double tau, const struct params *run_params)
{
    const int now = g->SnapNum;
    /* DustSfh[now] sums this snapshot's substeps so far, each / SubstepsUsed: its mean SFR so far
     * is DustSfh[now] x SubstepsUsed / DustSubsteps (the source read the partial sum) */
    const double sfr_now = (g->DustSubsteps > 0)
                         ? g->DustSfh[now] * sfr_rate_divisor(g->SubstepsUsed) / g->DustSubsteps : g->DustSfh[now];
    const double t = run_params->DustTime[now] - tau;
    if(t < run_params->DustTime[0]) return 0.0;
    /* i: the last snapshot before t (snapshot times increase; most lifetimes are short, so
     * the search starts at the current snapshot) */
    int i = now;
    while(i > 0 && run_params->DustTime[i] >= t) i--;
    if(i >= now) return sfr_now;
    const double f = (t - run_params->DustTime[i]) / (run_params->DustTime[i+1] - run_params->DustTime[i]);
    const double next = (i + 1 == now) ? sfr_now : g->DustSfh[i+1];
    return g->DustSfh[i] + f * (next - g->DustSfh[i]);
}

/* Yield metallicity bin: Z_grid[j] <= Z < Z_grid[j+1] (the source's test never matched) */
static int z_bin(const double Z, const double *grid, const int n)
{
    int j = 0;
    for(int i = 0; i < n; i++) if(grid[i] <= Z) j = i;
    return j;
}

/*
 * element_rates -- production rates [10^10 Msun/h per code time, from the SFH in the same units]
 * of C, N, O (AGB), C, O, Mg, Si, S, Ca, Fe (SNII) and Cr, Fe, Ni (SNIa) for galaxy g, as
 * Dusty-SAGE produce_metals_dust() (Arrigoni et al. 2010 eq. 9): each channel integrates the
 * yield of stars of mass m, the IMF and the SFR one lifetime ago over m; a fraction
 * BinaryFraction of stars between 3 and 16 Msun are SNIa binaries.
 */
static void element_rates(const struct GALAXY *g, const double Z, double agb[3], double sn[7], double snia[3],
                          const struct params *run_params)
{
    const double A = run_params->DustBinaryFraction;

    /* SNIa: binaries of total mass mbin and mass ratio mu (grids from dust_init()) */
    double ymu[3][N_INTEG], yphi[3][N_INTEG];
    for(int i = 0; i < N_INTEG; i++) {
        const double sfr = sfr_at(g, snia_life[i], run_params);
        for(int e = 0; e < 3; e++) ymu[e][i] = snia_fmu[i] * sfr * run_params->DustQSNIa[e];
    }
    for(int e = 0; e < 3; e++) {
        const double y = integrate(snia_mu, ymu[e], N_INTEG, SNIA_MU_MAX / N_INTEG, SNIA_MU_MAX);
        for(int i = 0; i < N_INTEG; i++) yphi[e][i] = y * snia_imf[i];
        snia[e] = A * integrate(snia_mbin, yphi[e], N_INTEG, snia_mbin[0], BINARY_UP);
    }

    /* AGB */
    const int nagb = run_params->DustCountAGB;
    const int jagb = z_bin(Z, Z_GRID_7, DUST_METALGRID);
    double magb[DUST_MAXYIELDS], yagb[3][DUST_MAXYIELDS];
    for(int k = 0; k < nagb; k++) {
        magb[k] = run_params->DustMassAGB[k];
        const double w = agb_imf[k] * sfr_at(g, agb_life[k], run_params);
        for(int e = 0; e < 3; e++) yagb[e][k] = run_params->DustQAGB[e][k][jagb] * w;
    }
    for(int e = 0; e < 3; e++) {
        agb[e] = (1.0 - A) * integrate(magb, yagb[e], nagb, BINARY_LOW, AGB_UP)
               + integrate(magb, yagb[e], nagb, AGB_LOW, BINARY_LOW);
    }

    /* SNII */
    const int nsn = run_params->DustCountSN;
    const int jsn = (run_params->DustSNIIYields == 0) ? z_bin(Z, Z_GRID_7, DUST_METALGRID) : z_bin(Z, Z_GRID_NOMOTO, 4);
    double msn[DUST_MAXYIELDS], ysn[7][DUST_MAXYIELDS];
    for(int k = 0; k < nsn; k++) {
        msn[k] = run_params->DustMassSN[k];
        const double w = sn_imf[k] * sfr_at(g, sn_life[k], run_params);
        for(int e = 0; e < 7; e++) ysn[e][k] = run_params->DustQSN[e][k][jsn] * w;
    }
    const double low_sn = (nsn > 0) ? msn[0] : 0.0;
    for(int e = 0; e < 7; e++) {
        sn[e] = (1.0 - A) * integrate(msn, ysn[e], nsn, low_sn, BINARY_UP) + integrate(msn, ysn[e], nsn, BINARY_UP, SN_UP);
    }
}

/* DarkSAGEMode: where the substep's yields go -- the annuli forming stars this snapshot (DiscSFR),
 * else the stellar disc, else the gas; only annuli holding gas.  Returns 0 if none holds gas. */
static int production_shares(const struct GALAXY *g, double share[N_BINS])
{
    const float *w[3] = {g->DiscSFR, g->DiscStars, g->DiscGas};
    for(int k = 0; k < 3; k++) {
        double sum = 0.0;
        for(int i = 0; i < N_BINS; i++) sum += (g->DiscGas[i] > 0.0f) ? w[k][i] : 0.0;
        if(sum <= 0.0) continue;
        for(int i = 0; i < N_BINS; i++) share[i] = (g->DiscGas[i] > 0.0f) ? w[k][i] / sum : 0.0;
        return 1;
    }
    return 0;
}

/* DarkSAGEMode: local[i] is what annulus i does by itself.  DarkSAGEMode 3 keeps it (the galaxy
 * total is the sum, the annuli are evaluated separately); modes 1-2 share the galaxy-wide total
 * `bulk` over the annuli in its proportions, or in fallback[]'s if it is zero everywhere (as the
 * bulk SAGE26 recipes are shared over the annuli).  Returns the galaxy total. */
static double annulus_amounts(double local[N_BINS], const double bulk, const float fallback[N_BINS],
                              const struct params *run_params)
{
    double sum = 0.0, fsum = 0.0;
    for(int i = 0; i < N_BINS; i++) sum += local[i];
    if(run_params->DarkSAGEMode == 3) return sum;
    for(int i = 0; i < N_BINS; i++) fsum += fallback[i];
    for(int i = 0; i < N_BINS; i++) {
        if(sum > 0.0) local[i] *= bulk / sum;
        else local[i] = (fsum > 0.0) ? bulk * fallback[i] / fsum : 0.0;
    }
    return bulk;
}

/*
 * dust_production -- one substep of metal and dust production for galaxy p (Dusty-SAGE
 * produce_metals_dust()).  Mode 2 adds the yields to MetalsColdGas (to the central's hot phase
 * when there is too little cold gas) and turns the condensed part into ColdDust; mode 1 only
 * makes dust, capped by the metals SAGE26 put into the cold gas this substep (DustMetalsStep).
 * Dust: AGB stars condense delta (C - 0.75 O) if C/O > 1, else delta (C + N + O); SNII
 * condense delta (C + O) + 16 delta (Mg/24 + Si/28 + S/32 + Ca/40 + Fe/56) (Popping et al.
 * 2017 eqs. 4-6); SNIa dust is off, as in the source.  DarkSAGEMode: the metals and dust go to
 * the annuli by production_shares().
 */
static void dust_production(const int p, const int centralgal, const double dt, struct GALAXY *galaxies,
                            const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    /* Mode 1 makes no metals and caps the dust at what SAGE26 made this substep and at the
     * cold metals not yet dust: when any of these is empty nothing can form, so the yields
     * below are not worked out at all */
    if(run_params->DustySAGEMode == 1
       && (g->ColdGas <= DUST_COLD_MIN || g->DustMetalsStep <= 0.0f || g->MetalsColdGas - g->ColdDust <= 0.0f)) return;

    const double Z = get_metallicity(g->ColdGas, g->MetalsColdGas);
    double agb[3], sn[7], snia[3];
    element_rates(g, Z, agb, sn, snia, run_params);
    double share[N_BINS];
    const int annuli = (run_params->DarkSAGEMode >= 1) && production_shares(g, share);

    if(run_params->DustySAGEMode == 2) {
        double yield = 0.0;
        for(int e = 0; e < 3; e++) yield += agb[e] + snia[e];
        for(int e = 0; e < 7; e++) yield += sn[e];
        if(g->ColdGas > YIELD_COLD_MIN) {
            g->MetalsColdGas += yield * dt;
            if(annuli) for(int i = 0; i < N_BINS; i++) g->DiscGasMetals[i] += (float)(yield * dt * share[i]);
        }
        else add_metals_to_hot_reservoir(&galaxies[centralgal], run_params, yield * dt);
    }
    if(g->ColdGas <= DUST_COLD_MIN) return;

    double dust = 0.0;
    if(agb[2] > 0.0 && agb[0] / agb[2] > 1.0) dust += DELTA_AGB * (agb[0] - 0.75 * agb[2]);
    else dust += DELTA_AGB * (agb[0] + agb[1] + agb[2]);
    dust += DELTA_SN * (sn[0] + sn[1]);
    dust += 16.0 * DELTA_SN * (sn[2] / 24.0 + sn[3] / 28.0 + sn[4] / 32.0 + sn[5] / 40.0 + sn[6] / 56.0);
    dust *= dt;
    if(dust <= 0.0) return;

    if(run_params->DustySAGEMode == 1) {
        /* passive: no more than SAGE26 made, nor more than the cold gas's metals not yet dust */
        if(dust > g->DustMetalsStep) dust = g->DustMetalsStep;
        if(dust > g->MetalsColdGas - g->ColdDust) dust = g->MetalsColdGas - g->ColdDust;
        if(dust > 0.0) g->ColdDust += (float)dust;
    } else {
        if(dust > g->MetalsColdGas) dust = g->MetalsColdGas;
        g->ColdDust += (float)dust;
        g->MetalsColdGas -= (float)dust;
    }
    if(annuli && dust > 0.0) {
        for(int i = 0; i < N_BINS; i++) {
            g->DiscDust[i] += (float)(dust * share[i]);
            if(run_params->DustySAGEMode == 2) {
                g->DiscGasMetals[i] -= (float)(dust * share[i]);
                if(g->DiscGasMetals[i] < 0.0f) g->DiscGasMetals[i] = 0.0f;
            }
        }
    }
    if(dust > 0.0) g->DustFormationRate += (float)dust;   /* mass, a rate after evolve_galaxies() */
}

/* Grain growth in the ISM (Asano et al. 2013 eq. 20; Dusty-SAGE accrete_dust()):
 *   dD/dt = (1 - D / (f_max Z_metals)) f_H2 D / tau_acc,  tau_acc = tau_0 x 0.02 / Z,
 * tau_0 = DustGrowthTimescale: 20 Myr in Asano et al. and Triani et al. (2020 eq. 13, for 0.1 um
 * grains in clouds of 100 cm^-3 at 50 K); 100 Myr by default, which brings SAGE26's z = 0 dust
 * masses and dust-to-metal ratios to the observations Triani et al. compare with,
 * f_max = DustGrowthMaxDtoZ, the most of the metals growth can lock in dust: 0.5 by default,
 * where the source's form (limited by the gas-phase metals) stops; 1 is Asano as written,
 * f_H2 = H2 / gas, Z = Z_metals / gas, Z_metals all the cold metals as in Asano:
 * MetalsColdGas in mode 1, MetalsColdGas + ColdDust in mode 2 (the source used MetalsColdGas in
 * mode 2 too, which stops growth at dust = gas-phase metals, D/Z = 0.5).  Growth draws on the
 * gas-phase metals, Z_metals - D.  growth_amount() is the growth in gas of these masses over dt. */
static double growth_amount(const double gas, const double metals, const double dust, const double h2,
                            const double dt, const struct params *run_params)
{
    const double gas_phase = metals - dust;
    const double ceiling = run_params->DustGrowthMaxDtoZ * metals;
    if(gas <= 0.0 || dust <= 0.0 || gas_phase <= 0.0 || dust >= ceiling) return 0.0;
    const double Z = metals / gas;
    const double tacc = run_params->DustGrowthTimescale * SEC_PER_MEGAYEAR * run_params->Hubble_h / run_params->UnitTime_in_s * DUST_ZREF / Z;
    const double grow = (1.0 - dust / ceiling) * (h2 / gas) * dust / tacc * dt;
    if(grow <= 0.0) return 0.0;
    return (grow > gas_phase) ? gas_phase : grow;
}

/* Grain growth of galaxy p over dt; DarkSAGEMode: in each annulus from its own gas, metals, dust
 * and H2 (annulus_amounts()) */
static void dust_growth(const int p, const double dt, struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    const int all_metals = (run_params->DustySAGEMode == 2);
    double grow = growth_amount(g->ColdGas, g->MetalsColdGas + (all_metals ? g->ColdDust : 0.0f), g->ColdDust,
                                g->H2gas, dt, run_params);
    if(run_params->DarkSAGEMode >= 1) {
        double local[N_BINS];
        for(int i = 0; i < N_BINS; i++) {
            local[i] = growth_amount(g->DiscGas[i], g->DiscGasMetals[i] + (all_metals ? g->DiscDust[i] : 0.0f),
                                     g->DiscDust[i], g->DiscH2[i], dt, run_params);
        }
        grow = annulus_amounts(local, grow, g->DiscDust, run_params);
        double capped = 0.0;
        for(int i = 0; i < N_BINS; i++) {
            /* no annulus grows more than its gas-phase metals (mode 1 shares may ask for more) */
            const double gas_phase = all_metals ? g->DiscGasMetals[i] : g->DiscGasMetals[i] - g->DiscDust[i];
            if(local[i] > gas_phase) local[i] = (gas_phase > 0.0) ? gas_phase : 0.0;
            g->DiscDust[i] += (float)local[i];
            if(all_metals) g->DiscGasMetals[i] -= (float)local[i];
            capped += local[i];
        }
        if(run_params->DarkSAGEMode == 3) grow = capped;
    }
    if(grow <= 0.0) return;
    if(all_metals && grow > g->MetalsColdGas) grow = g->MetalsColdGas;
    g->ColdDust += (float)grow;
    if(all_metals) g->MetalsColdGas -= (float)grow;
    g->DustGrowthRate += (float)grow;
}

/* Destruction by supernova shocks (Asano et al. 2013 eqs. 12, 14; Dusty-SAGE destruct_dust()):
 * the SN rate R = stars / dt / m_*, m_* = int m phi dm / int_8^40 phi dm on the source's mass
 * grid; each SN sweeps m_swept = 1535 (Z/0.02 + 0.039)^-0.289 Msun clean with efficiency 0.1,
 * so tau_SN = ColdGas / (0.1 m_swept R) and dD/dt = D / tau_SN.  The destroyed dust returns
 * to the gas-phase metals (mode 2).  destruction_amount() is the dust destroyed in gas of these
 * masses over dt at SN rate rsn [1/yr]. */
static double destruction_amount(const double gas, const double metals, const double dust, const double rsn,
                                 const double dt, const struct params *run_params)
{
    if(gas <= 0.0 || dust <= 0.0 || !(rsn > 0.0)) return 0.0;
    const double Z = get_metallicity(gas, metals);
    const double m_swept = DUST_MSWEPT_MSUN * pow(Z / DUST_ZREF + 0.039, -0.289) * run_params->Hubble_h / 1.0e10;
    const double tsn = gas / (DUST_SN_ETA * m_swept * rsn) * SEC_PER_YEAR * run_params->Hubble_h / run_params->UnitTime_in_s;
    const double lost = dust / tsn * dt;
    return (lost > dust) ? dust : lost;
}

/* SN destruction in galaxy p over dt; DarkSAGEMode: in each annulus from its own gas, metals and
 * dust, with the SNe where the stars are forming this snapshot (DiscSFR, else the gas) */
static void dust_destruction(const int p, const double dt, struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    const double stars = g->DustStarsStep;
    if(stars <= 0.0 || g->ColdGas <= 0.0f || g->ColdDust <= 0.0f) return;
    if(run_params->DustTime[g->SnapNum] <= lifetime(SN_UP)) return;   /* no SN yet (source) */

    /* m_* depends on the IMF and the mass grid only: worked out on the first call */
    static double mstar = 0.0;
    if(mstar == 0.0) {
        double mass[N_INTEG], phi[N_INTEG], mphi[N_INTEG];
        for(int i = 0; i < N_INTEG; i++) {
            mass[i] = 1.0 + (SN_UP - 1.0) / (N_INTEG - i);
            phi[i] = imf(mass[i]);
            mphi[i] = mass[i] * phi[i];
        }
        mstar = integrate(mass, mphi, N_INTEG, mass[0], SN_UP) / integrate(mass, phi, N_INTEG, DUST_SN_MLOW, SN_UP);
    }
    if(!(mstar > 0.0)) return;
    const double rsn = stars / dt / mstar * run_params->UnitMass_in_g / run_params->UnitTime_in_s * SEC_PER_YEAR / SOLAR_MASS;
    double lost = destruction_amount(g->ColdGas, g->MetalsColdGas, g->ColdDust, rsn, dt, run_params);
    if(run_params->DarkSAGEMode >= 1) {
        double sfr_sum = 0.0, gas_sum = 0.0, local[N_BINS];
        for(int i = 0; i < N_BINS; i++) {
            sfr_sum += g->DiscSFR[i];
            gas_sum += g->DiscGas[i];
        }
        for(int i = 0; i < N_BINS; i++) {
            const double f = (sfr_sum > 0.0) ? g->DiscSFR[i] / sfr_sum : ((gas_sum > 0.0) ? g->DiscGas[i] / gas_sum : 0.0);
            local[i] = destruction_amount(g->DiscGas[i], g->DiscGasMetals[i], g->DiscDust[i], rsn * f, dt, run_params);
        }
        lost = annulus_amounts(local, lost, g->DiscDust, run_params);
        for(int i = 0; i < N_BINS; i++) {
            if(local[i] > g->DiscDust[i]) local[i] = g->DiscDust[i];
            g->DiscDust[i] -= (float)local[i];
            if(run_params->DustySAGEMode == 2) g->DiscGasMetals[i] += (float)local[i];
        }
    }
    if(lost > g->ColdDust) lost = g->ColdDust;
    g->ColdDust -= (float)lost;
    if(run_params->DustySAGEMode == 2) g->MetalsColdGas += (float)lost;
    g->DustDestructionRate += (float)lost;
}

/* Thermal sputtering of dust in hot gas of density rho at the virial temperature (Popping et
 * al. 2017 Sec. 3.5; Dusty-SAGE dust_thermal_sputtering()).  Grains of a = 0.1 um shrink at
 * da/dt = rho x, x = -3.2e-18 / m_p / ((T0/T)^2.5 + 1) cm^4 g^-1 s^-1, over the substep, and
 * the dust is lost on tau = 0.17 Gyr (a / 0.1 um)(1e-27 g cm^-3 / rho)((T0/T)^2.5 + 1), at
 * dM/dt = M / (tau / 3).  Fixes three source bugs that switched it off: da/dt is rho x (the
 * source divided), 4/3 is not integer division, and rho is in units of 1e-27 g cm^-3; and the
 * code density and time carry their h factors (the source left them out).
 * Returns the dust sputtered, which returns to the metals (mode 2). */
static double sputter(const double gas, float *dust, const double Rvir, const double Vvir, const double dt,
                      const struct params *run_params)
{
    if(*dust <= 0.0f || gas <= 0.0 || Vvir <= 0.0 || Rvir <= 0.0) return 0.0;
    const double temp = DUST_TVIR_COEFF * Vvir * Vvir;
    const double tfac = pow(DUST_SPUTTER_T0 / temp, DUST_SPUTTER_OMEGA) + 1.0;
    /* in cgs: code density is h^2 UnitDensity, code time UnitTime / h */
    const double h = run_params->Hubble_h;
    const double x = -DUST_SPUTTER_RATE_CGS / PROTONMASS / tfac;
    const double rho = gas / (4.0 / 3.0 * M_PI * Rvir * Rvir * Rvir) * run_params->UnitDensity_in_cgs * h * h;
    const double dt_s = dt * run_params->UnitTime_in_s / h;
    double a = DUST_GRAIN_CM + rho * x * dt_s;
    if(a < DUST_GRAIN_MIN_FRAC * DUST_GRAIN_CM) a = DUST_GRAIN_MIN_FRAC * DUST_GRAIN_CM;
    const double tau_s = DUST_SPUTTER_TAU0_MYR * SEC_PER_MEGAYEAR * (a / DUST_GRAIN_CM) / (rho / 1.0e-27) * tfac;
    double lost = *dust / (tau_s / 3.0) * dt_s;
    if(lost > *dust) lost = *dust;
    *dust -= (float)lost;
    return lost;
}

/* Sputtering of the hot, CGM and ejected dust of galaxy p, central or satellite (the source
 * sputtered only the central's; SAGE26 satellites keep hot gas) */
static void dust_sputtering(const int p, const double dt, struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    const int metals = (run_params->DustySAGEMode == 2);
    double d = sputter(g->HotGas, &g->HotDust, g->Rvir, g->Vvir, dt, run_params);
    if(metals) g->MetalsHotGas += (float)d;
    d = sputter(g->CGMgas, &g->CGMDust, g->Rvir, g->Vvir, dt, run_params);
    if(metals) g->MetalsCGMgas += (float)d;
    d = sputter(g->EjectedMass, &g->EjectedDust, g->Rvir, g->Vvir, dt, run_params);
    if(metals) g->MetalsEjectedMass += (float)d;
}

void dust_evolve(const int p, const int centralgal, const double dt, struct GALAXY *galaxies, const struct params *run_params)
{
    struct GALAXY *g = &galaxies[p];
    if(dt <= 0.0) {
        g->DustStarsStep = g->DustMetalsStep = 0.0f;
        return;
    }

    /* this substep's star formation joins the history the yields read (snapshot-mean SFR) */
    const int snap = g->SnapNum;
    if(snap >= 0 && snap < run_params->SimMaxSnaps) g->DustSfh[snap] += (float)(g->DustStarsStep / (dt * sfr_rate_divisor(g->SubstepsUsed)));
    g->DustSubsteps++;

    /* DarkSAGEMode: the annuli carry the cold dust (ColdDust == sum(DiscDust)) */
    if(run_params->DarkSAGEMode >= 1) darksage_sync_disc_dust(p, galaxies, run_params);
    dust_production(p, centralgal, dt, galaxies, run_params);
    dust_growth(p, dt, galaxies, run_params);
    dust_destruction(p, dt, galaxies, run_params);
    dust_sputtering(p, dt, galaxies, run_params);
    if(run_params->DarkSAGEMode >= 1) darksage_sync_disc_dust(p, galaxies, run_params);

    g->DustStarsStep = 0.0f;
    g->DustMetalsStep = 0.0f;
}
