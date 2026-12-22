/*
 * test_galaxy_storage.c -- unit tests for the galaxy history and annulus storage.
 *
 * Validates: the galaxy record stays small because its per-snapshot histories and
 * DarkSAGE annulus arrays live in a separate float block; the block holds exactly the
 * arrays the switches need (DustSfh with DustySAGEMode, SFH/MH/ICS with SaveFull*,
 * annuli with DarkSAGEMode); a copied galaxy gets its own history, not a shared one;
 * and every galaxy keeps its own, unchanged history when the arrays grow.
 *
 * Run: from tests/, `make test_build/test_galaxy_storage && ./test_build/test_galaxy_storage`.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_framework.h"
#include "../src/core_allvars.h"
#include "../src/core_mymalloc.h"
#include "../src/model_misc.h"

/* Largest record allowed: the fixed fields plus one pointer per moved array.  Shin-Uchuu's
 * largest forest (126 million haloes) then needs about 150 GB instead of 1.4 TB per array. */
static const size_t MAX_RECORD_BYTES = 1300;

/* Snapshots in the test runs: a Millennium-like 64. */
static const int NSNAP = 64;

/* Floats in the twelve DarkSAGE annulus arrays: nine of N_BINS, three of N_BINS + 1. */
#define ANNULUS_FLOATS (12 * N_BINS + 3)

static void set_all_off(struct params *rp)
{
    memset(rp, 0, sizeof(*rp));
    rp->SimMaxSnaps = NSNAP;
}

static void set_all_on(struct params *rp)
{
    set_all_off(rp);
    rp->DustySAGEMode = 1;
    rp->SaveFullSFH = rp->SaveFullMH = rp->SaveFullICS = 1;
    rp->DarkSAGEMode = 1;
}

/* Every moved array of galaxy g, in one list, so a test can visit them all. */
static void moved_arrays(struct GALAXY *g, float *arr[21], int len[21])
{
    float *a[21] = {g->DustSfh, g->SFHMassDisk, g->SFHMassBulge, g->MHMetalsDisk, g->MHMetalsBulge,
                    g->SFHMassICSDisrupt, g->SFHMassICSAccrete, g->MHMetalsICSDisrupt, g->MHMetalsICSAccrete,
                    g->DiscRadii, g->DiscGas, g->DiscStars, g->DiscGasMetals, g->DiscStarsMetals, g->DiscH2,
                    g->DiscHI, g->DiscSFR, g->DiscDust, g->Potential, g->DiscVcirc, g->VelDispStars};
    const int n[21] = {NSNAP, NSNAP, NSNAP, NSNAP, NSNAP, NSNAP, NSNAP, NSNAP, NSNAP,
                       N_BINS + 1, N_BINS, N_BINS, N_BINS, N_BINS, N_BINS, N_BINS, N_BINS, N_BINS,
                       N_BINS + 1, N_BINS + 1, N_BINS};
    for(int k = 0; k < 21; k++) {
        arr[k] = a[k];
        len[k] = n[k];
    }
}

/* Fill every moved array of g with value + k + j/1000 (k = array, j = element). */
static void fill(struct GALAXY *g, const float value)
{
    float *arr[21];
    int len[21];
    moved_arrays(g, arr, len);
    for(int k = 0; k < 21; k++) {
        for(int j = 0; j < len[k]; j++) arr[k][j] = value + k + j / 1000.0f;
    }
}

/* Point galaxies 0..n-1 at their slots, as SAGE does when it writes a galaxy. */
static void attach(struct GALAXY *gals, float *store, const int n, const struct params *rp)
{
    for(int i = 0; i < n; i++) galaxy_attach_store(&gals[i], galaxy_slot(store, i, rp), rp);
}

/* 1 if every moved array of g still holds what fill(g, value) wrote. */
static int holds(struct GALAXY *g, const float value)
{
    float *arr[21];
    int len[21];
    moved_arrays(g, arr, len);
    for(int k = 0; k < 21; k++) {
        for(int j = 0; j < len[k]; j++) {
            if(arr[k][j] != value + k + j / 1000.0f) return 0;
        }
    }
    return 1;
}

void test_galaxy_storage_record_size(void)
{
    /*
     * Asserts: sizeof(struct GALAXY) is at most MAX_RECORD_BYTES.
     * Setup: none; a compile-time property of the record.
     * Why: SAGE keeps one record per halo of a forest (HaloGal).  With nine 256-snapshot
     *      histories and the annuli inside it, the record was 11440 bytes and Shin-Uchuu's
     *      largest forest asked for 1.38 TB.  The moved arrays leave one pointer each.
     */
    BEGIN_TEST("Galaxy record is small");
    printf("  sizeof(struct GALAXY) = %zu bytes\n", sizeof(struct GALAXY));
    ASSERT_TRUE(sizeof(struct GALAXY) <= MAX_RECORD_BYTES, "record at most 1300 bytes");
}

void test_galaxy_storage_floats_per_config(void)
{
    /*
     * Asserts: galaxy_store_floats() counts exactly the arrays the switches need.
     * Setup: SimMaxSnaps = 64; switches turned on one at a time.
     * Why: DustSfh is read by passive and delayed dust (DustySAGEMode >= 1); SFH, MH and the
     *      four ICS histories only exist to be saved (SaveFullSFH/MH/ICS); the annuli only
     *      with DarkSAGEMode >= 1.  Everything off must cost nothing.
     */
    BEGIN_TEST("Block size follows the switches");
    struct params rp;

    set_all_off(&rp);
    ASSERT_EQUAL_INT(0, galaxy_store_floats(&rp), "all off: no block");

    rp.DustySAGEMode = 1;
    ASSERT_EQUAL_INT(NSNAP, galaxy_store_floats(&rp), "passive dust: DustSfh only");
    rp.DustySAGEMode = 2;
    ASSERT_EQUAL_INT(NSNAP, galaxy_store_floats(&rp), "delayed dust: DustSfh only");

    rp.SaveFullSFH = 1;
    ASSERT_EQUAL_INT(3 * NSNAP, galaxy_store_floats(&rp), "+ SaveFullSFH: two SFH arrays");
    rp.SaveFullMH = 1;
    ASSERT_EQUAL_INT(5 * NSNAP, galaxy_store_floats(&rp), "+ SaveFullMH: two MH arrays");
    rp.SaveFullICS = 1;
    ASSERT_EQUAL_INT(9 * NSNAP, galaxy_store_floats(&rp), "+ SaveFullICS: four ICS arrays");

    set_all_off(&rp);
    rp.DarkSAGEMode = 1;
    ASSERT_EQUAL_INT(ANNULUS_FLOATS, galaxy_store_floats(&rp), "DarkSAGEMode alone: the annuli");
}

void test_galaxy_storage_off_is_null(void)
{
    /*
     * Asserts: with every switch off, all moved arrays are NULL.
     * Setup: a one-galaxy array made with everything off.
     * Why: an array that is not allocated must not point anywhere, so a missing guard in
     *      the physics crashes at once instead of writing into another galaxy's data.
     */
    BEGIN_TEST("Arrays not needed are NULL");
    struct params rp;
    set_all_off(&rp);
    float *store = NULL;
    struct GALAXY *gals = galaxy_array_resize(NULL, &store, 0, 1, &rp);
    attach(gals, store, 1, &rp);

    float *arr[21];
    int len[21];
    moved_arrays(&gals[0], arr, len);
    int nnull = 0;
    for(int k = 0; k < 21; k++) nnull += (arr[k] == NULL);
    ASSERT_EQUAL_INT(21, nnull, "all 21 moved arrays NULL");

    myfree(gals);
}

void test_galaxy_storage_copy_keeps_own_history(void)
{
    /*
     * Asserts: galaxy_copy() gives the copy the same values but its own arrays.
     * Setup: two galaxies, everything on; galaxy 0 filled, copied into galaxy 1, then
     *        galaxy 1 changed.
     * Why: SAGE copies a progenitor's record into the working array and back into HaloGal.
     *      A plain struct copy would share the history, and the descendant's star formation
     *      would then rewrite the progenitor's already finished (and saved) history.
     */
    BEGIN_TEST("A copy has its own history");
    struct params rp;
    set_all_on(&rp);
    float *store = NULL;
    struct GALAXY *gals = galaxy_array_resize(NULL, &store, 0, 2, &rp);
    attach(gals, store, 1, &rp);

    fill(&gals[0], 1.0f);
    gals[0].StellarMass = 3.5f;
    galaxy_copy(&gals[1], galaxy_slot(store, 1, &rp), &gals[0], &rp);

    ASSERT_TRUE(gals[1].StellarMass == 3.5f, "scalar fields copied");
    ASSERT_TRUE(holds(&gals[1], 1.0f), "history and annuli values copied");
    ASSERT_TRUE(gals[1].SFHMassDisk != gals[0].SFHMassDisk && gals[1].DiscGas != gals[0].DiscGas,
                "copy points at its own arrays");

    fill(&gals[1], 7.0f);
    ASSERT_TRUE(holds(&gals[0], 1.0f), "changing the copy leaves the original unchanged");

    myfree(store);
    myfree(gals);
}

void test_galaxy_storage_survives_growth(void)
{
    /*
     * Asserts: after galaxy_array_resize() grows the array, every galaxy still holds its own
     *          values in its own slot of the moved block, and a new galaxy has its own arrays.
     * Setup: four galaxies filled with 10, 20, 30, 40; grown to 50000 galaxies, enough that
     *        realloc moves both the records and the block.
     * Why: the pointers point into the block; if the block moves, stale pointers would read
     *      freed memory.  SAGE grows the arrays mid-forest (core_build_model.c).
     */
    BEGIN_TEST("Histories survive the arrays growing");
    struct params rp;
    set_all_on(&rp);
    float *store = NULL;
    struct GALAXY *gals = galaxy_array_resize(NULL, &store, 0, 4, &rp);
    attach(gals, store, 4, &rp);
    for(int i = 0; i < 4; i++) fill(&gals[i], 10.0f * (i + 1));

    const int big = 50000;
    gals = galaxy_array_resize(gals, &store, 4, big, &rp);

    int ok = 1;
    for(int i = 0; i < 4; i++) ok &= holds(&gals[i], 10.0f * (i + 1));
    ASSERT_TRUE(ok, "the four old galaxies keep their values");

    const size_t nf = galaxy_store_floats(&rp);
    ok = 1;
    for(int i = 0; i < 4; i++) ok &= (gals[i].DustSfh == store + (size_t) i * nf);
    ASSERT_TRUE(ok, "every old galaxy points at its own slot of the moved block");

    galaxy_attach_store(&gals[big - 1], galaxy_slot(store, big - 1, &rp), &rp);
    fill(&gals[big - 1], 99.0f);
    ok = 1;
    for(int i = 0; i < 4; i++) ok &= holds(&gals[i], 10.0f * (i + 1));
    ASSERT_TRUE(ok && holds(&gals[big - 1], 99.0f), "a new galaxy writes only its own slot");

    myfree(store);
    myfree(gals);
}

int main(void)
{
    BEGIN_TEST_SUITE("Galaxy history and annulus storage");

    test_galaxy_storage_record_size();
    test_galaxy_storage_floats_per_config();
    test_galaxy_storage_off_is_null();
    test_galaxy_storage_copy_keeps_own_history();
    test_galaxy_storage_survives_growth();

    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();

    return TEST_EXIT_CODE();
}
