/*
 * test_gadget4_reader.c -- unit tests for the GADGET-4 HDF5 merger-tree reader.
 *
 * Validates setup_forests_io_gadget4_hdf5 and load_forest_gadget4_hdf5 on
 * small tree files written in GADGET-4's layout (Header, Parameters,
 * TreeTable/Length and the TreeHalos datasets), with two storage variants:
 *
 *   A. the types of a default GADGET-4 build (as in the UchuuBox smoke test):
 *      int links and lengths, float masses/positions/velocities/spins,
 *      uint32 SubhaloIDMostbound, int64 SubhaloNr;
 *   B. the types of an IDS_64BIT + OUTPUT_IN_DOUBLEPRECISION build:
 *      uint64 SubhaloIDMostbound (values above 2^32) and double fields.
 *
 * For each variant, every field read into struct halo_data must equal the
 * written value (converted to the struct's C type). Each variant is read
 * from a file named `trees.hdf5` (GADGET-4's name for a single tree file)
 * and from `trees.0.hdf5` (SAGE's numbered name). A missing tree file must
 * make setup fail.
 *
 * The files are written into a private temporary directory and removed at
 * the end.
 *
 * Run: from tests/, `make test_gadget4_reader`.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <hdf5.h>

#include "../src/core_allvars.h"
#include "../src/core_mymalloc.h"
#include "../src/io/read_tree_gadget4_hdf5.h"
#include "test_framework.h"

#define NFORESTS 2
#define NHALOS_TOTAL 5
static const int32_t FOREST_NHALOS[NFORESTS] = {3, 2};

/* Directory holding the temporary tree files; set in main(). */
static char tmp_dir[MAX_STRING_LEN];

/* ========================================================================
   Synthetic halos. Links are forest-local indices, as GADGET-4 writes them.
   Forest 0: a main branch over snapshots 2, 1, 0.
   Forest 1: a central and one satellite at snapshot 2.
   ======================================================================== */

static const int32_t DESC[NHALOS_TOTAL]      = {-1,  0,  1, -1, -1};
static const int32_t FIRSTPROG[NHALOS_TOTAL] = { 1,  2, -1, -1, -1};
static const int32_t NEXTPROG[NHALOS_TOTAL]  = {-1, -1, -1, -1, -1};
static const int32_t FIRSTFOF[NHALOS_TOTAL]  = { 0,  1,  2,  0,  0};
static const int32_t NEXTFOF[NHALOS_TOTAL]   = {-1, -1, -1,  1, -1};
static const int32_t SNAPNUM[NHALOS_TOTAL]   = { 2,  1,  0,  2,  2};

/* Distinct per-halo values, so a misplaced or mis-strided read shows up. */
static int32_t len_of(const int i) { return 100 + 10 * i; }
static double mvir_of(const int i) { return 12.345678901234 + i; }
static double vec_of(const int i, const int k) { return 1.0 / 3.0 + 10.0 * i + k; }
static double vdisp_of(const int i) { return 50.123456789 + i; }
static double vmax_of(const int i) { return 150.987654321 + i; }
static int64_t subhalonr_of(const int i) { return 1000 + i; }

/* IDs above 2^32 for the 64-bit variant; the 32-bit variant stores the low word. */
static uint64_t id64_of(const int i) { return 5000000000ULL + 7ULL * (uint64_t) i; }
static uint32_t id32_of(const int i) { return 3000000000U + 7U * (uint32_t) i; }

/* ========================================================================
   HDF5 writing helpers
   ======================================================================== */

static int write_attr(hid_t grp, const char *name, hid_t type, const void *value)
{
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(grp, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    const int ok = attr >= 0 && H5Awrite(attr, type, value) >= 0;
    H5Aclose(attr);
    H5Sclose(space);
    return ok ? 0 : -1;
}

/* Write `data` (in memory type `mem_type`) as dataset `name` of file type `file_type`. */
static int write_dset(hid_t grp, const char *name, hid_t file_type, hid_t mem_type, const int ndim, const void *data)
{
    const hsize_t dims[2] = {NHALOS_TOTAL, 3};
    hid_t space = H5Screate_simple(ndim, dims, NULL);
    hid_t dset = H5Dcreate2(grp, name, file_type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const int ok = dset >= 0 && H5Dwrite(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0;
    H5Dclose(dset);
    H5Sclose(space);
    return ok ? 0 : -1;
}

/*
 * write_tree_file -- write a GADGET-4 tree file at <tmp_dir>/<fname>.
 * wide = 0: variant A (float fields, uint32 IDs); wide = 1: variant B (double, uint64).
 */
static int write_tree_file(const char *fname, const int wide)
{
    char path[2 * MAX_STRING_LEN];
    snprintf(path, sizeof(path), "%s/%s", tmp_dir, fname);
    hid_t fd = H5Fcreate(path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(fd < 0) return -1;
    int err = 0;

    /* Header: attribute types as written by GADGET-4 */
    hid_t hdr = H5Gcreate2(fd, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const int32_t numfiles = 1, lastsnap = 2;
    const uint64_t ntrees = NFORESTS, nhalos = NHALOS_TOTAL;
    err |= write_attr(hdr, "NumFiles", H5T_STD_I32LE, &numfiles);
    err |= write_attr(hdr, "LastSnapShotNr", H5T_STD_I32LE, &lastsnap);
    err |= write_attr(hdr, "Ntrees_Total", H5T_STD_U64LE, &ntrees);
    err |= write_attr(hdr, "Ntrees_ThisFile", H5T_STD_U64LE, &ntrees);
    err |= write_attr(hdr, "Nhalos_Total", H5T_STD_U64LE, &nhalos);
    err |= write_attr(hdr, "Nhalos_ThisFile", H5T_STD_U64LE, &nhalos);
    H5Gclose(hdr);

    hid_t par = H5Gcreate2(fd, "Parameters", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const double box = 25.0, om = 0.3089, ol = 0.6911, h = 0.6774;
    err |= write_attr(par, "BoxSize", H5T_IEEE_F64LE, &box);
    err |= write_attr(par, "Omega0", H5T_IEEE_F64LE, &om);
    err |= write_attr(par, "OmegaLambda", H5T_IEEE_F64LE, &ol);
    err |= write_attr(par, "HubbleParam", H5T_IEEE_F64LE, &h);
    H5Gclose(par);

    /* TreeTable/Length: int32 halo count per tree */
    hid_t tt = H5Gcreate2(fd, "TreeTable", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    {
        const hsize_t dims[1] = {NFORESTS};
        hid_t space = H5Screate_simple(1, dims, NULL);
        hid_t dset = H5Dcreate2(tt, "Length", H5T_STD_I32LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        err |= (dset < 0 || H5Dwrite(dset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, FOREST_NHALOS) < 0);
        H5Dclose(dset);
        H5Sclose(space);
    }
    H5Gclose(tt);

    /* TreeHalos */
    hid_t th = H5Gcreate2(fd, "TreeHalos", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    err |= write_dset(th, "TreeDescendant", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, DESC);
    err |= write_dset(th, "TreeFirstProgenitor", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, FIRSTPROG);
    err |= write_dset(th, "TreeNextProgenitor", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, NEXTPROG);
    err |= write_dset(th, "TreeFirstHaloInFOFgroup", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, FIRSTFOF);
    err |= write_dset(th, "TreeNextHaloInFOFgroup", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, NEXTFOF);
    err |= write_dset(th, "SnapNum", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, SNAPNUM);

    int32_t len[NHALOS_TOTAL];
    int64_t subnr[NHALOS_TOTAL];
    double mvir[NHALOS_TOTAL], vdisp[NHALOS_TOTAL], vmax[NHALOS_TOTAL];
    double pos[NHALOS_TOTAL][3], vel[NHALOS_TOTAL][3], spin[NHALOS_TOTAL][3];
    uint64_t id64[NHALOS_TOTAL];
    uint32_t id32[NHALOS_TOTAL];
    for(int i = 0; i < NHALOS_TOTAL; i++) {
        len[i] = len_of(i);
        subnr[i] = subhalonr_of(i);
        mvir[i] = mvir_of(i);
        vdisp[i] = vdisp_of(i);
        vmax[i] = vmax_of(i);
        for(int k = 0; k < 3; k++) {
            pos[i][k] = vec_of(i, k);
            vel[i][k] = -vec_of(i, k);
            spin[i][k] = 0.5 * vec_of(i, k);
        }
        id64[i] = id64_of(i);
        id32[i] = id32_of(i);
    }
    err |= write_dset(th, "SubhaloLen", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, len);
    err |= write_dset(th, "SubhaloNr", H5T_STD_I64LE, H5T_NATIVE_INT64, 1, subnr);

    /* HDF5 converts the double arrays to float on write for variant A */
    const hid_t real_type = wide ? H5T_IEEE_F64LE : H5T_IEEE_F32LE;
    err |= write_dset(th, "Group_M_Crit200", real_type, H5T_NATIVE_DOUBLE, 1, mvir);
    err |= write_dset(th, "SubhaloVelDisp", real_type, H5T_NATIVE_DOUBLE, 1, vdisp);
    err |= write_dset(th, "SubhaloVmax", real_type, H5T_NATIVE_DOUBLE, 1, vmax);
    err |= write_dset(th, "SubhaloPos", real_type, H5T_NATIVE_DOUBLE, 2, pos);
    err |= write_dset(th, "SubhaloVel", real_type, H5T_NATIVE_DOUBLE, 2, vel);
    err |= write_dset(th, "SubhaloSpin", real_type, H5T_NATIVE_DOUBLE, 2, spin);
    if(wide) {
        err |= write_dset(th, "SubhaloIDMostbound", H5T_STD_U64LE, H5T_NATIVE_UINT64, 1, id64);
    } else {
        err |= write_dset(th, "SubhaloIDMostbound", H5T_STD_U32LE, H5T_NATIVE_UINT32, 1, id32);
    }
    H5Gclose(th);

    err |= H5Fclose(fd) < 0;
    return err ? -1 : 0;
}

static void init_run_params(struct params *run_params)
{
    memset(run_params, 0, sizeof(*run_params));
    snprintf(run_params->SimulationDir, MAX_STRING_LEN, "%s", tmp_dir);
    snprintf(run_params->TreeName, MAX_STRING_LEN, "trees");
    snprintf(run_params->TreeExtension, MAX_STRING_LEN, ".hdf5");
    run_params->TreeType = gadget4_hdf5;
    run_params->FirstFile = 0;
    run_params->LastFile = 0;
    run_params->NumSimulationTreeFiles = 1;
    run_params->ForestDistributionScheme = uniform_in_forests;
    run_params->BoxSize = 25.0;
    run_params->Omega = 0.3089;
    run_params->OmegaLambda = 0.6911;
    run_params->Hubble_h = 0.6774;
}

/* ========================================================================
   Tests
   ======================================================================== */

/*
 * check_variant -- write variant `wide` as <fname>, set up, load both forests
 * and compare every field with the written values.
 */
static void check_variant(const char *fname, const int wide)
{
    char title[256];
    snprintf(title, sizeof(title), "GADGET-4 reader: %s types read from '%s'",
             wide ? "64-bit ID / double" : "32-bit ID / float", fname);
    BEGIN_TEST(title);

    ASSERT_EQUAL_INT(0, write_tree_file(fname, wide), "wrote synthetic tree file");

    struct params run_params;
    init_run_params(&run_params);
    struct forest_info forests_info;
    memset(&forests_info, 0, sizeof(forests_info));

    const int status = setup_forests_io_gadget4_hdf5(&forests_info, 0, 1, &run_params);
    ASSERT_EQUAL_INT(EXIT_SUCCESS, status, "setup returns EXIT_SUCCESS");
    if(status == EXIT_SUCCESS) {
        ASSERT_TRUE(forests_info.totnforests == NFORESTS, "totnforests == 2");
        ASSERT_TRUE(forests_info.totnhalos == NHALOS_TOTAL, "totnhalos == 5");
        /* GalaxyIndex is built from (FileNr, original_treenr): each forest its own place in its file */
        ASSERT_TRUE(forests_info.original_treenr[0] == 0 && forests_info.original_treenr[1] == 1,
                    "original_treenr is each forest's place in its file (0, 1)");
        ASSERT_TRUE(fabs(forests_info.frac_volume_processed - 1.0) < 1e-12,
                    "one task reading the only file processes the whole volume");

        int g = 0;
        int all_links = 1, all_len = 1, all_snap = 1, all_subnr = 1, all_id = 1;
        int all_mvir = 1, all_vec = 1, all_vdisp = 1, all_vmax = 1;
        for(int64_t forestnr = 0; forestnr < NFORESTS; forestnr++) {
            struct halo_data *halos = NULL;
            const int64_t nh = load_forest_gadget4_hdf5(forestnr, &halos, &forests_info);
            char msg[128];
            snprintf(msg, sizeof(msg), "forest %d loads %d halos", (int) forestnr, FOREST_NHALOS[forestnr]);
            ASSERT_TRUE(nh == FOREST_NHALOS[forestnr] && halos != NULL, msg);
            if(nh != FOREST_NHALOS[forestnr] || halos == NULL) {
                g += FOREST_NHALOS[forestnr];
                continue;
            }
            for(int j = 0; j < nh; j++, g++) {
                const struct halo_data *hh = &halos[j];
                all_links &= hh->Descendant == DESC[g] && hh->FirstProgenitor == FIRSTPROG[g]
                    && hh->NextProgenitor == NEXTPROG[g] && hh->FirstHaloInFOFgroup == FIRSTFOF[g]
                    && hh->NextHaloInFOFgroup == NEXTFOF[g];
                all_len &= hh->Len == len_of(g);
                all_snap &= hh->SnapNum == SNAPNUM[g];
                all_subnr &= hh->SubhaloIndex == subhalonr_of(g);
                all_id &= hh->MostBoundID == (long long) (wide ? id64_of(g) : id32_of(g));
                all_mvir &= hh->Mvir == (float) mvir_of(g);
                all_vdisp &= hh->VelDisp == (float) vdisp_of(g);
                all_vmax &= hh->Vmax == (float) vmax_of(g);
                for(int k = 0; k < 3; k++) {
                    all_vec &= hh->Pos[k] == (float) vec_of(g, k) && hh->Vel[k] == (float) -vec_of(g, k)
                        && hh->Spin[k] == (float) (0.5 * vec_of(g, k));
                }
            }
            myfree(halos);
        }
        ASSERT_TRUE(all_links, "tree links (Descendant, progenitors, FOF) match");
        ASSERT_TRUE(all_len, "Len matches SubhaloLen");
        ASSERT_TRUE(all_snap, "SnapNum matches");
        ASSERT_TRUE(all_subnr, "SubhaloIndex matches the int64 SubhaloNr");
        ASSERT_TRUE(all_id, wide ? "MostBoundID matches the uint64 SubhaloIDMostbound (> 2^32)"
                                 : "MostBoundID matches the uint32 SubhaloIDMostbound");
        ASSERT_TRUE(all_mvir, "Mvir matches Group_M_Crit200");
        ASSERT_TRUE(all_vec, "Pos, Vel and Spin match");
        ASSERT_TRUE(all_vdisp && all_vmax, "VelDisp and Vmax match");

        cleanup_forests_io_gadget4_hdf5(&forests_info);
    }

    char path[2 * MAX_STRING_LEN];
    snprintf(path, sizeof(path), "%s/%s", tmp_dir, fname);
    unlink(path);
}

/* With neither trees.0.hdf5 nor trees.hdf5 present, setup must fail. */
static void test_missing_file_rejected(void)
{
    BEGIN_TEST("GADGET-4 reader: setup fails when no tree file exists");
    struct params run_params;
    init_run_params(&run_params);
    struct forest_info forests_info;
    memset(&forests_info, 0, sizeof(forests_info));
    H5Eset_auto2(H5E_DEFAULT, NULL, NULL); /* the failed open is expected */
    const int status = setup_forests_io_gadget4_hdf5(&forests_info, 0, 1, &run_params);
    ASSERT_TRUE(status != EXIT_SUCCESS, "setup does not return EXIT_SUCCESS");
}

int main(void)
{
    BEGIN_TEST_SUITE("GADGET-4 HDF5 TREE READER");

    const char *base = getenv("TMPDIR");
    snprintf(tmp_dir, sizeof(tmp_dir), "%s/sage26_g4_test_XXXXXX", (base != NULL && base[0] != '\0') ? base : "/tmp");
    if(mkdtemp(tmp_dir) == NULL) {
        perror("mkdtemp");
        return EXIT_FAILURE;
    }

    check_variant("trees.0.hdf5", 0);
    check_variant("trees.hdf5", 0);
    check_variant("trees.0.hdf5", 1);
    check_variant("trees.hdf5", 1);
    test_missing_file_rejected();

    rmdir(tmp_dir);

    END_TEST_SUITE();
    PRINT_TEST_SUMMARY();
    return TEST_EXIT_CODE();
}
