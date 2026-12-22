/*
 * sage.c -- top-level SAGE run controller.
 *
 * Provides run_sage() (reads parameters, sets up I/O, drives the per-forest
 * loop, writes output) and finalize_sage() (post-run checks, master HDF5
 * file, memory/timing reports).  The file-private sage_per_forest() handles
 * one forest: loads halos, calls construct_galaxies(), and saves galaxies.
 * The file-private convert_trees_to_lhalo() is a utility path that converts
 * any supported tree format to LHaloTree binary.  With MentariSEDOn,
 * mentari_prepare() finds the Python for the SED post-processing before the
 * run and mentari_run() has each task write its galaxies' light afterwards.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>

#include <fcntl.h> //open/close
#include <unistd.h> //pwrite

#ifdef MPI
#include <mpi.h>
#endif

#include "sage.h"
#include "core_allvars.h"
#include "core_init.h"
#include "core_read_parameter_file.h"
#include "core_io_tree.h"
#include "core_mymalloc.h"
#include "core_build_model.h"
#include "model_starformation_and_feedback.h"
#include "core_save.h"
#include "core_utils.h"
#include "model_misc.h"
#include "progressbar.h"

#ifdef HDF5
#include "io/save_gals_hdf5.h"
#endif

/* File-private functions */
static int32_t sage_per_forest(const int64_t forestnr, struct save_info *save_info,
                        struct forest_info *forest_info, struct params *run_params);
/* convert any supported tree format to the lhalo-binary format */
static int convert_trees_to_lhalo(const int ThisTask, const int NTasks, struct params *run_params, struct forest_info *forest_info);
/* MentariSEDOn: the SED post-processing (sed/mentari_sed.py) */
static int32_t mentari_prepare(struct params *run_params);
static int32_t mentari_run(const struct params *run_params);

/* The post-processing script, in the folder SAGE26 was built in. */
#define MENTARI_SCRIPT ROOT_DIR "/sed/mentari_sed.py"
/* Room for a command line: the Python, the script, a model file and the options. */
#define MENTARI_CMD_LEN (8 * MAX_STRING_LEN)
/* The first Python on the PATH with the packages the script needs. */
static const char MENTARI_FIND_PYTHON[] =
    "for py in $(which -a python3 python 2>/dev/null); do "
    "\"$py\" -c 'import numpy, h5py, scipy' >/dev/null 2>&1 && { echo \"$py\"; exit 0; }; "
    "done; exit 1";


/*
 * run_sage -- execute a complete SAGE run for one MPI task.
 *
 * Reads the parameter file, initialises physics (init()), opens output files,
 * sets up tree I/O (setup_forests_io()), then iterates over all forests on
 * this task: for each forest calls sage_per_forest() with a progress bar
 * update, then finalises output (finalize_galaxy_files()).
 * Returns EXIT_SUCCESS or a negative SAGE error code.
 */
int run_sage(const int ThisTask, const int NTasks, const char *param_file, void **params)
{
    struct params *run_params = malloc(sizeof(*run_params));
    if(run_params == NULL) {
        fprintf(stderr,"Error: On ThisTask = %d (out of NTasks = %d), failed to allocate memory "\
                "for the C-struct to to hold the run params. Requested size = %zu bytes...returning\n",
                ThisTask, NTasks, sizeof(*run_params));
        return MALLOC_FAILURE;
    }
    run_params->ThisTask = ThisTask;
    run_params->NTasks = NTasks;
    /* freed after each forest; only allocated when a history or annulus array is on */
    run_params->GalStore = run_params->HaloGalStore = NULL;
    *params = run_params;

    int32_t status = read_parameter_file(param_file, run_params);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    /* Before any trees: a missing Python or an unknown band stops the run now, not at its end. */
    if(run_params->MentariSEDOn) {
        status = mentari_prepare(run_params);
        if(status != EXIT_SUCCESS) {
            return status;
        }
    }

    /* Now start the model */
    struct timeval tstart;
    gettimeofday(&tstart, NULL);

    struct forest_info forest_info;
    memset(&forest_info, 0, sizeof(struct forest_info));
    forest_info.totnforests = 0;
    forest_info.totnhalos = 0;
    forest_info.nforests_this_task = 0;
    forest_info.nhalos_this_task = 0;

    /* setup the forests reading, and then distribute the forests over the Ntasks */
    status = setup_forests_io(run_params, &forest_info, ThisTask, NTasks);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    if(forest_info.totnforests < 0 || forest_info.nforests_this_task < 0) {
        fprintf(stderr,"Error: Bug in code totnforests = %"PRId64" and nforests (on this task) = %"PRId64" should both be at least 0\n",
                forest_info.totnforests, forest_info.nforests_this_task);
        return EXIT_FAILURE;
    }


    // If we're creating a binary output, we need to be careful.
    // The binary output contains an 32 bit header that contains the number of trees processed.
    // Hence let's make sure that the number of trees assigned to this task doesn't exceed an 32 bit number.
    if((run_params->OutputFormat == sage_binary) && (forest_info.nforests_this_task > INT_MAX)) {
        fprintf(stderr, "When creating the binary output, we must write a 32 bit header describing the number of trees processed.\n"
                        "However, task %d is processing %"PRId64" forests which is above the 32 bit limit.\n"
                        "Either change the output format to HDF5 or increase the number of cores processing your trees.\n",
                        ThisTask, forest_info.nforests_this_task);
        return EXIT_FAILURE;
    }

    /* If we are converting the input mergertree into the lhalo-binary format,
       then we just run the relevant converter: MS 12/10/2022 */
    if(run_params->OutputFormat == lhalo_binary_output) {
        return convert_trees_to_lhalo(ThisTask, NTasks, run_params, &forest_info);
    }

    /* If we are here, then we need to run the SAM */
    init(run_params);

    /* init needs to run before (potentially) jumping to 'cleanup' ->
       otherwise unallocated run_params->Age will get freed and result
       in an error. MS 12/10/2022
    */
    if(forest_info.nforests_this_task == 0) {
        fprintf(stderr,"ThisTask=%d no forests to process...skipping\n",ThisTask);
        goto cleanup;
    }

    const int64_t Nforests = forest_info.nforests_this_task;

    struct save_info save_info;
    // Allocate memory for the total number of galaxies for each output snapshot (across all forests).
    // Calloc because we start with no galaxies.
    save_info.tot_ngals = mycalloc(run_params->NumSnapOutputs, sizeof(*(save_info.tot_ngals)));
    CHECK_POINTER_AND_RETURN_ON_NULL(save_info.tot_ngals,
                                     "Failed to allocate %d elements of size %zu for save_info.tot_ngals", run_params->NumSnapOutputs,
                                     sizeof(*(save_info.tot_ngals)));

    // Allocate memory for the number of galaxies at each output snapshot for each forest.
    save_info.forest_ngals = mycalloc(run_params->NumSnapOutputs, sizeof(*(save_info.forest_ngals)));
    CHECK_POINTER_AND_RETURN_ON_NULL(save_info.forest_ngals,
                                     "Failed to allocate %d elements of size %zu for save_info.tot_ngals", run_params->NumSnapOutputs,
                                     sizeof(*(save_info.forest_ngals)));

    for(int32_t snap_idx = 0; snap_idx < run_params->NumSnapOutputs; snap_idx++) {
        // Using calloc removes the need to zero out the memory explicitly.
        save_info.forest_ngals[snap_idx] = mycalloc(Nforests, sizeof(*(save_info.forest_ngals[snap_idx])));
        CHECK_POINTER_AND_RETURN_ON_NULL(save_info.forest_ngals[snap_idx],
                                         "Failed to allocate %"PRId64" elements of size %zu for save_info.tot_ngals[%d]", Nforests,
                                         sizeof(*(save_info.forest_ngals[snap_idx])), snap_idx);
    }

#ifdef VERBOSE
    fprintf(stdout,"Task %d working on %"PRId64" forests covering %.3f fraction of the volume\n",
            ThisTask, Nforests, forest_info.frac_volume_processed);
    fflush(stdout);
#endif

    /* open all the output files corresponding to this tree file (specified by rank) */
    status = initialize_galaxy_files(ThisTask, &forest_info, &save_info, run_params);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    run_params->interrupted = 0;
#ifdef VERBOSE
    if(ThisTask == 0) {
        init_my_progressbar(stdout, Nforests, &(run_params->interrupted));
    }
#endif

    for(int64_t forestnr = 0; forestnr < Nforests; forestnr++) {
#ifdef VERBOSE
        if(ThisTask == 0) {
            my_progressbar(stdout, forestnr, &(run_params->interrupted));
            fflush(stdout);
        }
#endif

        /* the millennium tree is really a collection of trees, viz., a forest */
        status = sage_per_forest(forestnr, &save_info, &forest_info, run_params);
        if(status != EXIT_SUCCESS) {
            return status;
        }
    }

    status = finalize_galaxy_files(&forest_info, &save_info, run_params);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    for(int snap_idx = 0; snap_idx < run_params->NumSnapOutputs; snap_idx++) {
        myfree(save_info.forest_ngals[snap_idx]);
    }
    myfree(save_info.forest_ngals);
    myfree(save_info.tot_ngals);

#ifdef VERBOSE
    if(ThisTask == 0) {
        finish_myprogressbar(stdout, &(run_params->interrupted));
    }


    struct timeval tend;
    gettimeofday(&tend, NULL);
    char *time_string = get_time_string(tstart, tend);
    fprintf(stderr,"ThisTask = %d done processing all forests assigned. Time taken = %s\n", ThisTask, time_string);
    free(time_string);
    fflush(stdout);
#endif

cleanup:
    /* sage is done running -> do the cleanup */
    cleanup_forests_io(run_params->TreeType, &forest_info);
    if(status == EXIT_SUCCESS) {
        //free Ages. But first
        //reset Age to the actual allocated address
        run_params->Age--;
        myfree(run_params->Age);
    }

    return status;
}


/*
 * finalize_sage -- run post-simulation checks and write the HDF5 master file.
 *
 * Verifies baryon conservation (if enabled), writes the HDF5 master catalogue
 * (if HDF5 output), prints memory and timing stats, and frees run_params.
 * Returns EXIT_SUCCESS or a negative SAGE error code.
 */
int32_t finalize_sage(void *params)
{

    int32_t status;

    struct params *run_params = (struct params *) params;

    switch(run_params->OutputFormat)
        {
        case(sage_binary):
            {
                status = EXIT_SUCCESS;
                break;
            }

#ifdef HDF5
        case(sage_hdf5):
            {
                status = create_hdf5_master_file(run_params);
#ifdef VERBOSE
                /* Check if anything was not cleaned up */
                ssize_t nleaks = H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL);
                if(nleaks > 0) {
                    fprintf(stderr,"Warning: Looks like there are %zd leaks associated with the hdf5 files.\n", nleaks);
#define CHECK_SPECIFIC_HDF5_LEAK(objtype, h5_obj_type) {    \
            nleaks = H5Fget_obj_count(H5F_OBJ_ALL, h5_obj_type);\
            if(nleaks > 0) {\
                fprintf(stderr, "Number of open %s = %zd\n", #objtype, nleaks);\
            }\
        }
                    CHECK_SPECIFIC_HDF5_LEAK("files", H5F_OBJ_FILE);
                    CHECK_SPECIFIC_HDF5_LEAK("datasets", H5F_OBJ_DATASET);
                    CHECK_SPECIFIC_HDF5_LEAK("groups", H5F_OBJ_GROUP);
                    CHECK_SPECIFIC_HDF5_LEAK("datatypes", H5F_OBJ_DATATYPE);
                    CHECK_SPECIFIC_HDF5_LEAK("attributes", H5F_OBJ_ATTR);
#undef CHECK_SPECIFIC_HDF5_LEAK
                }
#endif
                break;
            }
#endif
            /* For converting input mergertrees into the lhalo-binary format,
               there is no final cleanup required */
        case(lhalo_binary_output):
            {
                status = EXIT_SUCCESS;
                break;
            }

        default:
            {
                status = EXIT_SUCCESS;
                break;
            }
        }

// #ifdef VERBOSE
//     report_sf_clamp_counts();
// #endif

    /* Each task's model file is closed by now: write its galaxies' light beside it. */
    if(status == EXIT_SUCCESS && run_params->MentariSEDOn) {
        status = mentari_run(run_params);
    }

    free(run_params);

    return status;
}

// Local Functions //

/*
 * mentari_options -- the options both Mentari calls share: the method
 * (MentariSEDOn 1 or 2), the output level, the spectra controls,
 * compression with CompressOutputOn, and, when set, the bands.
 */
static void mentari_options(const struct params *run_params, char *buf, const size_t len)
{
    const char *compress = run_params->CompressOutputOn ? (run_params->MentariICSOn ? " --compress --ics" : " --compress")
                                                        : (run_params->MentariICSOn ? " --ics" : "");
    const int n = snprintf(buf, len,
                           " --method %d --level %d%s --spectra-set %d --spectra-min-logmass %.17g"
                           " --spectra-wave-min %.17g --spectra-wave-max %.17g",
                           run_params->MentariSEDOn, run_params->MentariOutput, compress, run_params->MentariSpectra,
                           run_params->MentariSpectraMinLogMass, run_params->MentariSpectraWaveMin,
                           run_params->MentariSpectraWaveMax);
    if(run_params->MentariBands[0] != '\0' && n > 0 && (size_t) n < len) {
        snprintf(buf + n, len - n, " --bands %s", run_params->MentariBands);
    }
}


/*
 * mentari_prepare -- find the Python for MentariSEDOn and check the script.
 *
 * Takes the first python3 or python on the PATH that imports numpy, h5py and
 * scipy, keeps its path in run_params->MentariPython, then runs the script's
 * --check, which loads Mentari's tables and refuses unknown bands.  Runs on
 * every task before the trees are read.  Returns EXIT_SUCCESS or
 * INVALID_OPTION_IN_PARAMS with the fix on stderr.
 */
static int32_t mentari_prepare(struct params *run_params)
{
    FILE *pipe = popen(MENTARI_FIND_PYTHON, "r");
    if(pipe == NULL || fgets(run_params->MentariPython, MAX_STRING_LEN, pipe) == NULL) {
        run_params->MentariPython[0] = '\0';
    }
    if(pipe != NULL) {
        pclose(pipe);
    }
    run_params->MentariPython[strcspn(run_params->MentariPython, "\r\n")] = '\0';
    if(run_params->MentariPython[0] == '\0') {
        fprintf(stderr, "Error: MentariSEDOn = 1 needs a Python with numpy, h5py and scipy on the PATH; "
                        "none was found.  Install them with\n  python3 -m pip install -r %s/requirements.txt\n",
                ROOT_DIR);
        return INVALID_OPTION_IN_PARAMS;
    }

    char options[3 * MAX_STRING_LEN], cmd[MENTARI_CMD_LEN];
    mentari_options(run_params, options, sizeof(options));
    snprintf(cmd, sizeof(cmd), "\"%s\" \"%s\" --check%s", run_params->MentariPython, MENTARI_SCRIPT, options);
    if(system(cmd) != 0) {
        fprintf(stderr, "Error: MentariSEDOn = 1, but the SED post-processing check failed:\n  %s\n", cmd);
        return INVALID_OPTION_IN_PARAMS;
    }
    if(run_params->ThisTask == 0) {
        fprintf(stdout, "MentariSEDOn: the SED post-processing will run in %s\n", run_params->MentariPython);
    }
    return EXIT_SUCCESS;
}


/*
 * mentari_run -- write this task's galaxies' light (MentariSEDOn).
 *
 * Runs sed/mentari_sed.py on <OutputDir>/<FileNameGalaxies>_<task>.hdf5, which
 * writes <FileNameGalaxies>_sed_<task>.hdf5 beside it, so the work is shared
 * out as the run was.  Every task prints its start and finish; task 0 also
 * draws a progress bar, as SAGE26 does for the trees.  Returns EXIT_SUCCESS or FILE_NOT_FOUND if the script
 * fails (the model file itself is complete either way).
 */
static int32_t mentari_run(const struct params *run_params)
{
    char options[3 * MAX_STRING_LEN], cmd[MENTARI_CMD_LEN], histories[3 * MAX_STRING_LEN + 32];
    mentari_options(run_params, options, sizeof(options));
    /* The histories the SaveFull* toggles leave out of the model file (HistoriesSideFile) */
    histories[0] = '\0';
    char side[3 * MAX_STRING_LEN];
    snprintf(side, sizeof(side), "%s/%s_histories_%d.hdf5", run_params->OutputDir, run_params->FileNameGalaxies,
             run_params->ThisTask);
    if(run_params->HistoriesSideFile) {
        snprintf(histories, sizeof(histories), " --histories \"%s\"", side);
    }
    snprintf(cmd, sizeof(cmd), "\"%s\" \"%s\" \"%s/%s_%d.hdf5\" --alist \"%s\"%s%s%s",
             run_params->MentariPython, MENTARI_SCRIPT, run_params->OutputDir, run_params->FileNameGalaxies,
             run_params->ThisTask, run_params->FileWithSnapList, options, histories,
             run_params->ThisTask == 0 ? " --progress" : "");
    if(system(cmd) != 0) {
        fprintf(stderr, "Error: the SED post-processing failed on task %d:\n  %s\n", run_params->ThisTask, cmd);
        if(run_params->HistoriesSideFile) {
            fprintf(stderr, "The histories it reads are kept in %s, to rerun it by hand.\n", side);
        }
        return FILE_NOT_FOUND;
    }
    /* Read: the side file is no longer needed. */
    if(run_params->HistoriesSideFile && remove(side) != 0) {
        fprintf(stderr, "Warning: could not delete %s\n", side);
    }
    return EXIT_SUCCESS;
}

/*
 * sage_per_forest -- load and process one forest.
 *
 * Loads the halo array via load_forest(), allocates galaxy arrays, calls
 * construct_galaxies() for the top-level FOF halo, then saves galaxies via
 * save_galaxies() and frees temporary arrays.
 * Returns EXIT_SUCCESS or a negative SAGE error code.
 */
static int32_t sage_per_forest(const int64_t forestnr, struct save_info *save_info,
                        struct forest_info *forest_info, struct params *run_params)
{
    int32_t status = EXIT_FAILURE;

    /*  galaxy data  */
    struct GALAXY  *Gal = NULL, *HaloGal = NULL;

    /* simulation merger-tree data */
    struct halo_data *Halo = NULL;

    /*  auxiliary halo data  */
    struct halo_aux_data  *HaloAux = NULL;

    /* nhalos is meaning-less for consistent-trees until *AFTER* the forest has been loaded */
    const int64_t nhalos = load_forest(run_params, forestnr, &Halo, forest_info);
    if(nhalos < 0) {
        fprintf(stderr,"Error during loading forestnum =  %"PRId64"...exiting\n", forestnr);
        return nhalos;
    }

    /* HaloGal keeps every galaxy of the forest at every snapshot, about one per halo, so it
     * starts at nhalos.  Gal only holds the galaxies of the FOF group being evolved, so it
     * starts small; both grow in core_build_model.c when needed.  Each comes with its
     * history/annulus block (galaxy_array_resize() in model_misc.c). */
    int maxgals = (int)(MAXGALFAC * nhalos);
    if(maxgals < MIN_GALAXY_ARRAY) maxgals = MIN_GALAXY_ARRAY;

    HaloAux = mymalloc(nhalos * sizeof(HaloAux[0]));
    HaloGal = galaxy_array_resize(NULL, &run_params->HaloGalStore, 0, maxgals, run_params);
    run_params->MaxWorkingGals = MIN_GALAXY_ARRAY;
    Gal = galaxy_array_resize(NULL, &run_params->GalStore, 0, run_params->MaxWorkingGals, run_params);

    for(int i = 0; i < nhalos; i++) {
        HaloAux[i].HaloFlag = 0;
        HaloAux[i].NGalaxies = 0;
        HaloAux[i].DoneFlag = 0;
    }

    int numgals = 0;

    /* SAGE processes each forest on a tree-by-tree (vertical) basis */
    int32_t galaxycounter = 0;

    /* First run construct_galaxies outside for loop -> takes care of the main tree */
    status = construct_galaxies(0, &numgals, &galaxycounter, &maxgals, Halo, HaloAux, &Gal, &HaloGal, run_params);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    /* But there are sub-trees within one forest file that are not reachable via the recursive routine -> do those as well */
    for(int halonr = 0; halonr < nhalos; halonr++) {
        if(HaloAux[halonr].DoneFlag == 0) {
            status = construct_galaxies(halonr, &numgals, &galaxycounter, &maxgals, Halo, HaloAux, &Gal, &HaloGal, run_params);
            if(status != EXIT_SUCCESS) {
                return status;
            }
        }
    }

    status = save_galaxies(forestnr, numgals, Halo, forest_info, HaloAux, HaloGal, save_info, run_params);
    if(status != EXIT_SUCCESS) {
        return status;
    }

    /* free galaxies and the forest */
    myfree(Gal);
    myfree(HaloGal);
    if(run_params->GalStore != NULL) myfree(run_params->GalStore);
    if(run_params->HaloGalStore != NULL) myfree(run_params->HaloGalStore);
    run_params->GalStore = run_params->HaloGalStore = NULL;
    myfree(HaloAux);
    myfree(Halo);

    return EXIT_SUCCESS;
}

/*
For creating the lhalo tree binary output i.e., converting from the input
mergertree format into the lhalotree binary format.
*/

#ifdef USE_BUFFERED_WRITE
#include "io/buffered_io.h"
#endif

/*
 * convert_trees_to_lhalo -- convert any supported tree format to LHaloTree
 * binary.
 *
 * Iterates over all forests on this task, loads each via load_forest(),
 * and writes it out in the LHaloTree binary format.  Useful for pre-converting
 * trees for faster subsequent SAGE runs.
 * Returns EXIT_SUCCESS or a negative SAGE error code.
 */
static int convert_trees_to_lhalo(const int ThisTask, const int NTasks, struct params *run_params, struct forest_info *forest_info)
{
    if(forest_info->nforests_this_task > INT_MAX ||  forest_info->nhalos_this_task > INT_MAX) {
        fprintf(stderr,"Error: Can not correctly cast totnforests (on this task) = %"PRId64" or totnhalos = %"PRId64" "
                       "to fit within a 4-byte integer (as required by the LHaloTree binary format specification). "
                       "Converting fewer input files or adding more parallel cores (currently using %d cores) will "
                       "help alleviate the issue\n",
                        forest_info->nforests_this_task, forest_info->nhalos_this_task, NTasks);
        return EXIT_FAILURE;
    }

    if(forest_info->nforests_this_task == 0) {
        fprintf(stderr,"ThisTask=%d no forests to process...skipping\n",ThisTask);
        return EXIT_SUCCESS;
    }

    /* Now start the conversion */
    struct timeval tstart;
    gettimeofday(&tstart, NULL);

    run_params->interrupted = 0;
#ifdef VERBOSE
    if(ThisTask == 0) {
        init_my_progressbar(stdout, forest_info->nforests_this_task, &(run_params->interrupted));
    }
#endif

    const int64_t nforests_this_task = forest_info->nforests_this_task;
    int64_t totnhalos = 0;

#define PWRITE_64BIT_TO_32BIT(fd, var, offset, kind_of_var)             \
    do {                                                                \
        if(sizeof(var) != sizeof(int64_t)) {                            \
            fprintf(stderr,"Error: Bug in code - this is only "         \
            "meant to work on 64 bit integers\n");                      \
            return EXIT_FAILURE;                                        \
        }                                                               \
        if(var > INT_MAX) {                                             \
            fprintf(stderr,"Error: Number of halos = %"PRId64" does "   \
                            "not fit inside 32 bits "                   \
                            "(context = %s)\n", var, kind_of_var);      \
            return EXIT_FAILURE;                                        \
        }                                                               \
        const int32_t var_int32 = (int32_t) var;                        \
        const ssize_t bytes_written = pwrite(fd, &var_int32,            \
                                             sizeof(var_int32), offset);\
        if(bytes_written != sizeof(var_int32)) {                        \
            fprintf(stderr,"Error: Wrote %zd bytes instead of "         \
                        "the required %zu bytes\n",                     \
                        bytes_written, sizeof(var_int32));              \
            perror(NULL);                                               \
            return EXIT_FAILURE;                                        \
        }                                                               \
    } while (0)

    char buffer[3*MAX_STRING_LEN + 1];
    snprintf(buffer, 3*MAX_STRING_LEN, "%s%s.%d", run_params->OutputDir,
             run_params->FileNameGalaxies, ThisTask);
    int fd = open(buffer, O_CREAT|O_TRUNC|O_WRONLY, S_IRUSR|S_IWUSR|S_IRGRP|S_IROTH);
    XRETURN(fd > 0, EXIT_FAILURE, "Error: Could not open filename = %s\n", buffer);

    //PWRITE does not update the file offset -> will need to be adjusted manually
    PWRITE_64BIT_TO_32BIT(fd, nforests_this_task, 0, "total number of forests");
    PWRITE_64BIT_TO_32BIT(fd, totnhalos, 4, "total number of halos (initial, set to 0)");

    const off_t nhalos_per_forest_bytes = sizeof(int32_t)*nforests_this_task;
    //since the previous writes for totnforests and totnhalos were with pwrite
    //we need to adjust the file offset for those two 32-bit integers
    const off_t halo_data_start_offset = 4 + 4 + nhalos_per_forest_bytes;

    XRETURN(lseek(fd, halo_data_start_offset, SEEK_SET) == halo_data_start_offset,
            EXIT_FAILURE,
            "Error: Could not seek to %llu bytes to write the "
            "start of the halo data from the first forest",
            (unsigned long long) halo_data_start_offset);

#ifdef USE_BUFFERED_WRITE
    const size_t buffer_size = 4 * 1024 * 1024; //4 MB
    struct buffered_io buf_io;
    int status = setup_buffered_io(&buf_io, buffer_size, fd, halo_data_start_offset);
    if(status != EXIT_SUCCESS)
    {
        fprintf(stderr,"Error: Could not setup buffered io\n");
        return -1;
    }
#endif

    /* simulation merger-tree data */
    struct halo_data *Halo = NULL;
    for(int64_t forestnr=0; forestnr < nforests_this_task; forestnr++) {
#ifdef VERBOSE
        if(ThisTask == 0) {
            my_progressbar(stdout, forestnr, &(run_params->interrupted));
            fflush(stdout);
        }
#endif

        /* nhalos is meaning-less for consistent-trees until *AFTER* the forest has been loaded */
        const int64_t nhalos = load_forest(run_params, forestnr, &Halo, forest_info);
        XRETURN(nhalos > 0, nhalos, "Error during loading forestnum =  %"PRId64"...exiting\n", forestnr);
        XRETURN(nhalos <= INT_MAX, EXIT_FAILURE,
                "Error: Number of halos = %"PRId64" must be > 0 *and* also fit inside 32 bits\n",
                nhalos);
        const size_t numbytes = sizeof(struct halo_data)*nhalos;
#ifdef USE_BUFFERED_WRITE
        status = write_buffered_io( &buf_io, Halo, numbytes);
        if(status < 0) {
            fprintf(stderr,"Error: Could not write (buffered). forestnr = %"PRId64" number of bytes = %zu\n", forestnr, numbytes);
            return status;
        }
#else
        mywrite(fd, Halo, numbytes);//write updates the file offset
#endif
        const off_t nh_per_tree_offset = sizeof(int32_t) + sizeof(int32_t) + forestnr * sizeof(int32_t);
        PWRITE_64BIT_TO_32BIT(fd, nhalos, nh_per_tree_offset, "nhalos per tree");//pwrite does not update file offset

        myfree(Halo);
        totnhalos += nhalos;
    }
#ifdef USE_BUFFERED_WRITE
    status = cleanup_buffered_io(&buf_io);
    if(status != EXIT_SUCCESS) {
        fprintf(stderr,"Error: Could not finalise the output file\n");
        return status;
    }
#endif

    /* Check that totnhalos fits within a 4 byte integer and write to the file */
    PWRITE_64BIT_TO_32BIT(fd, totnhalos, 4, "total number of halos in file");

    if(forest_info->nhalos_this_task > 0) {
        XRETURN(totnhalos == forest_info->nhalos_this_task, -1,
                "Error: Expected totnhalos written out = %"PRId64" to "
                "be *exactly* equal to forests_info->nhalos_this_task = %"PRId64"\n",
                totnhalos, forest_info->nhalos_this_task);
    }

    XRETURN(close(fd) == 0, EXIT_FAILURE, "Error while closing the output binary file");

    /* sage is done running -> do the cleanup */
    cleanup_forests_io(run_params->TreeType, forest_info);

#ifdef VERBOSE
    if(ThisTask == 0) {
        finish_myprogressbar(stdout, &(run_params->interrupted));
    }
    fflush(stdout);
    struct timeval tend;
    gettimeofday(&tend, NULL);
    char *time_string = get_time_string(tstart, tend);
    fprintf(stderr,"ThisTask = %d done processing all forests assigned. Time taken = %s\n", ThisTask, time_string);
    free(time_string);
#endif

    return EXIT_SUCCESS;
}
