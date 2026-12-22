/*
 * test_galaxy_store.h -- give hand-built test galaxies their history and annulus arrays.
 *
 * In SAGE the histories (DustSfh, SFH, MH, ICS) and the DarkSAGE annuli live in a block
 * beside the galaxy array (galaxy_array_resize() in model_misc.c).  A test that builds a
 * galaxy on the stack calls give_storage() after any memset of the galaxies and of rp.
 * Every array is given, ABSOLUTEMAXSNAPS long, whatever the test's switches, so the physics
 * under test finds its arrays in every mode; rp->SimMaxSnaps (the history length the physics
 * loops over) is set to match.  The block is zeroed and freed only when the program exits.
 *
 * SAGE26 -- released under MIT (see LICENSE).
 */

#pragma once

#include <stdlib.h>
#include <string.h>

#include "../src/core_allvars.h"
#include "../src/model_misc.h"

static inline void give_storage(struct GALAXY *g, const int n, struct params *rp)
{
    rp->SimMaxSnaps = ABSOLUTEMAXSNAPS;
    struct params all;
    memset(&all, 0, sizeof(all));
    all.SimMaxSnaps = ABSOLUTEMAXSNAPS;
    all.DustySAGEMode = 1;
    all.SaveFullSFH = all.SaveFullMH = all.SaveFullICS = 1;
    all.DarkSAGEMode = 1;

    const int nf = galaxy_store_floats(&all);
    float *block = calloc((size_t) n * nf, sizeof(float));
    for(int i = 0; i < n; i++) galaxy_attach_store(&g[i], block + (size_t) i * nf, &all);
}
