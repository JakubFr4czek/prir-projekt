#pragma once

// Choice of the engine by its name on the command line, shared by the programs. The functions are
// inline, so each program compiles them with its own build options: omp and cuda exist only in
// programs built with PIPELINE_HAVE_OPENMP and PIPELINE_HAVE_CUDA.

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

#include "pipeline/pipeline.hpp"
#ifdef PIPELINE_HAVE_OPENMP
#include <omp.h>
#endif
#ifdef PIPELINE_HAVE_CUDA
#include "pipeline/engine_cuda.hpp"
#endif

// An engine computes the mask of one frame. A plain function pointer is not enough here, because
// the CUDA engine also needs its variant.
using Engine = std::function<void(const Params&, GrayIn, GrayOut, Workspace&)>;

// Throws std::invalid_argument for an engine or variant this build does not have.
inline Engine find_engine(const std::string& name, const std::string& variant) {
    if (name == "seq")
        return process_frame_seq;
#ifdef PIPELINE_HAVE_OPENMP
    if (name == "omp")
        return process_frame_omp;
#endif
#ifdef PIPELINE_HAVE_CUDA
    if (name == "cuda") {
        const std::optional<Variant> v = parse_variant(variant);
        if (!v)
            throw std::invalid_argument("unknown variant " + variant +
                                        " (available: R, S, F1, F2, F3)");
        return [v = *v](const Params& p, GrayIn in, GrayOut mask, Workspace&) {
            process_frame_cuda(v, p, in, mask);
        };
    }
#endif
    throw std::invalid_argument("unknown engine " + name +
                                " in this build (seq always; omp and cuda need "
                                "PIPELINE_WITH_OPENMP and PIPELINE_WITH_CUDA)");
}

// Threads, processes or GPU slots the engine uses, for the measurements.
inline int engine_workers(const std::string& name) {
#ifdef PIPELINE_HAVE_OPENMP
    if (name == "omp")
        return omp_get_max_threads();
#endif
    return 1;
}
