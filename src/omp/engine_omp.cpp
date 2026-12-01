#include "pipeline/pipeline.hpp"

// The threads of one process share the frame, so the rows of each stage are split between them
// without copying. Every `omp for` ends with an implicit barrier, which is required here: a stage
// reads rows of the previous one that other threads computed, so it must not start before them.
void process_frame_omp(const Params& p, GrayIn in, GrayOut mask, Workspace& ws) {
    const int H = in.height;
    const uint32_t T2 = p.threshold * p.threshold;
    const auto A = ws.A.view();
    const auto B = ws.B.view();

#pragma omp parallel
    {
        // The cost of a pixel does not depend on the image, so equal blocks of rows are a good start.
#pragma omp for schedule(static)
        for (int y = 0; y < H; ++y) gauss_h_row(p, in, A, y);

#pragma omp for schedule(static)
        for (int y = 0; y < H; ++y) gauss_v_row(p, A, B, y);

#pragma omp for schedule(static)
        for (int y = 0; y < H; ++y) sobel_threshold_row(T2, B, mask, y);
    }
}
