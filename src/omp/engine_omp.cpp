#include "pipeline/pipeline.hpp"

// The threads of one process share the frame, so the rows of each stage are split between them
// without copying. Every `omp for` ends with an implicit barrier, which is required here: a stage
// reads rows of the previous one that other threads computed, so it must not start before them.
void process_frame_omp(const Params& p, GrayIn in, GrayOut mask, Workspace& ws) {
    const int height = in.height;
    const uint32_t threshold_squared = p.threshold * p.threshold;
    const auto horizontal_blur = ws.horizontal_blur.view();
    const auto blurred = ws.blurred.view();

#pragma omp parallel
    {
        // The cost of a pixel does not depend on the image, so equal blocks of rows are a good start.
#pragma omp for schedule(static)
        for (int y = 0; y < height; ++y)
            gauss_h_row(p, in, horizontal_blur, y);

#pragma omp for schedule(static)
        for (int y = 0; y < height; ++y)
            gauss_v_row(p, horizontal_blur, blurred, y);

#pragma omp for schedule(static)
        for (int y = 0; y < height; ++y)
            sobel_threshold_row(threshold_squared, blurred, mask, y);
    }
}
