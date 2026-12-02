#pragma once

#include "pipeline/pipeline.hpp"

// How the GPU engine handles the buffers between the stages. R (round trip) sends every
// intermediate result to the host and back, S (stay) keeps them on the GPU. Comparing the two
// shows what the transfers cost.
enum class Variant { R, S };

// Computes one frame on the GPU and returns when the mask is ready. It is a plain C++ declaration,
// so the tests can call the engine without knowing CUDA syntax.
void process_frame_cuda(Variant v, const Params& p, GrayIn in, GrayOut mask);
