#pragma once

#include <3dgrt/pipelineParameters.h>

/// Per-ray inputs of one ray segment, indexed by ray in launch order. A null pointer turns the feature off.
struct SegmentInputs {
    const float* rayMaxT;           ///< [N] upper bound of the integration
    const float* mediumColor;       ///< [N, 3] colour the medium scatters towards the camera; null = no medium
    const float* mediumAttenuation; ///< [N, 3] sigma_attn; needs rayMaxT
    const float* mediumBackscatter; ///< [N, 3] sigma_bs
    const float* mediumDepth;       ///< [N] distance travelled through the medium before this segment
};

/// Launch parameters of our forward kernel.
struct RefractionParameters : PipelineParameters {
    SegmentInputs segment;
};

/// Launch parameters of our backward kernel.
struct RefractionBackwardParameters : PipelineBackwardParameters {
    SegmentInputs segment;

    float* mediumColorGrad;       ///< [N, 3] outputs, written only when there is a medium
    float* mediumAttenuationGrad; ///< [N, 3]
    float* mediumBackscatterGrad; ///< [N, 3]
};
