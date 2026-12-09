#pragma once

#include <vitro/parameters.h>

// The medium filling the container (the model of WaterSplatting, Li et al. 2024). Along a ray segment it is
// homogeneous, and a point of the segment is identified by its depth s: the distance the ray has travelled
// through the medium so far, earlier segments included.
//
//   - Light emitted at depth s reaches the camera scaled by   A(s) = exp(-sigma_attn * s).
//   - The medium between depths s0 < s1, seen through Gaussians of transmittance T, adds
//         T * color * (B(s0) - B(s1)),   B(s) = exp(-sigma_bs * s).
//
// All three medium quantities are per colour channel.

static __device__ __inline__ float3 exp3(const float3& v) {
    return make_float3(expf(v.x), expf(v.y), expf(v.z));
}

template <typename TParams>
static __device__ __inline__ unsigned int rayIndex(const TParams& params, const uint3& idx) {
    return (idx.z * (params.frameBounds.y + 1) + idx.y) * (params.frameBounds.x + 1) + idx.x;
}

struct SegmentMedium {
    bool enabled;
    float3 color;
    float3 sigmaAttenuation;
    float3 sigmaBackscatter;
    float startDepth; ///< depth at the start of the segment
    float endDepth;   ///< depth at the end of the segment

    __device__ __inline__ float3 attenuation(float depth) const {
        return exp3(-depth * sigmaAttenuation);
    }

    __device__ __inline__ float3 backscatter(float depth) const {
        return exp3(-depth * sigmaBackscatter);
    }
};

static __device__ __inline__ SegmentMedium loadMedium(const SegmentInputs& segment, unsigned int rayIdx) {
    SegmentMedium medium = {};
    medium.enabled       = segment.mediumColor != nullptr;
    if (medium.enabled) {
        const auto load3 = [rayIdx](const float* values) {
            return make_float3(values[3 * rayIdx], values[3 * rayIdx + 1], values[3 * rayIdx + 2]);
        };
        medium.color            = load3(segment.mediumColor);
        medium.sigmaAttenuation = load3(segment.mediumAttenuation);
        medium.sigmaBackscatter = load3(segment.mediumBackscatter);
        medium.startDepth       = segment.mediumDepth[rayIdx];
        medium.endDepth         = medium.startDepth + segment.rayMaxT[rayIdx];
    }
    return medium;
}
