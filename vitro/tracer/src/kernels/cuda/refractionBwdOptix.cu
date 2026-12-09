// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Fork of threedgrt_tracer/src/kernels/cuda/referenceBwdOptix.cu of 3DGRUT at commit e6f4552.
// What differs: git diff --no-index third_party/3dgrut/threedgrt_tracer/src/kernels/cuda/referenceBwdOptix.cu vitro/tracer/src/kernels/cuda/refractionBwdOptix.cu

#include <3dgrt/kernels/cuda/gaussianParticles.cuh>
#include <vitro/medium.cuh>

extern "C" {
__constant__ RefractionBackwardParameters params;
}

struct RayHit {
    unsigned int particleId;
    float distance;

    static constexpr unsigned int InvalidParticleId = 0xFFFFFFFF;
    static constexpr float InfiniteDistance         = 1e20f;
};
using RayPayload = RayHit[PipelineParameters::MaxNumHitPerTrace];

static __device__ __inline__ float2 intersectAABB(const OptixAabb& aabb, const float3& rayOri, const float3& rayDir) {
    const float3 t0   = (make_float3(aabb.minX, aabb.minY, aabb.minZ) - rayOri) / rayDir;
    const float3 t1   = (make_float3(aabb.maxX, aabb.maxY, aabb.maxZ) - rayOri) / rayDir;
    const float3 tmax = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));
    const float3 tmin = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    return float2{fmaxf(0.f, fmaxf(tmin.x, fmaxf(tmin.y, tmin.z))), fminf(tmax.x, fminf(tmax.y, tmax.z))};
}

static __device__ __inline__ uint32_t optixPrimitiveIndex() {
    return PipelineParameters::InstancePrimitive ? optixGetInstanceIndex() : (PipelineParameters::CustomPrimitive ? optixGetPrimitiveIndex() : static_cast<uint32_t>(optixGetPrimitiveIndex() / params.gPrimNumTri));
}

static __device__ __inline__ void trace(
    RayPayload& rayPayload,
    const float3& rayOri,
    const float3& rayDir,
    const float tmin,
    const float tmax) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31;
    r0 = r2 = r4 = r6 = r8 = r10 = r12 = r14 = r16 = r18 = r20 = r22 = r24 = r26 = r28 = r30 = RayHit::InvalidParticleId;
    r1 = r3 = r5 = r7 = r9 = r11 = r13 = r15 = r17 = r19 = r21 = r23 = r25 = r27 = r29 = r31 = __float_as_int(RayHit::InfiniteDistance);

    // Trace the ray against our scene hierarchy
    optixTrace(params.handle, rayOri, rayDir,
               tmin,                     // Min intersection distance
               tmax,                     // Max intersection distance
               0.0f,                     // rayTime -- used for motion blur
               OptixVisibilityMask(255), // Specify always visible
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | (PipelineParameters::SurfelPrimitive ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES),
               0, // SBT offset   -- See SBT discussion
               1, // SBT stride   -- See SBT discussion
               0, // missSBTIndex -- See SBT discussion
               r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
               r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31);

    rayPayload[0].particleId  = r0;
    rayPayload[0].distance    = __uint_as_float(r1);
    rayPayload[1].particleId  = r2;
    rayPayload[1].distance    = __uint_as_float(r3);
    rayPayload[2].particleId  = r4;
    rayPayload[2].distance    = __uint_as_float(r5);
    rayPayload[3].particleId  = r6;
    rayPayload[3].distance    = __uint_as_float(r7);
    rayPayload[4].particleId  = r8;
    rayPayload[4].distance    = __uint_as_float(r9);
    rayPayload[5].particleId  = r10;
    rayPayload[5].distance    = __uint_as_float(r11);
    rayPayload[6].particleId  = r12;
    rayPayload[6].distance    = __uint_as_float(r13);
    rayPayload[7].particleId  = r14;
    rayPayload[7].distance    = __uint_as_float(r15);
    rayPayload[8].particleId  = r16;
    rayPayload[8].distance    = __uint_as_float(r17);
    rayPayload[9].particleId  = r18;
    rayPayload[9].distance    = __uint_as_float(r19);
    rayPayload[10].particleId = r20;
    rayPayload[10].distance   = __uint_as_float(r21);
    rayPayload[11].particleId = r22;
    rayPayload[11].distance   = __uint_as_float(r23);
    rayPayload[12].particleId = r24;
    rayPayload[12].distance   = __uint_as_float(r25);
    rayPayload[13].particleId = r26;
    rayPayload[13].distance   = __uint_as_float(r27);
    rayPayload[14].particleId = r28;
    rayPayload[14].distance   = __uint_as_float(r29);
    rayPayload[15].particleId = r30;
    rayPayload[15].distance   = __uint_as_float(r31);
}

extern "C" __global__ void __raygen__rg() {
    const uint3 idx = optixGetLaunchIndex();
    if ((idx.x > params.frameBounds.x) || (idx.y > params.frameBounds.y)) {
        return;
    }

    const float3 rayOrigin    = params.rayWorldOrigin(idx);
    const float3 rayDirection = params.rayWorldDirection(idx);

    float3 rayIntegratedRadiance     = make_float3(params.rayFeatures[idx.z][idx.y][idx.x][0], params.rayFeatures[idx.z][idx.y][idx.x][1], params.rayFeatures[idx.z][idx.y][idx.x][2]);
    float rayIntegratedTransmittance = 1.0f - params.rayDensity[idx.z][idx.y][idx.x][0];
    float rayIntegratedHitDistance   = params.rayHitDistance[idx.z][idx.y][idx.x][0];
    float rayMaxHitDistance          = params.rayHitDistance[idx.z][idx.y][idx.x][1];

    float3 rayRadianceGrad     = make_float3(params.rayFeaturesGrad[idx.z][idx.y][idx.x][0], params.rayFeaturesGrad[idx.z][idx.y][idx.x][1], params.rayFeaturesGrad[idx.z][idx.y][idx.x][2]);
    float rayTransmittanceGrad = -1.0f * params.rayDensityGrad[idx.z][idx.y][idx.x][0];
    float rayHitDistanceGrad   = params.rayHitDistanceGrad[idx.z][idx.y][idx.x][0];

    constexpr float epsT = 1e-9;

    float2 minMaxT   = intersectAABB(params.aabb, rayOrigin, rayDirection);
    float startT     = fmaxf(0.0f, minMaxT.x - epsT);
    const float endT = fminf(rayMaxHitDistance, minMaxT.y) + epsT;

    float3 rayRadiance     = make_float3(0.f);
    float rayTransmittance = 1.f;
    float rayHitDistance   = 0.f;

    const unsigned int rayIdx  = rayIndex(params, idx);
    const SegmentMedium medium = loadMedium(params.segment, rayIdx);
    float depth                = medium.startDepth;                     // depth of the previous accepted hit,
    float3 backscatter         = medium.backscatter(medium.startDepth); // and B there
    // d(ray radiance) / d(medium colour, sigma_attn, sigma_bs), summed over the hits
    float3 colorGrad       = make_float3(0.f);
    float3 attenuationGrad = make_float3(0.f);
    float3 backscatterGrad = make_float3(0.f);

    RayPayload rayPayload;

    while (startT < endT) {
        trace(rayPayload, rayOrigin, rayDirection, startT + epsT, endT);
        if (rayPayload[0].particleId == RayHit::InvalidParticleId) {
            break;
        }

#pragma unroll
        for (int i = 0; i < PipelineParameters::MaxNumHitPerTrace; i++) {
            const RayHit rayHit = rayPayload[i];

            if (rayHit.particleId != RayHit::InvalidParticleId) {
                // With a medium, hit i adds  w_i * c_i * A_i + emitted_i  to the ray, where processHitBwd
                // assumes  w_i * c_i.  Dividing the radiance it accumulates by A_i and multiplying the incoming
                // gradient by A_i gives it a ray on which its assumption holds and whose gradients are ours:
                // the colour gradient becomes  w_i * A_i * dL/dC,  and the density gradient
                // T_i * (c_i - R_i / A_i) * A_i * dL/dC = T_i * (c_i * A_i - R_i) * dL/dC,  R_i being the radiance
                // behind the hit. Without a medium A_i = 1 and emitted_i = 0, and nothing changes.
                float depthI          = depth;
                float3 backscatterI   = backscatter;
                float3 attenuation    = make_float3(1.f);
                if (medium.enabled) {
                    depthI       = medium.startDepth + rayHit.distance;
                    backscatterI = medium.backscatter(depthI);
                    // floored, since we divide by it; 1e-20 is far below anything visible
                    attenuation = maxf3(medium.attenuation(depthI), make_float3(1e-20f));
                }
                const float transmittanceBefore = rayTransmittance;
                const float3 emitted            = rayTransmittance * medium.color * (backscatter - backscatterI);
                const float3 scaledBefore       = (rayRadiance + emitted) / attenuation;
                float3 scaledRadiance           = scaledBefore;

                processHitBwd<PipelineParameters::ParticleKernelDegree, PipelineParameters::SurfelPrimitive>(
                    rayOrigin,
                    rayDirection,
                    rayHit.particleId,
                    params.particleDensity,
                    params.particleDensityGrad,
                    params.particleFeatures,
                    params.particleFeaturesGrad,
                    params.hitMinGaussianResponse,
                    params.alphaMinThreshold,
                    params.minTransmittance,
                    params.sphDegree,
                    rayIntegratedTransmittance,
                    rayTransmittance,
                    rayTransmittanceGrad,
                    rayIntegratedRadiance / attenuation,
                    scaledRadiance,
                    rayRadianceGrad * attenuation,
                    rayIntegratedHitDistance,
                    rayHitDistance,
                    rayHitDistanceGrad);

                if (rayTransmittance < transmittanceBefore) { // the hit was accepted
                    rayRadiance = scaledRadiance * attenuation;

                    // d/d(colour) and d/d(sigma_bs) of emitted_i, d/d(sigma_attn) of w_i * c_i * A_i
                    colorGrad       = colorGrad + transmittanceBefore * (backscatter - backscatterI);
                    backscatterGrad = backscatterGrad + transmittanceBefore * medium.color * (depthI * backscatterI - depth * backscatter);
                    attenuationGrad = attenuationGrad - (scaledRadiance - scaledBefore) * attenuation * depthI;

                    depth       = depthI;
                    backscatter = backscatterI;
                }

                startT = fmaxf(startT, rayHit.distance);
            }
        }
    }

    if (medium.enabled) {
        // the medium between the last Gaussian and the end of the segment
        const float3 backscatterEnd = medium.backscatter(medium.endDepth);
        colorGrad                   = colorGrad + rayTransmittance * (backscatter - backscatterEnd);
        backscatterGrad             = backscatterGrad + rayTransmittance * medium.color * (medium.endDepth * backscatterEnd - depth * backscatter);

        const auto store3 = [rayIdx](float* values, const float3& v) {
            values[3 * rayIdx]     = v.x;
            values[3 * rayIdx + 1] = v.y;
            values[3 * rayIdx + 2] = v.z;
        };
        store3(params.mediumColorGrad, rayRadianceGrad * colorGrad);
        store3(params.mediumAttenuationGrad, rayRadianceGrad * attenuationGrad);
        store3(params.mediumBackscatterGrad, rayRadianceGrad * backscatterGrad);
    }
}

extern "C" __global__ void __intersection__is() {
    float hitDistance;
    const bool intersect = PipelineParameters::InstancePrimitive ? intersectInstanceParticle(optixGetObjectRayOrigin(),
                                                                                             optixGetObjectRayDirection(),
                                                                                             optixGetInstanceIndex(),
                                                                                             optixGetRayTmin(),
                                                                                             optixGetRayTmax(),
                                                                                             params.hitMaxParticleSquaredDistance,
                                                                                             hitDistance)
                                                                 : intersectCustomParticle(optixGetWorldRayOrigin(),
                                                                                           optixGetWorldRayDirection(),
                                                                                           optixGetPrimitiveIndex(),
                                                                                           params.particleDensity,
                                                                                           optixGetRayTmin(),
                                                                                           optixGetRayTmax(),
                                                                                           params.hitMaxParticleSquaredDistance,
                                                                                           hitDistance);
    if (intersect) {
        optixReportIntersection(hitDistance, 0);
    }
}

#define compareAndSwapHitPayloadValue(hit, i_id, i_distance)                      \
    {                                                                             \
        const float distance = __uint_as_float(optixGetPayload_##i_distance##()); \
        if (hit.distance < distance) {                                            \
            optixSetPayload_##i_distance##(__float_as_uint(hit.distance));        \
            const uint32_t id = optixGetPayload_##i_id##();                       \
            optixSetPayload_##i_id##(hit.particleId);                             \
            hit.distance   = distance;                                            \
            hit.particleId = id;                                                  \
        }                                                                         \
    }

extern "C" __global__ void __anyhit__ah() {
    RayHit hit = RayHit{optixPrimitiveIndex(), optixGetRayTmax()};

    if (hit.distance < __uint_as_float(optixGetPayload_31())) {
        compareAndSwapHitPayloadValue(hit, 0, 1);
        compareAndSwapHitPayloadValue(hit, 2, 3);
        compareAndSwapHitPayloadValue(hit, 4, 5);
        compareAndSwapHitPayloadValue(hit, 6, 7);
        compareAndSwapHitPayloadValue(hit, 8, 9);
        compareAndSwapHitPayloadValue(hit, 10, 11);
        compareAndSwapHitPayloadValue(hit, 12, 13);
        compareAndSwapHitPayloadValue(hit, 14, 15);
        compareAndSwapHitPayloadValue(hit, 16, 17);
        compareAndSwapHitPayloadValue(hit, 18, 19);
        compareAndSwapHitPayloadValue(hit, 20, 21);
        compareAndSwapHitPayloadValue(hit, 22, 23);
        compareAndSwapHitPayloadValue(hit, 24, 25);
        compareAndSwapHitPayloadValue(hit, 26, 27);
        compareAndSwapHitPayloadValue(hit, 28, 29);
        compareAndSwapHitPayloadValue(hit, 30, 31);

        // ignore all inserted hits, expect if the last one
        if (__uint_as_float(optixGetPayload_31()) > optixGetRayTmax()) {
            optixIgnoreIntersection();
        }
    }
}
