// The upstream OptixTracer running our kernels (src/kernels/cuda/refraction{,Bwd}Optix.cu), which trace one
// ray segment at a time. Built together with the upstream sources by ../__init__.py. Nothing under
// third_party/ is modified.

#include <torch/extension.h>

#include <3dgrt/cuoptixMacros.h>
#include <3dgrt/optixTracer.h>
#include <3dgrt/tensorBuffering.h>
#include <ATen/cuda/CUDAContext.h>
#include <filesystem>
#include <vitro/parameters.h>

#if PARTICLE_FEATURE_HALF || FEATURE_OUTPUT_HALF
#error "RefractionTracer supports fp32 features only"
#endif

using Tensor = torch::Tensor;

/// The per-ray inputs of a segment, in the order of SegmentInputs: rayMaxT [B, H, W], mediumColor,
/// mediumAttenuation, mediumBackscatter [B, H, W, 3], mediumDepth [B, H, W]. All contiguous float32 on
/// the GPU; an empty tensor turns the feature off.
using Segment = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;

static SegmentInputs segmentInputs(const Segment& segment) {
    const auto ptr = [](const Tensor& t) { return t.numel() > 0 ? t.data_ptr<float>() : nullptr; };
    return {ptr(std::get<0>(segment)), ptr(std::get<1>(segment)), ptr(std::get<2>(segment)),
            ptr(std::get<3>(segment)), ptr(std::get<4>(segment))};
}

class RefractionTracer : public OptixTracer {
    /// The fields the forward and the backward kernel share, filled as OptixTracer::trace and traceBwd do.
    void fillShared(PipelineParameters& params,
                    uint32_t frameNumber,
                    Tensor rayToWorld,
                    Tensor rayOri,
                    Tensor rayDir,
                    Tensor particleDensity,
                    Tensor particleFeatures,
                    int sphDegree,
                    float minTransmittance,
                    Tensor rayFeat,
                    Tensor rayDns,
                    Tensor rayHit,
                    Tensor rayNrm) {
        params.handle = _state->gasHandle;
        params.aabb   = _state->gasAABB;

        params.frameBounds.x = rayOri.size(2) - 1;
        params.frameBounds.y = rayOri.size(1) - 1;
        params.frameNumber   = frameNumber;
        params.gPrimNumTri   = _state->gPrimNumTri;

        params.minTransmittance       = minTransmittance;
        params.hitMinGaussianResponse = _state->particleKernelMinResponse;
        params.alphaMinThreshold      = 1.0f / 255.0f;
        params.sphDegree              = sphDegree;

        std::memcpy(&params.rayToWorld[0].x, rayToWorld.cpu().data_ptr<float>(), 3 * sizeof(float4));
        params.rayOrigin    = packed_accessor32<float, 4>(rayOri);
        params.rayDirection = packed_accessor32<float, 4>(rayDir);

        params.particleDensity      = getPtr<const ParticleDensity>(particleDensity);
        params.particleFeatures     = getPtr<const TParticleFeatureElem>(particleFeatures);
        params.particleExtendedData = reinterpret_cast<const void*>(_state->gPipelineParticleData);

        params.rayFeatures    = packed_accessor32<TRayFeatureElem, 4>(rayFeat);
        params.rayDensity     = packed_accessor32<float, 4>(rayDns);
        params.rayHitDistance = packed_accessor32<float, 4>(rayHit);
        params.rayNormal      = packed_accessor32<float, 4>(rayNrm);
    }

    /// Run a pipeline over all rays of `rays` [B, H, W, 3].
    template <typename TParams>
    void launch(OptixPipeline pipeline, const OptixShaderBindingTable& sbt, const TParams& params, const Tensor& rays) {
        cudaStream_t cudaStream = at::cuda::getCurrentCUDAStream();
        reallocateParamsDevice(sizeof(params), cudaStream);
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(_state->paramsDevice), &params, sizeof(params),
                                   cudaMemcpyHostToDevice, cudaStream));
        OPTIX_CHECK(optixLaunch(pipeline, cudaStream, _state->paramsDevice, sizeof(params), &sbt,
                                rays.size(2), rays.size(1), rays.size(0)));
        CUDA_CHECK_LAST();
    }

public:
    /// Same arguments as OptixTracer, where `path` is the upstream threedgrt_tracer directory.
    RefractionTracer(
        const std::string& path,
        const std::string& cuda_path,
        const std::string& pipeline,
        const std::string& backwardPipeline,
        const std::string& primitive,
        float particleKernelDegree,
        float particleKernelMinResponse,
        float particleKernelMaxAlpha,
        bool particleKernelDensityClamping,
        int particleRadianceSphDegree,
        bool enableNormals,
        bool enableHitCounts,
        bool enableOptixValidation)
        : OptixTracer(path, cuda_path, pipeline, backwardPipeline, primitive, particleKernelDegree,
                      particleKernelMinResponse, particleKernelMaxAlpha, particleKernelDensityClamping,
                      particleRadianceSphDegree, enableNormals, enableHitCounts, enableOptixValidation) {
        // this file is <root>/src/tracer.cpp; createPipeline reads <root>/src/kernels/cuda/<kernel>.cu
        const std::string root = std::filesystem::path(__FILE__).parent_path().parent_path().string();
        const auto defines     = generateDefines(particleKernelDegree, particleKernelDensityClamping,
                                                 particleRadianceSphDegree, enableNormals, enableHitCounts);
        const uint32_t primitiveFlags =
            (_state->gPrimType == MOGTracingSphere ? PipelineFlag_SpherePrim : ((_state->gPrimType == MOGTracingCustom) || (_state->gPrimType == MOGTracingInstances) ? PipelineFlag_HasIS : 0));

        // Replace a pipeline the base class has just created by ours. The base destructor frees it.
        const auto replace = [&](OptixModule& module, OptixPipeline& pipeline, OptixShaderBindingTable& sbt, const char* kernel) {
            OPTIX_CHECK(optixPipelineDestroy(pipeline));
            CUDA_CHECK(cudaFree(reinterpret_cast<void*>(sbt.raygenRecord)));
            CUDA_CHECK(cudaFree(reinterpret_cast<void*>(sbt.missRecordBase)));
            CUDA_CHECK(cudaFree(reinterpret_cast<void*>(sbt.hitgroupRecordBase)));
            OPTIX_CHECK(optixModuleDestroy(module));
            sbt = {};
            createPipeline(_state->context, root, path, cuda_path, defines, kernel,
                           primitiveFlags | PipelineFlag_HasRG | PipelineFlag_HasAH,
                           &module, &pipeline, sbt, 32, {path + "/include"});
        };
        replace(_state->moduleTracingFwd, _state->pipelineTracingFwd, _state->sbtTracingFwd, "refractionOptix");
        replace(_state->moduleTracingBwd, _state->pipelineTracingBwd, _state->sbtTracingBwd, "refractionBwdOptix");
    }

    /// OptixTracer::trace for one segment. Returns the same six tensors.
    std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> traceSegment(uint32_t frameNumber,
                                                                            Tensor rayToWorld,
                                                                            Tensor rayOri,
                                                                            Tensor rayDir,
                                                                            Tensor particleDensity,
                                                                            Tensor particleFeatures,
                                                                            int sphDegree,
                                                                            float minTransmittance,
                                                                            Segment segment) {
        const torch::TensorOptions opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        const int64_t B = rayOri.size(0), H = rayOri.size(1), W = rayOri.size(2);
        Tensor rayFeat            = torch::empty({B, H, W, static_cast<int64_t>(PipelineParameters::RayFeatureDim)}, opts);
        Tensor rayDns             = torch::empty({B, H, W, 1}, opts);
        Tensor rayHit             = torch::empty({B, H, W, 2}, opts);
        Tensor rayNrm             = torch::empty({B, H, W, 3}, opts);
        Tensor rayHitsCount       = torch::zeros({B, H, W, 1}, opts);
        Tensor particleVisibility = torch::zeros({particleDensity.size(0), 1}, opts);

        RefractionParameters params;
        fillShared(params, frameNumber, rayToWorld, rayOri, rayDir, particleDensity, particleFeatures, sphDegree,
                   minTransmittance, rayFeat, rayDns, rayHit, rayNrm);
        params.particleVisibility = getPtr<int32_t>(particleVisibility);
        params.rayHitsCount       = packed_accessor32<float, 4>(rayHitsCount);
        params.segment            = segmentInputs(segment);
        launch(_state->pipelineTracingFwd, _state->sbtTracingFwd, params, rayOri);

        return {rayFeat, rayDns, rayHit, rayNrm, rayHitsCount, particleVisibility};
    }

    /// OptixTracer::traceBwd for one segment. Returns the gradients of the particle densities and features,
    /// and of the segment's medium colour, attenuation and backscatter (empty if it has no medium).
    std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> traceSegmentBwd(uint32_t frameNumber,
                                                                       Tensor rayToWorld,
                                                                       Tensor rayOri,
                                                                       Tensor rayDir,
                                                                       Tensor rayFeat,
                                                                       Tensor rayDns,
                                                                       Tensor rayHit,
                                                                       Tensor rayNrm,
                                                                       Tensor particleDensity,
                                                                       Tensor particleFeatures,
                                                                       Tensor rayFeatGrd,
                                                                       Tensor rayDnsGrd,
                                                                       Tensor rayHitGrd,
                                                                       Tensor rayNrmGrd,
                                                                       int sphDegree,
                                                                       float minTransmittance,
                                                                       Segment segment) {
        Tensor particleDensityGrad   = torch::zeros_like(particleDensity);
        Tensor particleFeaturesGrad  = torch::zeros_like(particleFeatures);
        Tensor mediumColorGrad       = torch::zeros_like(std::get<1>(segment));
        Tensor mediumAttenuationGrad = torch::zeros_like(std::get<2>(segment));
        Tensor mediumBackscatterGrad = torch::zeros_like(std::get<3>(segment));

        RefractionBackwardParameters params;
        fillShared(params, frameNumber, rayToWorld, rayOri, rayDir, particleDensity, particleFeatures, sphDegree,
                   minTransmittance, rayFeat, rayDns, rayHit, rayNrm);
        params.particleDensityGrad  = getPtr<ParticleDensity>(particleDensityGrad);
        params.particleFeaturesGrad = getPtr<float>(particleFeaturesGrad);
        params.rayFeaturesGrad      = packed_accessor32<float, 4>(rayFeatGrd);
        params.rayDensityGrad       = packed_accessor32<float, 4>(rayDnsGrd);
        params.rayHitDistanceGrad   = packed_accessor32<float, 4>(rayHitGrd);
        params.rayNormalGrad        = packed_accessor32<float, 4>(rayNrmGrd);
        params.segment              = segmentInputs(segment);
        // empty without a medium, where the kernel does not write them
        params.mediumColorGrad       = mediumColorGrad.data_ptr<float>();
        params.mediumAttenuationGrad = mediumAttenuationGrad.data_ptr<float>();
        params.mediumBackscatterGrad = mediumBackscatterGrad.data_ptr<float>();
        launch(_state->pipelineTracingBwd, _state->sbtTracingBwd, params, rayOri);

        return {particleDensityGrad, particleFeaturesGrad, mediumColorGrad, mediumAttenuationGrad, mediumBackscatterGrad};
    }
};

// Registered under the upstream class name, so the upstream Python Tracer can construct it as it is.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<RefractionTracer>(m, "OptixTracer")
        .def(pybind11::init<const std::string&, const std::string&, const std::string&, const std::string&, const std::string&, float, float, float, bool, int, bool, bool, bool>())
        .def("build_bvh", &RefractionTracer::buildBVH)
        .def("trace_segment", &RefractionTracer::traceSegment)
        .def("trace_segment_bwd", &RefractionTracer::traceSegmentBwd);
}
