# Attribution

**Code.** VITRO is released under the Apache License 2.0 (`LICENSE`). It builds on
[3DGRUT](https://github.com/nv-tlabs/3dgrut) by NVIDIA (Apache-2.0), included unmodified as a submodule in
`third_party/3dgrut`. The OptiX kernels in `vitro/tracer/src/kernels/cuda/` are forks of 3DGRUT's
`referenceOptix.cu` and `referenceBwdOptix.cu` and keep NVIDIA's licence headers.

**Our data.** The photographs, renders, masks, hulls and pseudo-ground-truth checkpoints of the VITRO dataset are
released under CC BY 4.0 (`LICENSE-DATA`, included in every archive), except `wild_reneus` (below).

**Synthetic assets.** The 32 fish, crustacean and plant models are by ffish.asia / floraZia.com and the 8 HDRIs by
Poly Haven, all CC0-1.0. `datagen/assets.json` lists the source URL, author, licence and checksum of each.

**ReNeuS.** The ReNeuS-Real scenes come from the dataset of Tong et al., "Seeing Through the Glass" (CVPR 2023),
which is not redistributed here: download it from <https://github.com/hirotong/ReNeuS> under its own terms
(CSIRO non-commercial licence). `wild_reneus` holds only our additions to it (fitted containers, hulls, object
masks computed from their images, scene metadata). Being derived from their images, it follows the same
non-commercial terms, not CC BY 4.0 (`wild_reneus/LICENSE-DATA`).

**Models used at run time.** SAM3 (`facebook/sam3`) and FLUX.2 [dev] (`black-forest-labs/FLUX.2-dev`, 4-bit
weights `diffusers/FLUX.2-dev-bnb-4bit`) are downloaded by the user from Hugging Face under their own licences
(FLUX.2 [dev]: non-commercial). VITRO ships none of their weights.
