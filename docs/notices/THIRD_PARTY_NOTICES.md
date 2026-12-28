# Third-Party Notices and Attribution

This bundle (`canopy-convnext-tiny-unet-spacenet2-all4-v1`) incorporates or is
derived from the following open datasets and software components.

## 1. SpaceNet 2 Building Detection Dataset

- **Authors / Licensor:** SpaceNet Partners
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- **License URL:** https://creativecommons.org/licenses/by-sa/4.0/
- **Source:** https://spacenet.ai/spacenet-buildings-dataset-v2/
- **AOIs used:** `AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, `AOI_5_Khartoum` (`PS-RGB` imagery and `geojson_buildings` annotations)
- **Citation:** Van Etten, A., Lindenbaum, D., & Bacastow, T. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. arXiv:1807.01232. https://arxiv.org/abs/1807.01232

## 2. PyTorch / TorchVision ConvNeXt-Tiny Pretrained Weights

- **Component:** `torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1`
- **License:** BSD-3-Clause License (Copyright (c) Soumith Chintala 2016 and PyTorch/TorchVision contributors)
- **Source:** https://github.com/pytorch/vision (License: https://github.com/pytorch/vision/blob/main/LICENSE)
- **Architecture reference:** Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *A ConvNet for the 2020s* (CVPR 2022), originally released under the MIT License (https://github.com/facebookresearch/ConvNeXt).

```text
BSD 3-Clause License

Copyright (c) Soumith Chintala 2016, 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- **Pretraining provenance note:** The upstream `IMAGENET1K_V1` encoder weights were pretrained on ImageNet-1K (https://www.image-net.org/). Downstream users should consider ImageNet-1K's upstream research terms alongside TorchVision's BSD-3-Clause weight license.

## 3. Canopy Source Code

- **Project:** Canopy (`canopy-geo`)
- **License:** MIT License (Copyright (c) 2023 Harrison King)
- **Source:** https://github.com/imharrisonking/canopy
