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
- **Pretraining provenance note:** The upstream `IMAGENET1K_V1` encoder weights were pretrained on ImageNet-1K (https://www.image-net.org/). Downstream users should consider ImageNet-1K's upstream research terms alongside TorchVision's BSD-3-Clause weight license.

## 3. Canopy Source Code

- **Project:** Canopy (`canopy-geo`)
- **License:** MIT License (Copyright (c) 2023 Harrison King)
- **Source:** https://github.com/imharrisonking/canopy
