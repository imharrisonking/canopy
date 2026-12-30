# Changelog

## [0.9.0](https://github.com/imharrisonking/canopy/compare/v0.8.0...v0.9.0) (2026-12-30)


### Features

* **evaluation:** test polygon-derived boundary targets for touching buildings ([#52](https://github.com/imharrisonking/canopy/issues/52)) ([5c0c159](https://github.com/imharrisonking/canopy/commit/5c0c1598fb44e0b319fff16ba84164ffdfcc15c9))

## [0.8.0](https://github.com/imharrisonking/canopy/compare/v0.7.0...v0.8.0) (2026-12-29)


### Features

* **inference:** add opt-in metric-UTM polygon regularization ([#51](https://github.com/imharrisonking/canopy/issues/51)) ([4c9948b](https://github.com/imharrisonking/canopy/commit/4c9948bdaa8f091ba90a4e8698ae5acff24aa765))
* **inference:** add release bundle packaging and publish v0.7.0 model bundle ([#49](https://github.com/imharrisonking/canopy/issues/49)) ([0082e59](https://github.com/imharrisonking/canopy/commit/0082e59bd8962ab3b7452c6dbd02b9715fba739e))

## [0.7.0](https://github.com/imharrisonking/canopy/compare/v0.6.0...v0.7.0) (2026-12-28)


### Features

* **evaluation:** train and evaluate 4-AOI SpaceNet 2 ConvNeXt-Tiny model ([#47](https://github.com/imharrisonking/canopy/issues/47)) ([57db9cc](https://github.com/imharrisonking/canopy/commit/57db9cc1d4858f9106389771dc336081ee508bca))

## [0.6.0](https://github.com/imharrisonking/canopy/compare/v0.5.0...v0.6.0) (2026-12-28)


### Features

* compare six CNN, ConvNeXt, and Vision Transformer architectures on SpaceNet 2 ([#40](https://github.com/imharrisonking/canopy/issues/40)) ([ae4176c](https://github.com/imharrisonking/canopy/commit/ae4176c40c7789ac3bf797d5126e0aba8a4e1695))
* **training:** add BCE+Dice loss and photometric/scale augmentations ([#46](https://github.com/imharrisonking/canopy/issues/46)) ([289041c](https://github.com/imharrisonking/canopy/commit/289041c754cc7cada97480e7ad666e7781fe27b9))

## [0.5.0](https://github.com/imharrisonking/canopy/compare/v0.4.0...v0.5.0) (2026-12-24)


### Features

* **data:** add AOI-driven multi-dataset prep, async downloader, and Modal remote data prep ([#33](https://github.com/imharrisonking/canopy/issues/33)) ([549b9dd](https://github.com/imharrisonking/canopy/commit/549b9dde8b2dae0543c4967e78ecaa4c84869d35))
* **inference:** add tiled GeoTIFF inference, artifact adapters, and safetensors bundle export ([#38](https://github.com/imharrisonking/canopy/issues/38)) ([db5e5a5](https://github.com/imharrisonking/canopy/commit/db5e5a51bb33a190425e2872f5fb27d6a2635dbb))
* **resources:** add local host resource guards with override flag ([61be8b7](https://github.com/imharrisonking/canopy/commit/61be8b791587718735c8364096942a4920a00434))
* **resources:** add local host resource guards with override flag ([d2bacea](https://github.com/imharrisonking/canopy/commit/d2bacea7fce8fc00955966bf244ba4ba359e6496)), closes [#30](https://github.com/imharrisonking/canopy/issues/30)
* **training:** profile single-GPU SpaceNet 2 training and benchmark targeted optimisations ([#39](https://github.com/imharrisonking/canopy/issues/39)) ([75906e1](https://github.com/imharrisonking/canopy/commit/75906e1f710f747d1dd1bb790ebf3a919897ed97))
* **workflows:** replace Dagster with canopy-workflow CLI and detached Modal runner ([#37](https://github.com/imharrisonking/canopy/issues/37)) ([a6c1858](https://github.com/imharrisonking/canopy/commit/a6c185898a3cdb164ecbb0f5fbc18bacb5c64e7e))


### Documentation

* **tutorials:** add website-ready walkthrough and update-tutorials skill ([9681337](https://github.com/imharrisonking/canopy/commit/9681337023769239550f4ad3d09b487e9a71e7cc))
* **tutorials:** add website-ready walkthrough and update-tutorials skill ([ce4ff01](https://github.com/imharrisonking/canopy/commit/ce4ff01eb9002a24cc6f2dddca393424cdf0b90e))
* **tutorials:** include one-time Modal Volume creation in setup steps ([2944503](https://github.com/imharrisonking/canopy/commit/294450371910c78d5e9566e4413f28ab2ac5de82))
* **tutorials:** simplify tutorial filename to 01-data-and-modal-workflows.md ([#35](https://github.com/imharrisonking/canopy/issues/35)) ([e80d97c](https://github.com/imharrisonking/canopy/commit/e80d97c90f044fe71e92c4804fad67c09847b28c))

## [0.4.0](https://github.com/imharrisonking/canopy/compare/v0.3.0...v0.4.0) (2026-12-13)


### Features

* **workflows:** add Dagster orchestration and composed compute backends ([a970efd](https://github.com/imharrisonking/canopy/commit/a970efd58a27fb1aa33dbecdfe6e27d89f281850))
* **workflows:** add Dagster orchestration and composed compute backends ([8bc864d](https://github.com/imharrisonking/canopy/commit/8bc864d30682eddec290ce14e64273df3b1c8a94))
* **workflows:** partition Dagster assets by discovered experiment configs ([477fc70](https://github.com/imharrisonking/canopy/commit/477fc700b3b69ddb9a7c7518f8f44929977cdfe2))
* **workflows:** read dataset.name and compute backend from experiment TOMLs ([620a22b](https://github.com/imharrisonking/canopy/commit/620a22bd390275adaa27b81a81b1cd8d2b6f97ba))
* **workflows:** support dataset.max_tiles in pilot experiment TOMLs ([27e36ad](https://github.com/imharrisonking/canopy/commit/27e36adfeb3ccfe81e4bf071d367b11482eeb336))


### Bug Fixes

* **workflows:** fix Modal volume download directory target and enable live output ([d65c392](https://github.com/imharrisonking/canopy/commit/d65c392afb3518524f4905a39daefca8885106c3))
* **workflows:** keep Modal import chain free of Dagster ([ddd7a2d](https://github.com/imharrisonking/canopy/commit/ddd7a2de41938725e9d4f932396d6c990fd2d8b6))


### Documentation

* **workflows:** add src/workflows/README.md and clarify experiment partition workflow ([cf0caeb](https://github.com/imharrisonking/canopy/commit/cf0caeb6092ba88a0bef81fc456abc19b09168fc))

## [0.3.0](https://github.com/imharrisonking/canopy/compare/v0.2.0...v0.3.0) (2026-12-12)


### Features

* **data:** configure SpaceNet guard band per experiment ([c5ba437](https://github.com/imharrisonking/canopy/commit/c5ba4377da0419068293ed00be33bd0e86b7c713))
* **data:** configure spatial guard band per experiment ([87ae1bb](https://github.com/imharrisonking/canopy/commit/87ae1bbcb2faa9e15a80b16d2b392059497348b7))
* **data:** stratify 1 km spatial blocks by building density ([babb6ee](https://github.com/imharrisonking/canopy/commit/babb6ee842de5ef6d24411684dbfedc2897917dd))
* **evaluation:** balance prediction gallery samples ([9b682da](https://github.com/imharrisonking/canopy/commit/9b682dac94121cddc33b7d84d0610f4df5e8e4fb))
* **training:** add a reproducible SpaceNet 2 U-Net baseline ([4af1bf9](https://github.com/imharrisonking/canopy/commit/4af1bf9e83a15b38550a66e7e1ecec2f5ef27adb))
* **training:** add bounded SpaceNet pilot telemetry ([effb9ce](https://github.com/imharrisonking/canopy/commit/effb9ce314d2b453e6e609a29f54a9e76088abf5))
* **training:** add Modal baseline adapter ([4a5faee](https://github.com/imharrisonking/canopy/commit/4a5faee213ca72c9c3269878076d12217277fe3e))
* **training:** add reproducible SpaceNet U-Net baseline ([09d3c11](https://github.com/imharrisonking/canopy/commit/09d3c1192e8ec70304821cdd812a05798ac86fd2))
* **training:** add useful workflow progress logs ([a2894f4](https://github.com/imharrisonking/canopy/commit/a2894f4d3aaf30541f778ad5f344fe8cf2cccf10))
* **visualisation:** add paginated gallery previews and training docs ([822b483](https://github.com/imharrisonking/canopy/commit/822b483bb701a68443f81ebc38405741aec4c957))
* **visualisation:** add satellite split maps and larger galleries ([efab9d6](https://github.com/imharrisonking/canopy/commit/efab9d6b0299a44e290861365254a2a2fdfa66d5))
* **visualisation:** export review figures at 300 DPI ([4a3ddfc](https://github.com/imharrisonking/canopy/commit/4a3ddfc687df2d7f03d1bf346f1c8a8155100fc4))
* **visualisation:** render prediction galleries as high-resolution square JPEG pages ([03b6678](https://github.com/imharrisonking/canopy/commit/03b667809f0bc872faabf8efa31e164e08464969))


### Bug Fixes

* **modal:** install Rasterio expat runtime library ([f6088c7](https://github.com/imharrisonking/canopy/commit/f6088c73fe0a7a5dd1babf2572a7e8c2bfae427f))
* **modal:** normalize paths under volume mount ([22f0e81](https://github.com/imharrisonking/canopy/commit/22f0e816a9803a23278f5377b2ce8575b9ef3f6b))


### Documentation

* add experiments README and update global workflow guide ([abcbf93](https://github.com/imharrisonking/canopy/commit/abcbf93619cf49d3b78a2abb37b1d35f37d54479))
* compare Modal with EC2 for baseline training ([e74726a](https://github.com/imharrisonking/canopy/commit/e74726a3ab0dcca091b7d9fbca2c972562a323a6))
* **dev:** document safe worktree cleanup ([6acb7c9](https://github.com/imharrisonking/canopy/commit/6acb7c90ce43a67c897af2be3dd0fe98876ce78b))
* explain Modal dataset storage choice ([f3bf080](https://github.com/imharrisonking/canopy/commit/f3bf0802773437a8b51b17f3d398b997aa9b4e83))
* explain Modal run outputs and retrieval ([f1a7094](https://github.com/imharrisonking/canopy/commit/f1a7094941b6bfaf252fa110d83eb3c0b5b222d3))
* explain Modal Volume data staging ([0c9ee00](https://github.com/imharrisonking/canopy/commit/0c9ee008c600b2102e643c77c4999c6a4b152719))
* explain practical ML optimization sequence ([0d38bb9](https://github.com/imharrisonking/canopy/commit/0d38bb91459d1ad72fb103be9f7c667cc887fd85))
* plan the first AWS GPU training run ([7e997c7](https://github.com/imharrisonking/canopy/commit/7e997c7fa24b31a5ec70a4da3aed03ef7fe0a18c))
* remove training engine research note ([f7fd5f7](https://github.com/imharrisonking/canopy/commit/f7fd5f74fc2a90ac83c75ea1bde68d43444e4ce9))
* rename and size cloud training plan ([730439c](https://github.com/imharrisonking/canopy/commit/730439cc17d4f3d0f4450bce0767cafe6dba4278))
* require visual PR review evidence ([ea43ac0](https://github.com/imharrisonking/canopy/commit/ea43ac00a33af3d0b897edcf89f2e944354a94df))
* review training engine structure ([8d8adcd](https://github.com/imharrisonking/canopy/commit/8d8adcd9405c049ae03fe65da9c55b65ebd69af4))
* **training:** link baseline PR review evidence ([05646a0](https://github.com/imharrisonking/canopy/commit/05646a0f6692febde8c5f49f979d3c00f0716591))

## [0.2.0](https://github.com/imharrisonking/canopy/compare/v0.1.0...v0.2.0) (2026-12-09)


### Features

* **data:** prepare SpaceNet 2 footprint snapshots ([9b2f19c](https://github.com/imharrisonking/canopy/commit/9b2f19c5771fd3b89513ffac7de1439644f0f8cc))


### Bug Fixes

* **data:** support geographic SpaceNet image CRS ([ce7a156](https://github.com/imharrisonking/canopy/commit/ce7a15683e9de44096f05a46d4ec7038e0c836e0))


### Documentation

* **architecture:** map the Canopy training and inference workflow ([3814d5c](https://github.com/imharrisonking/canopy/commit/3814d5c12cefe5d66f7ca4a8aa17d2c278ae1cb0))
* **architecture:** record the project layout and worktree convention ([9b81215](https://github.com/imharrisonking/canopy/commit/9b81215c87711983578e144a41eadfc46835cf1e))
* standardize Python docstrings and annotations ([a3f42e0](https://github.com/imharrisonking/canopy/commit/a3f42e0b4045e932404513709576c7125a281f55))
* **testing:** clarify real SpaceNet smoke coverage ([3fdbc6d](https://github.com/imharrisonking/canopy/commit/3fdbc6dd9d459bddb4f2bdb84b2ea52e95020c2d))

## 0.1.0 (2026-12-08)


### Features

* **packaging:** initialise the Canopy Python package ([3e7f1fd](https://github.com/imharrisonking/canopy/commit/3e7f1fd8b43c9d5b184932851252748c6fc5685a))
* **packaging:** set up the Canopy Python project ([dd77445](https://github.com/imharrisonking/canopy/commit/dd774458908c271507bab6a28622bad6e6cb978f))


### Bug Fixes

* **packaging:** expose Canopy as import canopy ([b29f005](https://github.com/imharrisonking/canopy/commit/b29f0053bf287f94e916edd34d68295d99d7d126))


### Documentation

* add a layered Canopy project manual ([1cfa8e8](https://github.com/imharrisonking/canopy/commit/1cfa8e8e41d4971b0afcd89e37222da9277e860c))
