# Separating Touching Buildings with Polygon-Derived Boundary Targets

In [Tutorial 04](04-loss-calibration-and-multi-city-scaling.md), calibrating **ConvNeXt-Tiny U-Net** with nodata-aware `bce_dice` loss and scaling across all four SpaceNet 2 cities pushed semantic building-footprint IoU to **`0.7263`** on Paris (single-city) and **`0.8003`** across four cities (`0.7330` on Paris).

Pixel-level IoU tells us *how much roof area* the model finds, but it hides an important failure mode whenever buildings touch. In dense European neighborhoods like Paris, adjacent terraced houses share party walls or sit less than a metre apart. A binary segmentation model predicts `1` everywhere there is roof—so an entire row of five townhouses collapses into **one connected blob**. Total roof area barely changes, yet every individual house loses its identity.

Can we separate touching buildings **without** replacing our fast U-Net with a heavy instance-segmentation framework like Mask R-CNN or Mask2Former?

This tutorial walks through Canopy's controlled [issue #7](https://github.com/imharrisonking/canopy/issues/7) experiment on the frozen SpaceNet 2 `AOI_3_Paris` 1 km spatial split (`paris-full-1km`, snapshot `a8145f16dfbe`):

- **Design:** Add **one extra output channel** (`+33` parameters on a 31.9M-parameter `ConvNeXt-Tiny U-Net`) trained to predict polygon-derived perimeters and narrow inter-building contact seams, paired with lightweight seed-and-grow post-processing.
- **Result on 146 held-out Paris test tiles (`2,123` buildings $\ge 10\text{ m}^2$):** Overall instance **F1@0.50 jumps `+3.52 pp`** (`0.7236 → 0.7588`), adjoining-tiles **F1@0.50 jumps `+4.55 pp`** (`0.7133 → 0.7588`), interior-only **F1@0.50 jumps `+5.36 pp`** (`0.6964 → 0.7500`), **merged GT buildings drop `40.2%`** (`403 → 241`), recall on verified adjoining buildings climbs **`+15.74 pp`** (`33.44% → 49.18%`), and **semantic IoU also rises `+0.59 pp`** (`0.7262 → 0.7321`).
- **Trade-off & verdict:** Split errors rise from `50` (`2.4%`) to `94` (`4.4%`) on multi-wing or stepped-roof buildings, yet net excess errors fall `13.7%` (`277 → 239`). The 2-channel boundary head clearly earns its tiny complexity when individual building identity matters; dedicated instance models remain deferred.

---

## Why Binary Thresholding Alone Cannot Separate Touching Roofs

Before training anything new, we ran a validation sweep (`fg_threshold` from `0.40` to `0.60`) on our existing `#41` binary `ConvNeXt-Tiny U-Net (bce_dice)` baseline across all 200 Paris validation tiles (`issue7-baseline-val-sweep`):

- At its optimal validation threshold (`fg = 0.45`), 8-connected components achieved **F1@0.50 = `0.7440`** (`P = 0.7885`, `R = 0.7043`) with **`227` merge events**—merging **`53.4%`** of all verified adjoining ground-truth buildings.
- Pushing the threshold all the way up to `0.60` barely dented that merge rate (`53.4% → 52.4%`, `227 → 218` merges) while nudging split errors upward (`62 → 69`).

Because the binary target labels shared walls as `1` just like roof interiors, the network has no supervision telling it where one house ends and the next begins.

---

## Architecture: Two-Channel Boundary Supervision & Seed-and-Grow

Every Canopy prepared snapshot already preserves each tile's original SpaceNet 2 GeoJSON polygons (`manifest.json["samples"][*]["labels"]`). That lets us derive exact polygon boundary and contact targets **directly on the frozen `paris-full-1km` split (`a8145f16dfbe`)** without re-preparing imagery or changing the `snapshot_id`.

```mermaid
flowchart TD
    geo["Preserved SpaceNet 2 GeoJSON Polygons (3D Z dropped to 2D)"] --> fg["Channel 0: Binary Building Foreground"]
    geo --> bnd["Channel 1: 2 px Perimeter Stroke + 2 px Inter-Polygon Contact Zone"]
    fg --> ds["SpaceNetDataset (parallel zlib-compressed boundary cache: ~4 MB for 802 tiles)"]
    bnd --> ds
    ds --> net["ConvNeXt-Tiny U-Net (out_channels = 2 · +33 params · BF16 + NHWC)"]
    net --> loss["Nodata-Masked Multi-Channel BCE + Dice Loss"]
    net --> val["Validation Grid Sweep (200 tiles -> freeze fg=0.60, bnd=0.45)"]
    val --> seeds["4-Connected Interior Seeds (p_fg >= 0.60 and p_bnd < 0.45, >= 25 px)"]
    seeds --> grow["Vectorized Simultaneous Region Growing back into p_fg >= 0.60"]
    grow --> fb["Unseeded Foreground Component Fallback (preserves small sheds)"]
    fb --> match["1-to-1 UTM Polygon Matching (IoU >= 0.50 & 0.75 · Merges · Splits)"]
```

### Key Design Decisions

1. **Two-channel `[foreground, boundary]` instead of 3-class softmax:** Keeping Channel 0 as the standard binary building mask means semantic IoU stays directly comparable to our `#41` binary baseline, and switching any Canopy architecture between 1-channel and 2-channel takes only `model.out_channels = 2` and `training.target_mode = "foreground_boundary"`.
2. **Perimeter stroke + inter-polygon contact zone:** In `src/canopy/data/instances.py`, each building polygon is converted to 2D pixel space via `shapely.force_2d` and C-accelerated `shapely.affinity.affine_transform` (SpaceNet 2 GeoJSON polygons carry `z = 0` coordinates). We rasterize a `2 px` stroke around every exterior/interior ring *plus* any narrow `<= 2 px` gap where distinct buildings' buffers overlap (`STRtree` lookup). Pure contact-only targets cover `< 0.5%` of pixels and are hard to optimize; combining outlines with contact zones gives dense, crisp edge gradients everywhere.
3. **Zero-mutation, zero-slowdown target caching:** During `SpaceNetDataset.__init__`, boundary masks are rasterized once in parallel alongside header alignment checks and stored in memory with `zlib.compress(..., level=1)`. Because sparse `650 × 650` binary boundary masks compress ~80×, all 802 Paris training tiles occupy only **~4 MB of RAM** and decompress in ~0.3 ms per tile—keeping Modal A10 training speed almost identical to the 1-channel baseline (`19.4 min` vs `17.6 min`).
4. **Zero-dependency seed-and-grow post-processing:** Rather than pulling in `scipy` or `scikit-image`, Canopy uses GDAL's C++ `rasterio.features.shapes` / `rasterize` for 4-connected seed labeling, drops tiny noise seeds `< 25 px` (`~2.25 m²`), and expands retained seeds back into the full foreground mask (`p_fg >= t_fg`) via vectorized 8-neighbor NumPy ring dilation (breaking ties by highest foreground probability). Any small detached building whose entire roof was covered by the boundary band is retained via an unseeded connected-component fallback so recall on small structures is preserved.

---

## Evaluation Protocol: Fair Instance Scoring & Clipping Policy

Instance-level benchmarks are easy to game or misread unless the matching rules and edge cases are stated upfront:

- **Optimal 1-to-1 polygon matching:** Both GT polygons and predicted label maps are projected into each tile's local UTM metre CRS (`EPSG:32631` for Paris). We compute exact polygon IoU pairs via `STRtree` and solve maximum-weight 1-to-1 assignment (exact Kuhn–Munkres algorithm) at **IoU $\ge 0.50$** (SpaceNet 2's standard threshold) and **IoU $\ge 0.75$** (strict alignment).
- **Explicit merge and split counters:**
  - A **merge event** occurs whenever one predicted polygon overlaps $\ge 2$ distinct GT buildings by at least `25%` of each GT building's area (`merged_gt_count` counts the absorbed GT buildings; `excess_merges = sum(k - 1)`).
  - A **split event** occurs whenever one GT building is overlapped by $\ge 2$ distinct predicted polygons by at least `25%` of each prediction's area (`split_pred_count` counts the fragments; `excess_splits = sum(k - 1)`).
- **Observed-pixel clipping and minimum-area policy:**
  - All observed pixels (`nodata = 255` excluded) remain scored in semantic IoU / Dice.
  - Ground-truth polygons are clipped to each tile's observed valid pixels so buildings hidden under image nodata are never counted as misses.
  - All GT and predicted instances smaller than `min_area_m2 = 10.0 m²` (including clipped tile-border slivers and tiny sheds, matching `canopy infer --min-area-m2 10`) are excluded from instance matching.
  - Substantial edge-clipped buildings (`>= 10.0 m²`) stay in primary metrics, and a separate **`Interior only`** breakdown excludes every border-touching building (`1,473` of `2,123` test buildings) so edge effects stay transparent.
- **Verified adjoining-buildings subset:** A tile enters the adjoining subset if it has at least one pair of distinct GT polygons within `<= 1.0 m` in UTM or merged under 8-connected binary rasterization. On the 146-tile Paris test split, **`49` tiles** (`1,811` GT buildings) contain **`174` verified adjoining pairs** (`305` adjoining GT buildings), including `17` tiles (`41` GT buildings) where even the ground-truth binary mask merges distinct buildings.

---

## Step-by-Step Walkthrough

### 1. Offline CPU Smoke Check (4-Tile Fixture)

Before touching a cloud GPU, verify 2-channel training, threshold tuning, and paired instance evaluation locally on the bundled 4-tile Paris fixture:

```sh
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip data/raw/paris-tiny
uv run --locked canopy prepare-spacenet2 --config configs/experiments/spacenet2-unet-smoke.toml

uv run --locked --extra training canopy train \
  --manifest data/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-boundary-smoke.toml \
  --device cpu
```

### 2. Controlled 30-Epoch Modal A10 Training

The boundary config ([`spacenet2-convnext-tiny-unet-boundary.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-boundary.toml)) matches `#41`'s [`spacenet2-convnext-tiny-unet-bce-dice.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice.toml) in every hyperparameter (seed `42`, 30 epochs, AdamW `lr = 2e-4`, cosine schedule with 2-epoch warmup, BF16, `channels_last`, `batch_size = 4`, geometric flips/rotations), changing only `out_channels = 2` and `target_mode = "foreground_boundary"`:

```sh
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-convnext-tiny-unet-boundary.toml \
  --run-id issue7-convnext-tiny-boundary-30ep
```

Run `20261230T111647.283457Z-spacenet2-convnext-tiny-unet-boundary` finished 30 epochs in **`19.4 min`** (`1,166.9 s`) at **`3.42 / 4.33 GiB` peak VRAM** (virtually identical to the binary baseline's `3.41 / 4.33 GiB`), selecting **epoch 23** with validation foreground IoU **`0.7189`** (edge-ahead of the binary baseline's `0.7179` @ `0.50`) and boundary Dice **`0.4223`** (`recall = 0.5112`) on 2-pixel perimeters.

![30-epoch BCE+Dice training and validation curves for 2-channel ConvNeXt-Tiny U-Net on Paris](images/boundary-training-curves.png)

### 3. Validation-Only Threshold Calibration

Next, we swept `(fg_threshold, boundary_threshold)` strictly on the 200-tile Paris validation split, maximizing validation instance **F1@0.50** (breaking ties by adjoining-tile F1@0.50, fewest merge + split events, then semantic IoU):

```sh
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate-instances \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/issue7-convnext-tiny-boundary-30ep/20261230T111647.283457Z-spacenet2-convnext-tiny-unet-boundary \
  --split validation \
  --tune-threshold \
  --run-id issue7-boundary-val-sweep
```

- **Binary baseline (`issue7-baseline-val-sweep`):** Selected **`fg = 0.45`** (`Val F1@50 = 0.7440`, `adj F1@50 = 0.7375`, `227` merges, `62` splits, `sem IoU = 0.7182`).
- **Boundary seed-grow (`issue7-boundary-val-sweep`):** Selected **`fg = 0.60, bnd = 0.45`** (`Val F1@50 = 0.7647` **`+2.07 pp`**, `adj F1@50 = 0.7640` **`+2.65 pp`**, `136` merges **`-40.1%`**, `128` splits, `sem IoU = 0.7176`).

### 4. One-Shot Held-Out Paris Test Comparison

With both checkpoints and validation thresholds frozen, we ran a single paired evaluation on the untouched 146-tile Paris test split:

```sh
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate-instances \
  --manifest datasets/paris-full-1km/manifest.json \
  --baseline-run-path runs/issue41-convnext-tiny-bce-dice-30ep/20261227T213512.160449Z-spacenet2-convnext-tiny-unet-bce-dice \
  --boundary-run-path runs/issue7-convnext-tiny-boundary-30ep/20261230T111647.283457Z-spacenet2-convnext-tiny-unet-boundary \
  --split test \
  --baseline-fg-threshold 0.45 \
  --boundary-fg-threshold 0.60 \
  --boundary-threshold 0.45 \
  --gallery-count 8 \
  --run-id issue7-paris-test-comparison
```

---

## Observed Results on Held-Out Paris Test (`146` Tiles)

![Held-out Paris test semantic and instance metrics alongside the validation merge-split trade-off curve](images/boundary-targets-summary.png)

| Metric (`paris-full-1km` test, `146` tiles) | Binary CC (`fg=0.45`) | Boundary Seed-Grow (`fg=0.60, bnd=0.45`) | Delta |
| --- | ---: | ---: | ---: |
| **Parameters** | `31,935,713` | `31,935,746` | **`+33`** |
| **Semantic IoU** (all observed pixels) | `0.7262` | **`0.7321`** | **`+0.59 pp`** |
| **All tiles F1@0.50** (`2,123` GT) | `0.7236` (`P=0.7804`, `R=0.6745`) | **`0.7588`** (`P=0.7817`, `R=0.7372`) | **`+3.52 pp`** |
| **All tiles F1@0.75** (`2,123` GT) | `0.4007` | **`0.4112`** | **`+1.04 pp`** |
| **Adjoining tiles F1@0.50** (`49` tiles, `1,811` GT) | `0.7133` (`P=0.7739`, `R=0.6615`) | **`0.7588`** (`P=0.7824`, `R=0.7366`) | **`+4.55 pp`** |
| **Interior-only F1@0.50** (`1,473` non-border GT) | `0.6964` (`P=0.7682`, `R=0.6368`) | **`0.7500`** (`P=0.7791`, `R=0.7230`) | **`+5.36 pp`** |
| **Adjoining GT Recall@0.50** (`305` GT) | `0.3344` (`102 / 305`) | **`0.4918`** (`150 / 305`) | **`+15.74 pp`** |
| **Adjoining GT Merge Rate** (`305` GT) | `57.38%` (`175 / 305`) | **`37.70%`** (`115 / 305`) | **`-19.67 pp`** |
| **Merge events / Merged GT buildings** | `180` / `403` (`19.0%` of GT) | **`116`** / **`241`** (`11.4%` of GT) | **`-35.6%` / `-40.2%`** |
| **Split events / Split predictions** | **`50`** / `104` (`2.4%` of GT) | `94` / `207` (`4.4%` of GT) | `+44` (`+2.0 pp`) |
| **Net excess errors** (`excess_merges + excess_splits`) | `223 + 54 = 277` | **`125 + 114 = 239`** | **`-38` (`-13.7%`)** |

Three patterns jump off the table:

1. **Precision held flat while recall surged `+6.27 pp`:** Separating one merged blob covering three terraced houses into three matching footprints converts 1 FP + 3 FNs into 3 TPs—lifting recall (`0.6745 → 0.7372`) without hurting precision (`0.7804 → 0.7817`).
2. **Interior-only buildings saw an even bigger gain (`+5.36 pp`):** Buildings fully inside the tile are far more likely to sit inside multi-house terraces than border-clipped edges, so excluding tile borders reveals the true separation impact.
3. **Joint boundary supervision helped semantic segmentation too (`+0.59 pp`):** Predicting polygon outlines explicitly sharpened building edges (`0.7262 → 0.7321`), nearly matching our 4-AOI model's `0.7330` on Paris using Paris-only training data.

---

## Visual Inspection: Wins and Honest Failure Modes

### Where Boundary Targets Win: Dense Paris Rowhouses

![Paired qualitative comparison showing boundary separation gains on held-out Paris test tiles img781, img735, img913, and img691](images/boundary-paired-instances-wins.jpg)

*How to read the colors: fill colors in columns 2, 3, and 5 are arbitrary per-instance categorical IDs (numbered independently per column)—neighboring roofs with different fill colors are separate buildings, while a single fill color spanning adjacent roofs is one merged blob. Outlines carry meaning: **gold** in column 2 marks verified adjoining GT buildings, **red** in columns 3 and 5 marks predicted merge errors, and **white** marks all other instances.*

Look at column 4 (**Predicted Boundary Prob**): the 2-channel U-Net learns crisp, continuous outlines *and* internal party walls between adjacent terraced homes:

- **`AOI_3_Paris_img913`:** Binary CC produced `5` merge events (`F1@50 = 0.72`); boundary seed-grow dropped merges to **`1`** with **`0` splits**, climbing to **`F1@50 = 0.82` (`+10.6 pp`)**.
- **`AOI_3_Paris_img691`:** Binary CC fused whole residential terraces (`6` merges, `Pred = 58` vs `GT = 71`, `F1@50 = 0.73`); boundary seed-grow recovered `64` distinct roofs (`F1@50 = 0.83`, `+10.1 pp`, only `1` split).
- **`AOI_3_Paris_img781` and `img735`:** Merges dropped from `10 → 6` and `9 → 4`, raising per-tile F1@50 by `+4.5` to `+8.5 pp`.

### Honest Failure Modes: Over-Splitting & Shadow-Obscured Terraces

![Paired qualitative comparison showing over-split regressions on img1311 and img551 and persistent merges on img870 and img825](images/boundary-paired-instances-failures.jpg)

Inspecting the highest-split and highest-persistent-merge test tiles shows clearly where this simple boundary approach hits its ceiling:

- **Over-splitting complex roofs (`img1311`, `img551`):** Splits rose (`1 → 5` and `0 → 4`) on elongated apartment blocks and L-shaped courtyard buildings where roof-ridge height changes, gables, or dormer shadows look visually indistinguishable from party walls in 0.3 m RGB. (Even on both tiles, overall F1@50 still improved by `+5.3 pp` because merge reductions outweighed the extra splits.)
- **Persistent merges (`img870`, `img825`):** Continuous urban terraces with uniform flat roofs or deep street shadows produce weak or broken boundary probabilities along shared walls, leaving `4–6` merged clusters per tile (`37.7%` of adjoining GT buildings overall).

---

## Verdict & What's Next

- **Does the boundary target earn its complexity?** **Yes, clearly, whenever per-building instance identity matters.** Adding one output channel (`+33` parameters, zero extra VRAM, zero new dependencies) cuts merged GT buildings by `40.2%`, lifts adjoining-tile F1@0.50 by `+4.55 pp`, and improves semantic IoU by `+0.59 pp`.
- **Should we adopt a dedicated instance model (Mask R-CNN / Mask2Former)?** **No—defer.** Canopy's next core stage is area-based rooftop solar PV screening ([issue #9](https://github.com/imharrisonking/canopy/issues/9)), which depends primarily on georeferenced roof area rather than parcel-level party-wall splits. If a future per-owner rooftop product needs adjoining recall well past `50%`, scaling this 2-channel recipe to all 4 SpaceNet 2 AOIs—or testing a learned distance-transform energy head—is a much lighter next step before introducing anchor/query instance architectures.
- **Default inference artifact:** Keep the published `v0.7.0` 4-AOI 1-channel `ConvNeXt-Tiny U-Net` bundle as Canopy's default area-based inference model until a multi-city 2-channel model is trained and wired into `canopy infer`.

For the concise reference tables and full reproduction flags, see [Boundary targets](../docs/BOUNDARY_TARGETS.md).

---

## Data Attribution

All figures are rendered derivatives of SpaceNet 2 (`AOI_3_Paris`) satellite imagery and building annotations licensed under **CC BY-SA 4.0** ([SpaceNet Buildings Dataset v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. https://arxiv.org/abs/1807.01232
