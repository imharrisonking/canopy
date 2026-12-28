# Loss Calibration and Multi-City Scaling Across SpaceNet 2

In [Tutorial 03](03-comparing-transfer-learning-and-transformers.md), a controlled six-architecture benchmark on Paris (`snapshot a8145f16dfbe`) promoted **ConvNeXt-Tiny U-Net** (`0.7180` held-out test IoU, BSD-3-Clause) over ResNet-34 (`0.6918`), Swin-V2-Tiny (`0.7013`), and non-commercial SegFormer-B0 (`0.6913`).

That study also left two big, practical questions wide open:

1. **Calibration & loss objective:** Training with `positive_weight = 10.0` weighted BCE inflated predicted probabilities so badly that every pretrained model needed a `0.75–0.85` threshold to perform well (`0.6553 → 0.7103` val IoU for ConvNeXt-Tiny). Can a nodata-aware **BCE + soft Dice** loss fix probability calibration and improve IoU—and do photometric/scale augmentations help on top?
2. **Geographic generalization:** Every model so far had trained on just **802 tiles from Paris**. What happens when that Paris model faces desert suburbs in Las Vegas, dense industrial halls and off-nadir high-rises in Shanghai, or sand-colored mud-brick compounds in Khartoum—and what happens when we expand training **9.3×** to all four official SpaceNet 2 cities (**10,592 tiles**)?

This walkthrough documents both milestones in sequence:

- **Step 1 ([issue #41](https://github.com/imharrisonking/canopy/issues/41)):** Switching `ConvNeXt-Tiny U-Net` from weighted BCE to convex **BCE + Dice** eliminates the threshold skew (`0.7260` at default `0.50` vs `0.7263` at tuned `0.35`, **`+0.82 pp`** on Paris test with zero extra parameters or latency).
- **Step 2 ([issue #42](https://github.com/imharrisonking/canopy/issues/42)):** Scaling the exact same `ConvNeXt-Tiny (BCE+Dice)` recipe to all four SpaceNet 2 AOIs (**`spacenet2-all4-1km`**, snapshot `3dca3c79267c`) lifts cross-city held-out test IoU by **`+35.80 pp`** (**`0.4423 → 0.8003`**, including `+62.70 pp` in Khartoum and `+48.06 pp` in Shanghai) while **also improving Paris itself** from `0.7263 → 0.7330` (`+0.67 pp`, `+1.50 pp` over #4).

---

## Architecture of the Two-Stage Upgrade

To keep every improvement causally attributable, we never stack unverified changes together. First we hold the Paris dataset fixed and isolate the loss + augmentation recipe; then we hold the winning architecture and loss fixed and scale the data from 1 city to all 4 cities while verifying zero test leakage against our original Paris split:

```mermaid
flowchart LR
    p1["Paris Baseline (#4 · ConvNeXt WBCE · 0.7180)"] --> loss["Stage 1 (#41): BCE+Dice + Aug Ablations (same Paris split a8145f16dfbe)"]
    loss --> win1["Winner: BCE+Dice (geometric only · 0.7263 Paris test · 0.7260 @ 0.50)"]
    win1 --> prep["Stage 2 (#42): Prepare 4-AOI Snapshot 3dca3c79267c (10,592 tiles · 4 UTM zones)"]
    prep --> train4["Train 4-AOI ConvNeXt-Tiny (30 ep · Modal A10 · BF16)"]
    train4 --> sweep["Validation Sweep (1,590 tiles -> thr 0.45 · 0.7936 val IoU)"]
    sweep --> eval4["One-Shot Held-Out Test: 4-AOI (1,533 tiles -> 0.8003) & Paris (146 tiles -> 0.7330)"]
```

---

## Part 1: Fixing Threshold Skew with Nodata-Aware BCE + Dice (#41)

### Why Weighted BCE Needed `0.85` Thresholds

With `positive_weight = 10.0`, every missed building pixel costs 10× a false positive during training. The optimizer responds by pushing background probabilities upward everywhere, so the model's raw probabilities no longer reflect calibrated building likelihood—and default `threshold = 0.50` loses **`5.50 pp`** of IoU on ConvNeXt-Tiny (`0.6553` vs `0.7103` at `0.85`).

Replacing weighted BCE with a nodata-masked convex **BCE + soft Dice** loss solves both class imbalance and calibration simultaneously:

$$\mathcal{L}_{\text{bce\_dice}} = (1 - w_{\text{dice}})\,\mathcal{L}_{\text{BCE}}(p, y; \text{valid}) + w_{\text{dice}}\,\left(1 - \frac{2 \sum p \cdot y + s}{\sum p + \sum y + s}\right)$$

With `positive_weight = 1.0`, `dice_weight = 0.5`, and Laplace smoothing `smooth = 1.0` computed strictly over observed pixels (`valid = 1`, excluding `nodata = 255`), the Dice term directly optimizes overlap without biasing the BCE log-odds upward. Validation and test losses accumulate BCE sums and soft Dice intersection/cardinality micro-style across the entire split so loss values are invariant to evaluation batch size.

### Controlled Paris Validation Ablations

On the exact same frozen `paris-full-1km` split (`a8145f16dfbe`, 802 train / 200 val / 146 test, `seed = 42`, 30 epochs on Modal A10), we compared two new recipes against #4's `ConvNeXt-Tiny (WBCE)` baseline:

1. **`bce_dice` (geometric flips/rotations only)** — [`spacenet2-convnext-tiny-unet-bce-dice.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice.toml)
2. **`bce_dice` + photometric & mild scale/crop augmentations** — [`spacenet2-convnext-tiny-unet-bce-dice-aug.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice-aug.toml) (train-only brightness/contrast/gamma jitter on observed pixels + random `[0.85, 1.15]` scale/crop with nodata-safe bilinear validity masking)

![ConvNeXt-Tiny U-Net BCE+Dice and photometric/scale augmentation validation curves and threshold sweeps](images/bce-dice-ablation-curves.png)

| Recipe (`ConvNeXt-Tiny`, `paris-full-1km`, 30 ep) | Best epoch | Val IoU @ `0.50` | Tuned thr | Val IoU @ tuned | Val Dice | Val P / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **#4 Baseline (`WBCE`, `pos_weight=10`)** | 26 | 0.6553 | 0.85 | 0.7103 | 0.8306 | 0.8170 / 0.8447 |
| **`bce_dice` (geometric only)** | **29** | **0.7179** (`+6.26 pp`) | **0.35** | **0.7185** (`+0.82 pp`) | **0.8362** | **0.8251 / 0.8476** |
| **`bce_dice` + photometric & scale aug** | 30 | 0.7148 (`+5.95 pp`) | 0.35 | 0.7151 (`+0.48 pp`) | 0.8339 | 0.8194 / 0.8489 |

Two honest observations stood out immediately:

- **Calibration is fixed:** `bce_dice` turns the sharp skewed threshold curve into a broad, flat plateau across `0.35–0.55` where default `0.50` sits within `0.06 pp` of the grid peak (`0.7179` vs `0.7185`).
- **Extra augmentations did not beat geometric-only on homogeneous Paris within 30 epochs:** `bce_dice + aug` beat #4 (`0.7151` vs `0.7103`) and was still climbing at epoch 30, but trailed `bce_dice` alone by `-0.34 pp` on single-sensor Paris tiles. Following our strict validation-selection discipline, we froze **`bce_dice` (geometric only)** and left `bce_dice + aug` untouched on test.

### Held-Out Paris Test Gain (+0.82 pp)

Evaluating the frozen `bce_dice` checkpoint once on the 146 held-out Paris test tiles (`comparisons/issue41-paris-test-convnext-bce-dice`) confirmed that the `+0.82 pp` validation gain transferred cleanly to test:

- **#4 Baseline (`WBCE @ 0.85`):** `0.7180` test IoU (`0.8359` Dice, `P = 0.8311 / R = 0.8407`)
- **#41 Winner (`BCE+Dice @ 0.50` default):** **`0.7260` test IoU** (`0.8412` Dice, `P = 0.8417 / R = 0.8408` — cutting FP pixels by 7.5% at the default threshold!)
- **#41 Winner (`BCE+Dice @ 0.35` val-tuned):** **`0.7263` test IoU** (`0.8414` Dice, `P = 0.8332 / R = 0.8498`)

![Held-out test disagreements comparing ConvNeXt-Tiny WBCE (#4) vs BCE+Dice (#41) on Paris tiles img204, img1449, img1629, and img263](images/bce-dice-test-disagreements.jpg)

On `AOI_3_Paris_img1449`, `BCE+Dice` recovers the entire shaded half of the curved apartment roof (`0.689 → 0.795` IoU); on border sliver `img204`, IoU jumps from `0.052 → 0.555`; and on empty tile `img263`, spurious false positives drop by 33–37%.

---

## Part 2: Scaling 9.3× to All Four SpaceNet 2 Cities (#42)

With `ConvNeXt-Tiny (BCE+Dice)` calibrated and proven on Paris, we scaled data coverage from 1 city to **all four official SpaceNet 2 AOIs**: Las Vegas (`AOI_2_Vegas`), Paris (`AOI_3_Paris`), Shanghai (`AOI_4_Shanghai`), and Khartoum (`AOI_5_Khartoum`).

### Real-World Engineering Hurdles Caught at 10× Scale

Moving from 1,148 Paris tiles to **10,592 multi-city tiles** on cloud storage immediately surfaced three real-world engineering issues that single-city tests never hit:

1. **Degenerate OGR tile-clipping geometries in Vegas/Shanghai/Khartoum:** SpaceNet 2 clipped city-wide building polygons to 200 m × 200 m tile boundaries using GDAL/OGR, occasionally turning edge-grazing polygons into zero-area `Point`, `LineString`, or mixed `GeometryCollection` features (first hit on `AOI_2_Vegas_img1.geojson`) and sub-pixel edge slivers. We updated `canopy prepare-spacenet2` to extract polygons from `GeometryCollection`s, skip zero-area `Point`/`LineString` clipping artifacts, and tolerate in-bounds sub-pixel/nodata-edge slivers while still failing fast on out-of-bounds CRS or pairing errors.
2. **Remote FUSE I/O latency on 10,592 tiles:** Sequentially inspecting and hashing 10,592 image/label pairs over a Modal Volume took >35 minutes single-threaded, and sequential header alignment verification in `SpaceNetDataset.__init__` took 52 minutes on 9,059 train+val tiles. Parallelizing both with bounded `ThreadPoolExecutor` pools cut 4-AOI snapshot preparation to **under 8 minutes** and cut 1,590-tile evaluation startup from **~9 minutes down to 7.8 seconds**—a ~70× startup speedup with 100% deterministic output.
3. **Per-AOI metrics and opt-in cross-snapshot comparisons:** Multi-city models need both overall micro scores and per-city breakdowns (`metrics_by_aoi` in `metrics.json` and `comparison.json`), plus an explicit `--allow-cross-snapshot` flag to compare a 4-AOI checkpoint alongside Paris-only baselines on the exact same frozen manifest without loosening default snapshot provenance checks.

### Preparing and Verifying Frozen Snapshot `spacenet2-all4-1km`

```sh
# 1. Populate all 4 raw SpaceNet 2 AOIs onto the Modal Volume (skips existing Paris files)
uv run --locked --extra workflows canopy-workflow download spacenet2-convnext-tiny-unet-all4-bce-dice

# 2. Prepare one combined 1 km density-stratified 4-AOI snapshot on a Modal CPU worker
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action prepare \
  --dataset-name spacenet2-all4-1km \
  --aois AOI_2_Vegas,AOI_3_Paris,AOI_4_Shanghai,AOI_5_Khartoum
```

That produced frozen snapshot **`3dca3c79267c3a810f535305ad0a9adc68e19965cb98d61d74811f9d38dd4d5c`** (`3dca3c79267c`):

| AOI | Local Split CRS | Total tiles | Train / Val / Test tiles | Train / Val / Test 1 km blocks | Bldg pixel % (tr / va / te) |
| --- | --- | ---: | ---: | ---: | ---: |
| `AOI_2_Vegas` | `EPSG:32611` | 3,850 | 2,754 / 580 / 516 | 158 / 34 / 34 | 18.66 / 19.60 / 19.49% |
| `AOI_3_Paris` | `EPSG:32631` | 1,148 | 802 / 200 / 146 | 46 / 10 / 10 | 6.25 / 8.22 / 8.88% |
| `AOI_4_Shanghai` | `EPSG:32651` | 4,582 | 3,204 / 660 / 718 | 217 / 47 / 47 | 11.92 / 13.24 / 11.81% |
| `AOI_5_Khartoum` | `EPSG:32636` | 1,012 | 709 / 150 / 153 | 73 / 15 / 15 | 16.36 / 21.30 / 11.22% |
| **Total** | Per-AOI UTM | **10,592** | **7,469 / 1,590 / 1,533** | **494 / 106 / 106** | — |

**Zero-leakage verification:** Because Canopy runs 1 km density-stratified block assignment independently inside each AOI's local UTM CRS with `seed = 42`, we verified programmatically before training that the `AOI_3_Paris` train (`802`), validation (`200`), and test (`146`) tile IDs inside `3dca3c79267c` match our original `paris-full-1km` snapshot (`a8145f16dfbe`) with **zero differences**.

![Frozen 4-AOI SpaceNet 2 1 km density-stratified RGB split maps across Vegas, Paris, Shanghai, and Khartoum](images/multi-aoi-split-maps.jpg)

### Training and Validation Threshold Sweep on Modal A10

We launched 30-epoch detached training on Modal A10 (`spacenet2-convnext-tiny-unet-all4-bce-dice.toml`, BF16 + NHWC, `batch_size = 4`, `lr = 2e-4` cosine with 2-epoch warmup, `bce_dice`, geometric flips/rotations only):

```sh
uv run --locked --extra workflows modal run --detach -m workflows.backends.modal \
  --action train \
  --manifest datasets/spacenet2-all4-1km/manifest.json \
  --config spacenet2-convnext-tiny-unet-all4-bce-dice.toml \
  --run-id issue42-convnext-tiny-all4-bce-dice-30ep
```

Each epoch took **~4.3 minutes** (`3.41 GiB` allocated / `4.34 GiB` reserved VRAM), climbing from **`0.7174` validation IoU on epoch 1** to **`0.7936` at epoch 30** across all 1,590 validation tiles (`0.8459` Vegas, `0.7134` Paris, `0.7616` Shanghai, `0.7467` Khartoum). Running `--split validation --tune-threshold` selected **`threshold = 0.45`** (`0.79363` IoU vs `0.79357` at default `0.50`—again demonstrating rock-solid calibration).

---

## Results: Cross-Geography Generalization & Paris Progression

With epoch 30 and `threshold = 0.45` (plus default `0.50` as a calibration check) frozen, we ran our one-shot held-out test evaluations on both the 1,533-tile 4-AOI test split and the exact 146-tile frozen Paris test split (`a8145f16dfbe`):

```sh
# Cross-geography comparison on all 1,533 held-out 4-AOI test tiles
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action compare \
  --manifest datasets/spacenet2-all4-1km/manifest.json \
  --split test \
  --run-id issue42-all4-test-comparison \
  --gallery-count 24 \
  --disagreement-count 8 \
  --allow-cross-snapshot \
  --candidates "Paris-only (#41 @ 0.35)=runs/issue41-convnext-tiny-bce-dice-30ep/20261227T213512.160449Z-spacenet2-convnext-tiny-unet-bce-dice@0.35;4-AOI (#42 @ 0.45)=runs/issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice@0.45;4-AOI (#42 @ 0.50)=runs/issue42-convnext-tiny-all4-bce-dice-30ep/20261228T150255.276747Z-spacenet2-convnext-tiny-unet-all4-bce-dice@0.50"
```

![Per-city cross-geography test IoU comparing Paris-only #41 vs 4-AOI #42 alongside 30-epoch validation progression and threshold sweep](images/multi-aoi-results.png)

### Per-City Held-Out Test Breakdown (1,533 Tiles)

| Held-out Test AOI | Tiles | Paris-only `#41 @ 0.35` IoU | **4-AOI `#42 @ 0.45` IoU (Dice · P / R)** | **4-AOI `#42 @ 0.50` IoU** | Gain vs Paris-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`AOI_2_Vegas`** | 516 | `0.5815` | **`0.8528`** (`0.9206 · 0.915 / 0.927`) | **`0.8530`** | **`+27.13 pp`** |
| **`AOI_3_Paris`** | 146 | `0.7263` | **`0.7330`** (`0.8459 · 0.850 / 0.842`) | **`0.7323`** | **`+0.67 pp`** |
| **`AOI_4_Shanghai`** | 718 | `0.2938` | **`0.7744`** (`0.8729 · 0.867 / 0.879`) | **`0.7743`** | **`+48.06 pp`** |
| **`AOI_5_Khartoum`** | 153 | `0.0663` | **`0.6933`** (`0.8189 · 0.790 / 0.850`) | **`0.6932`** | **`+62.70 pp`** |
| **Overall 4-AOI micro** | **1,533** | **`0.4423`** | **`0.8003`** (`0.8891 · 0.882 / 0.897`) | **`0.8003`** | **`+35.80 pp`** |

### Full Canopy Progression on the Identical 146 Paris Test Tiles (`a8145f16dfbe`)

| Milestone | Model & Recipe | Threshold | Paris Test IoU | Paris Test Dice | Precision / Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| **#3** | Plain U-Net (scratch, FP32, WBCE) | 0.50 | 0.4744 | 0.6435 | 0.5475 / 0.7805 |
| **#4** | ResNet-34 U-Net (Paris WBCE) | 0.75 | 0.6918 | 0.8178 | 0.7869 / 0.8512 |
| **#4** | ConvNeXt-Tiny U-Net (Paris WBCE) | 0.85 | 0.7180 | 0.8359 | 0.8311 / 0.8407 |
| **#41** | ConvNeXt-Tiny U-Net (Paris BCE+Dice) | 0.35 | 0.7263 | 0.8414 | 0.8332 / **0.8498** |
| **#42** | **ConvNeXt-Tiny U-Net (4-AOI BCE+Dice)** | **0.45** | **`0.7330`** | **`0.8459`** | **`0.8503`** / 0.8416 |

The single-city Paris model collapsed dramatically out of domain—missing 64% of Shanghai building pixels (`0.2938` IoU) and 93% of Khartoum roofs (`0.0663` IoU). Training on all four cities did not dilute Paris; instead, it **pushed Paris precision up from `0.8332 → 0.8503`** (cutting Paris false positives from `930k → 812k` px and lifting Paris IoU `+0.67 pp` to `0.7330`) while unlocking **`0.8003` overall 4-AOI test IoU** at zero extra inference cost (`31.94M` params, `379.8 MiB` VRAM, `19.1 ms/tile` A10).

---

## Visual Inspection: Four Cities, Four Failure Regimes

### Las Vegas: Desert Subdivisions & Commercial Roofs (`0.8528` IoU)

![Side-by-side held-out test comparison on Las Vegas tiles img1522, img1632, img1817, and img1959](images/multi-aoi-test-vegas.jpg)

Vegas reaches the highest per-city accuracy (`0.8528` IoU, `0.9206` Dice). Paris-only misses pale tiled desert roofs and bleeds red false positives across apartment parking lots (`0.530–0.627`); 4-AOI training recovers sharp detached footprints across every block (`0.821–0.977`).

### Shanghai: Industrial Halls, Greenhouses, and Off-Nadir Roofs (`0.7744` IoU)

![Side-by-side held-out test comparison on Shanghai industrial and greenhouse tiles img4169, img5657, img6014, and img6789](images/multi-aoi-test-shanghai.jpg)

![Surfaced 4-AOI disagreement and failure tiles across Shanghai and Paris](images/multi-aoi-test-disagreements.jpg)

Shanghai produces the starkest cross-geography contrast:

- **Agricultural greenhouse rejection (`img5657`):** Paris-only (`0.321`, `P = 0.45`) falsely flags rows of dark plastic agricultural greenhouses as buildings; 4-AOI (`0.690`, `P = 0.95`) rejects the greenhouses cleanly.
- **Corrugated industrial & port halls (`img1357`, `img3405`, `img1355`, `img3603`, `img3503`, `img6789`):** Paris-only is nearly blind to huge corrugated metal and dark-brown factory roofs (`0.000–0.046` IoU), whereas 4-AOI climbs to **`0.922–0.990` IoU** (`ΔIoU = +0.92 to +0.97`).

### Khartoum & Off-Nadir Edge Errors (`0.6933` IoU)

![Held-out 4-AOI predictions on Shanghai solar-panel commercial roof img1113 and dense Khartoum desert roofs img1437](images/multi-aoi-test-khartoum-shanghai.jpg)

![Cross-city gallery covering Shanghai img7539, Khartoum img1563, Vegas AOI border img2397, and empty Paris img1394](images/multi-aoi-test-cross-city.jpg)

Inspecting `prediction-gallery-preview-03.jpg` and the mixed 4-city gallery makes the remaining failure modes crystal clear:

- **Off-nadir facade overhang (`AOI_4_Shanghai_img1113`, top):** On a massive solar-panel-covered Shanghai hall, 4-AOI recovers the whole roof cleanly but picks up a thin red FP ribbon along the left oblique facade wall.
- **Low-contrast mud-brick compounds (`AOI_5_Khartoum_img1437`, bottom):** Khartoum has the smallest training share (709 tiles) and the lowest foreground-vs-soil contrast. While 4-AOI lifts Khartoum IoU by `+62.70 pp` (`0.0663 → 0.6933`, `R = 0.8502`), narrow sand-colored alleys and walled courtyards still blend into adjacent flat roofs, causing precision (`0.7898`) to lag behind the other cities.
- **SpaceNet annotation-boundary gaps (`AOI_2_Vegas_img2397`):** Along the outer AOI boundary, SpaceNet marks a strip of visible houses as `0.0%` reference—both models accurately detect those real buildings, which counts as FP in automated pixel scores.

### Canonical Paris Tiles: `#4` vs `#41` vs `#42`

![Direct comparison on canonical Paris held-out test tiles img1402, img1451, img1630, and img472 across #4, #41, and #42](images/multi-aoi-paris-comparison.jpg)

On the identical four Paris reference tiles tracked since Tutorial 03, multi-city training tightens precision on dense terraced blocks (`img1402`, `P: 0.82 → 0.85`) and detached suburban homes (`img1451`: `0.785 → 0.796`, `P = 0.89`).

---

## Updated Recommendation & What's Next

- **Updated public model release candidate ([issue #13](https://github.com/imharrisonking/canopy/issues/13)):** Promote **4-AOI `ConvNeXt-Tiny U-Net (BCE+Dice)`** (`spacenet2-convnext-tiny-unet-all4-bce-dice`, epoch 30, `0.8003` 4-AOI test IoU / `0.7330` Paris test IoU @ `0.45`, and `0.8003` / `0.7323` @ default `0.50`, BSD-3-Clause, `121.9 MB` `safetensors`) as Canopy's primary release bundle, superseding the Paris-only checkpoints.
- **Remaining limits:**
  - Single random seed (`42`); SpaceNet 2 contains only these four cities, so unseen regions (for example snowy or steep-terrain roofs) remain out of distribution.
  - Binary semantic masks still merge tightly packed terraced houses in Paris and adjacent mud-brick compounds in Khartoum—instance separation via boundary/contact targets and watershed post-processing is next ([issue #7](https://github.com/imharrisonking/canopy/issues/7)), followed by 8× dihedral TTA and polygon regularization ([issue #43](https://github.com/imharrisonking/canopy/issues/43)).

---

## Data Attribution

All figures are rendered derivatives of SpaceNet 2 (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, `AOI_5_Khartoum`) satellite imagery and building annotations licensed under **CC BY-SA 4.0** ([SpaceNet Buildings Dataset v2](https://spacenet.ai/spacenet-buildings-dataset-v2/)).

> Van Etten, A., Lindenbaum, D., & Bacastow, T. M. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. https://arxiv.org/abs/1807.01232
