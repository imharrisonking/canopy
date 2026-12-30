# Canopy project manual

Canopy starts with building footprint segmentation from satellite imagery and uses those footprints to estimate indicative solar PV potential. The manual covers what each part means, how the parts connect, and what makes a result trustworthy.

## Layer 1: Project-wide guides

| Page | Read it to understand |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | How the planned local and AWS workflow connects preparation, training, evaluation, model releases and inference. Includes the Mermaid diagram and milestone links. |
| [Cloud training](CLOUD_TRAINING.md) | Modal preparation, launch, persistence, and recorded baseline results. |
| [Workflows](WORKFLOWS.md) | `canopy-workflow` CLI, composed compute backends, detached Modal pipelines, and manual held-out test evaluation. |
| [Training and evaluation](TRAINING.md) | Train/validation/test responsibilities, metric definitions, example curves, and prediction previews. |
| [Model comparison](MODEL_COMPARISON.md) | Controlled six-architecture Paris comparison (Plain U-Net, EfficientNet-B0, ResNet-34, ConvNeXt-Tiny, Swin-V2-Tiny, SegFormer-B0), validation threshold tuning, latency/memory cost, failure grids, and #13 distribution recommendation. |
| [Boundary targets](BOUNDARY_TARGETS.md) | Controlled #7 Paris experiment testing polygon-derived boundary/contact targets and seed-and-grow separation against binary connected components (instance F1@0.50, merge/split errors, clipping policy, and paired visualisations). |
| [Model card](MODEL_CARD.md) | Published 4-AOI `ConvNeXt-Tiny U-Net` release bundle (`v0.7.0`): versioned inference settings, provenance, held-out per-city metrics, failure modes, compatibility, and licensing/attribution. |
| [Single-GPU benchmarking](BENCHMARKING.md) | Profiling methodology, measurement conventions for #12, bottleneck evidence, and Modal A10 optimisation results. |
| [Local inference](INFERENCE.md) | Tiled GeoTIFF inference, artifact adapters (`safetensors` bundles and training runs), CRS/nodata conventions, and QGIS inspection. |
| [Testing](TESTING.md) | What constitutes evidence for geographic alignment, model quality, and PV screening. |
| [Development](DEVELOPMENT.md) | Where changes belong and how to keep code, notebooks, results, and the manual in sync. |

## Layer 2: Core domains

| Page | Read it to understand |
| --- | --- |
| [Domain language](core/CONTEXT.md) | The terms used across the code, notes, and results. |
| [Building footprints](core/FOOTPRINTS.md) | How imagery and annotations become masks, masks become polygons, and errors carry downstream. |
| [Solar PV screening](core/SOLAR_PV.md) | How footprint area becomes an estimate of capacity and generation, and where assumptions matter. |

## Layer 3: Guides next to the work

- [Notebook README](../notebooks/README.md): guidance for future SpaceNet and solar-result inspection notebooks.
- [Notebook AGENTS.md](../notebooks/AGENTS.md): working rules specific to that directory.
- [Experiments README](../configs/experiments/README.md): how to create and validate experiment TOML files.
- [Workflows README](../src/workflows/README.md): lightweight workflow package layout and `canopy-workflow` quick-start entry points.
- [Tutorials](../tutorials/README.md): narrative, website-ready walkthroughs with Mermaid diagrams and verified run figures.
- [Root README](../README.md) and [root AGENTS.md](../AGENTS.md): runnable commands and repository-wide conventions.

Add a new page when a topic has decisions or rules worth recording. A new directory is useful when several pages share a subject.
