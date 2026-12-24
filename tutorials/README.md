# Canopy Tutorials

Narrative, step-by-step walkthroughs explaining how Canopy is built, the
engineering trade-offs behind each stage, and real outputs from SpaceNet 2
runs. Each tutorial is self-contained (with relative image links and Mermaid
diagrams) so it can also be published directly on an external website.

| Tutorial | Covers |
| --- | --- |
| [01 · End-to-End Rooftop Segmentation: Data Prep, Modal GPU Training, and Local Inference](01-end-to-end-rooftop-segmentation.md) | Rasterizing building footprints, 1 km density-stratified spatial splits, the Modal A10 U-Net baseline (Val IoU 0.5099 / Test IoU 0.4744), the `canopy-workflow` CLI + detached Modal pipelines, and offline tiled GeoTIFF inference (`safetensors` bundles → georeferenced masks & GeoJSON footprints). |

For concise CLI/API reference manuals, see [the project manual](../docs/CONTENTS.md).
