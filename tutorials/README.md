# Canopy Tutorials

Narrative, step-by-step walkthroughs explaining how Canopy is built, the
engineering trade-offs behind each stage, and real outputs from SpaceNet 2
runs. Each tutorial is self-contained (with relative image links and Mermaid
diagrams) so it can also be published directly on an external website.

| Tutorial | Covers |
| --- | --- |
| [01 · SpaceNet 2 Data Preparation, Modal GPU Training, and Dagster Orchestration](01-spacenet2-data-and-modal-workflows.md) | Rasterizing building footprints, 1 km density-stratified spatial splits, the Modal A10 U-Net baseline (Val IoU 0.5099 / Test IoU 0.4744), host resource guards, and Dagster + async Modal remote data preparation. |

For concise CLI/API reference manuals, see [the project manual](../docs/CONTENTS.md).
