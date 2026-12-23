---
name: update-tutorials
description: >-
  Create or update self-contained, website-ready Canopy tutorials under
  tutorials/ using real snapshot previews, Mermaid diagrams, and verified
  commands/metrics. Use when documenting completed project stages, new runs, or
  turning workflow milestones into step-by-step tutorials.
---

# Update Tutorials

Maintain portable, narrative tutorials in `tutorials/` that explain what Canopy
built, why design choices were made, and what real outputs look like. Tutorials
are written so they can be copied directly to an external website later without
breaking links or depending on repo-internal jargon.

## Directory & Asset Conventions

- **Location:** Store tutorials under `tutorials/` (for example
  `tutorials/01-spacenet2-data-and-modal-workflows.md`) and tracked figures under
  `tutorials/images/`.
- **Self-contained links:** Reference tutorial figures with relative Markdown
  paths (for example `![Caption](images/figure.jpg)`), and use standard GitHub
  or website-friendly relative/HTTPS links rather than local-machine paths.
- **Image sizing:** Never commit raw multi-megabyte QA PNGs (for example a full
  50+ MB `label-gallery.png`) into Git. Crop or convert high-resolution PNG
  previews to web-sized JPEGs (`quality=88`, max width `~1800 px`) under
  `tutorials/images/` and inspect them visually before committing.
- **Attribution:** Any figure derived from SpaceNet 2 imagery or annotations
  must carry CC BY-SA 4.0 attribution and cite Van Etten, Lindenbaum & Bacastow
  (2018), `https://arxiv.org/abs/1807.01232`.

## Diagram & Style Rules

1. **Use Mermaid diagrams for flows and architecture:** Explain pipelines,
   asset graphs, split logic, and local-vs-cloud boundaries with Mermaid
   (`flowchart TD` / `flowchart LR`). Use only standard Mermaid syntax and quote
   labels containing parentheses or colons (e.g., `node["Label (Detail)"]`).
   These diagrams serve as clear sources for custom SVG illustrations later.
2. **Narrative over reference tables:** Explain the *problem*, *design
   decision*, and *trade-offs* in clear prose before showing the command or
   results. Keep exhaustive CLI flag references in `README.md` / `docs/`.
3. **Facts only:** Only report snapshot IDs, run IDs, tile counts, timings,
   hardware specs, and IoU/Dice/precision/recall metrics directly observed in
   committed artifacts, `manifest.json`, `metrics.json`, `run.json`, or tool
   output from an actual run. Label smoke/pilot outputs explicitly as such and
   never compare runs across different splits as controlled model benchmarks.

## Workflow When Creating or Updating a Tutorial

1. **Gather verified inputs:**
   - Read the relevant manual pages (`docs/CONTENTS.md`, `docs/WORKFLOWS.md`,
     `docs/CLOUD_TRAINING.md`, `docs/TRAINING.md`) and inspect the target
     `manifest.json`, `run.json`, or `metrics.json`.
   - Select or generate preview figures under `tutorials/images/` and visually
     verify them.
2. **Write or update the tutorial:**
   - Follow numbered filenames (`01-...`, `02-...`) matching natural project
     progression.
   - Include: Context & Motivation → Architecture / Pipeline Diagram (Mermaid)
     → Step-by-step Walkthrough → Observed Outputs & Figures → What's Next /
     Limitations → Data Attribution.
3. **Update navigation & validate:**
   - Update `tutorials/README.md` (index of tutorials) and ensure links in
     `docs/CONTENTS.md` and `README.md` remain accurate.
   - Run repository formatting/lint/test checks before opening a PR.
