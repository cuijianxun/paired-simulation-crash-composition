# Paired simulation of crash composition under automated-driving interventions

This repository accompanies the manuscript *When prevention changes which simulated crashes remain: A principal-stratum reporting framework for automated-driving safety*.

The study evaluates how collision-prevention interventions change both collision incidence and the composition of residual collisions. For each paired scenario, baseline and intervention outcomes define four collision strata: always collision, prevented collision, intervention-created collision, and never collision. Collision-conditional changes are then separated into residual-case selection, always-collision mitigation, and created-event mixing.

## Repository contents

- `src/aap_safety_sim/`: simulation, collision reconstruction, injury-risk mapping, and principal-stratum analysis code.
- `scripts/`: analysis, sensitivity, external-data replay, plotting, and data-retrieval entry points.
- `results/confirmatory/`: eight paired simulation event tables and the derived analysis results used in the manuscript.
- `results/external-data/`: derived US Highway 101 replay results; source trajectories are not redistributed.
- `paper/`: supplementary data tables and publication figures.
- `data-access/`: source-data citation, retrieval instructions, and expected file integrity information.
- `tests/`: automated tests for pairing, decomposition, event reconstruction, injury mappings, replay logic, and figure generation.
- `MANIFEST.sha256`: SHA-256 checksums for every released file.

## Environment

The analysis uses Python 3.11. The exact Python dependency resolution is recorded in `uv.lock`.

```powershell
uv sync --frozen
uv run pytest -q
uv run ruff check src scripts tests
```

The default suite validates the released analysis and data-processing logic.
Set `RUN_METADRIVE_TESTS=1` to include the simulator integration test in an
environment configured for MetaDrive rendering.

## Reproduce the simulation analyses

The eight event tables in `results/confirmatory/` contain 300 paired scenarios for each mechanism and controller-step combination. The analysis scripts write derived results to paths supplied by their command-line options; run `--help` on an entry point for its parameters.

Typical entry points are:

```powershell
uv run python scripts/analyze_crossing_confirmatory.py --help
uv run python scripts/analyze_rear_end_confirmatory.py --help
uv run python scripts/analyze_cut_in_v2_confirmatory.py --help
uv run python scripts/synthesize_confirmatory_mechanisms.py --help
uv run python scripts/plot_manuscript_figures.py --help
```

The published numerical tables are provided in `paper/*.csv`. Random-number sequences are fixed in the analysis code so that bootstrap estimates can be reproduced from the released event tables.

## External-data replay

The source Federal Highway Administration Next Generation Simulation (NGSIM) trajectories are available from the official dataset record: <https://doi.org/10.21949/1504477>. They are not included in this repository.

Retrieval instructions and the expected SHA-256 value are given in [`data-access/README.md`](data-access/README.md). After obtaining the source file, use `scripts/analyze_ngsim_external_validation.py` to reproduce the derived rear-end replay. The replay is a mechanism check using observed exposure states and leader trajectories; it is not a complete validation of the simulation scenarios or of clinical injury outcomes.

## Outcome interpretation

The Maximum Abbreviated Injury Scale score of 3 or greater (MAIS3+) quantities are model-derived risk proxies mapped from reconstructed collision kinematics. They are not observed clinical injuries. The simulated scenario distributions deliberately emphasize safety-critical conflicts and are not weighted to represent public-road exposure.

## Citation

Citation metadata are provided in `CITATION.cff`. Please cite both the manuscript and the official NGSIM dataset when using the external-data component.

## Rights

Copyright (c) 2026 Jianxun Cui. The current package is supplied for transparent review and reproducibility. See `LICENSE` before reuse or redistribution.
