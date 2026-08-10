# Created cut-in trajectory replay report v1

Date: 2026-08-07  
Status: reviewer-driven diagnostic audit; not a new confirmatory cohort

## Question

Do the intervention-created cut-in collisions arise from a reproducible
within-simulator timing mechanism, or are they artifacts of event extraction?

## Integrity gate

The three implicated exogenous scenarios were replayed at both controller decision
steps under baseline and all three TTC arms (24 replays). Trace capture was
implemented as an observational hook. A regression test confirms that enabling
the hook does not change the returned event. Every replayed event matched its
frozen counterpart exactly, including collision occurrence and timing.

## Evidence

The 15 arm-level created events reduce to five unique scenario-step comparisons
because all three TTC thresholds coincide within each affected cell. At the
intervention collision time:

- braking shifted the ego vehicle 3.75--7.40 m rearward relative to baseline;
- the prescribed challenger lateral position was identical between arms;
- the challenger was 4.64--6.79 m behind the baseline ego vehicle;
- under intervention, relative longitudinal displacement was -0.89 to +0.61 m;
- pre-contact center distance was 2.16--2.45 m under intervention versus
  5.17--7.10 m in the matched baseline state.

The replays therefore support a specific within-simulator mechanism: braking
changes longitudinal timing and moves the ego vehicle into the challenger's
lateral merge window.

## Boundary

This audit does not validate the simulator contact boundary, vehicle
deformation, behavioral realism, population frequency, or road
transportability. It does not add event rows or alter the frozen confirmatory
labels, estimates, intervals, or multiplicity family.

## Artifacts

- `created-cut-in-trajectory-replay-v1.json`: replay provenance, exact-match
  gate, summaries, and matched-time comparisons.
- `created-cut-in-trajectory-traces-v1.csv`: step-level trajectories.
- `figures/manuscript/FS1-created-cut-in-trajectory-replay.pdf`: vector figure.
