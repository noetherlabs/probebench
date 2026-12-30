<p align="center">
  <a href="https://github.com/noetherlabs/probebench/blob/main/docs/optical-model.md">
    <img src="https://raw.githubusercontent.com/noetherlabs/.github/4808528fb982fb54c6d24ea83d836aeebc90ae23/assets/probebench.png" alt="ProbeBench" width="100%">
  </a>
</p>

<p align="center"><strong>Which optical measurement should you take next?</strong></p>

<p align="center">
  <a href="#start-with-the-data">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/optical-model.md">Optical&nbsp;model</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="docs/agent-protocol.md">Agent&nbsp;interface</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/noetherlabs/probebench">Dataset</a> &nbsp;·&nbsp;
  <a href="#contribute">Contribute</a>
</p>

<p align="center">
  <a href="https://github.com/noetherlabs/probebench/actions/workflows/validate.yml"><img src="https://img.shields.io/github/actions/workflow/status/noetherlabs/probebench/validate.yml?branch=main&amp;label=tests" alt="ProbeBench test status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-555b86" alt="Code license, Apache 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25613535"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25613535-555b86" alt="DOI 10.5281/zenodo.25613535"></a>
</p>

**ProbeBench** is a simulator for optical calibration under a photon budget. Each exposure costs photons. A controller decides how to change the optics, which image to take next and when to submit a correction.

## Two images, opposite corrections

A star can look equally blurred on either side of focus. With a symmetric pupil, equal amounts of positive and negative defocus produce identical noiseless images. The two cases need opposite corrections. How can the controller tell them apart?

Apply a known amount of defocus and take a second exposure. In the example below, one image sharpens while the other blurs. The third exposure shows the result of the controller’s correction.

![Simulated images of opposite defocus before a probe, after the probe and after correction](results/development-20261014/ambiguity.png)

[Inspect all 16 episodes](results/development-20261014/report.md) · [Read the measurement protocol](docs/sequential-calibration.md)

## Start with the data

Can a good correction make the image worse along the way? Check the 16 saved episodes with Python 3.11 or 3.12. The script uses the standard library and reads one local JSON file.

```bash
git clone https://github.com/noetherlabs/probebench.git
cd probebench
python3 scripts/compare_probes.py
```

Each policy gets three exposures and 600,000 expected photons. Compare two rows for phase diversity.

| Starting point | Final error | Peak increase during probing |
| --- | ---: | ---: |
| +45 nm defocus | 0.285 nm | 0 nm |
| −45 nm defocus | 0.427 nm | 80 nm |

Both finish below 0.5 nm. Only the second pays an 80 nm penalty on the way. If the instrument has to keep collecting light while it calibrates, that difference matters. The [script](scripts/compare_probes.py) prints both measures for every policy in the [saved summary](results/development-20261014/summary.json).

## Run

From the checkout above, use [uv](https://docs.astral.sh/uv/) on Linux or macOS to verify the saved experiment. The [temporary Pillow security fix](SECURITY.md#maintained-dependencies-and-acquisition-snapshots) builds from source and needs a C compiler, Python headers, zlib and libjpeg.

```bash
uv sync --locked --extra dev
uv run --locked python -m probebench.run --verify results/development-20261014
```

Run the experiment in a new output directory and verify its records.

```bash
uv run --locked python -m probebench.run --output work/ambiguity
uv run --locked python -m probebench.run --verify work/ambiguity
uv run --locked python -m pytest -q
```

Each run records its source, configuration, exposures, phase commands, solver diagnostics and final correction. See [reproducibility](docs/reproducibility.md) and [artifact formats](docs/artifact-formats.md) for replay and verification.

Use the maintained root environment above. Historical acquisition locks retain vulnerable dependency versions. See [dependency support](SECURITY.md#maintained-dependencies-and-acquisition-snapshots).

## When does adaptive probing help?

We compared two measurement schedules with the same budget of seven exposures and 14,000 expected photons per episode. One used fixed phase diversity. The other chose probes from earlier measurements. We then varied the actual optical response to each command.

| Command response | Fixed error | Adaptive error |
| --- | ---: | ---: |
| 10% weaker | 4.993 nm | **3.442 nm** |
| As calibrated | **1.687 nm** | 1.920 nm |
| 10% stronger | 5.078 nm | **3.497 nm** |

The table shows mean residual wavefront error from [288 simulated episodes using 24 independent base wavefronts](docs/scalar-command-response-results.md). Lower is better. Fixed diversity still performed better in the 10–25 nm group at all three gains. The benefit of adapting came from cases with larger initial errors.

In a [separate tuning study](docs/parameter-selection-results.md), fixed 80 nm diversity achieved 1.119 nm aggregate residual error versus 1.347 nm for the adaptive schedule. Both studies use simulated data. [Reserved held-out evaluation is pending](docs/reserved-comparison.md).

## Experiments

The simulator models six low-order aberration modes with monochromatic Fourier propagation and Poisson–Gaussian detector noise.

| Study | Evidence |
| --- | --- |
| [Optical ambiguity](results/development-20261014/report.md) | 16 episodes, four acquisition policies |
| [Noise qualification](results/noise-qualification-20261014/report.md) | 24 acquisitions, 48 estimates |
| [Sequential calibration](docs/sequential-calibration-results.md) | 192 episodes, 1,632 exposures |
| [Measurement schedules](docs/measurement-schedule-results.md) | 192 episodes, 624 exposures |
| [Classical parameter selection](docs/parameter-selection-results.md) | 4,032 episodes, 30,912 exposures |
| [Command calibration mismatch](docs/scalar-command-response-results.md) | 288 episodes, 2,016 exposures with paired gain-response curves |

## Data

[Download the two configurations on Hugging Face](https://huggingface.co/datasets/noetherlabs/probebench). Both include original images, signed detector arrays and complete episode records.

- [Classical selection](docs/artifact-formats.md#classical-selection-hub-dataset) includes 30,912 exposures in `default/public_tuning`.
- [Command-response mismatch](docs/scalar-command-response-export.md#stream-published-exposures) includes 2,016 exposures in `scalar_command_response_v1/development`, with nominal commands separated from evaluator-only physical labels.

## Cite

Cite this repository with [CITATION.cff](CITATION.cff), or choose **Cite this repository** on GitHub. The [ProbeBench page](https://www.noether.one/research/probebench) gives an interactive version of the experiment. ProbeBench is part of the adaptive optics research at [Noether Labs](https://www.noether.one).

## Contribute

- **Data analysis** · Add a budget column to the [comparison script](scripts/compare_probes.py). Test that all 16 episodes stay in the table when the input order changes.
- **Optics** · Add an independent numerical check to [the optics tests](tests/test_optics.py). For example, compare two opposite defocus values at a second wavelength. State which pupil assumptions the check needs.
- **Controller design** · Propose a probe schedule using the [agent protocol](docs/agent-protocol.md). Compare against a fixed schedule at equal photon cost and report the peak penalty alongside final error.

[Contributor guide](CONTRIBUTING.md) · [Discuss an experiment](https://github.com/noetherlabs/probebench/issues/new/choose) · [Security](SECURITY.md)

Use the published development cases. Keep reserved cases out of tuning and leave completed result directories unchanged.

---

<p align="center">
  <a href="https://www.noether.one">Website</a> ·
  <a href="https://github.com/noetherlabs">GitHub</a> ·
  <a href="https://huggingface.co/datasets/noetherlabs/probebench">Hugging Face</a> ·
  <a href="https://x.com/n01labs">X</a> ·
  <a href="https://github.com/noetherlabs/probebench/issues">Issues</a>
</p>
<p align="center"><sub><a href="LICENSE">Apache 2.0</a> for code · <a href="NOTICE">Attribution</a> · Noether Labs, Bengaluru</sub></p>
