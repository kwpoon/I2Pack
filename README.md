# I2Pack

Official repository for **Learning to Pack Objects with Human Intuition: Tree-Based Planning for Generalizable Robotic Packing** (AAAI 2027).

[Project page](https://kwpoon.github.io/I2Pack/) · [Extended paper](https://kwpoon.github.io/I2Pack/AAAI27_HI_Pack%20%2841%29.pdf) · [Dataset](https://drive.google.com/file/d/1iTPi-63smbNX3Aqw7QbGNJOHnUY49utO/view?usp=sharing)

## Overview

I2Pack helps robots pack unfamiliar objects by planning several placements ahead. Gen-Check proposes a packing order and spatial relations, such as which objects can nest inside others. PPN++ scores candidate placements, and a tree search compares alternative sequences to find a compact arrangement.

![I2Pack framework showing Gen-Check, PPN++, and the packing tree](overview.png)

This release includes the I2Pack planner and per-sequence results for I2Pack, baselines, and ablations. You can inspect the [results](results/) without installing the simulator. Baseline implementations are outside the scope of this release.

## Dataset

We use the [processed shapes and annotations](https://drive.google.com/file/d/1iTPi-63smbNX3Aqw7QbGNJOHnUY49utO/view?usp=sharing) from [OPA-Pack](https://github.com/kwpoon/OPA-Pack). I2Pack uses only the category labels from the object annotations.

## Running I2Pack

From the repository root, install the runtime dependencies in a Python environment.

```bash
python -m pip install -r requirements-runtime.txt
```

See [environment_versions.json](environment_versions.json) for the tested versions. GPU runs require a CUDA-enabled build of PyTorch.

**Additional assets are required.** The code package and linked shape dataset alone are insufficient to run the planner. Copy or symlink the following assets into the repository root.

| Path | Contents |
| --- | --- |
| `oop_objects/` | Object meshes, voxel caches, and precomputed packing constraints |
| `hrl_trained_checkpoints/` | Trained PPN++ weights |
| `ravens/` | Simulation assets |
| `vis_rand_colors.npy` | Visualization colors |

See [constraints_index.json](constraints_index.json) for the expected annotation paths. The `--model` option selects precomputed constraints.

### Run one sequence

This example runs the first seen-object sequence on CPU and saves the output separately from the archived results.

```bash
mkdir -p results/new_runs
python i2pack_run.py \
  --split seen --model gpt4o --device cpu \
  --case-start 0 --cases 1 \
  --output results/new_runs/seen_gpt4o_case0.csv
```

Choose `seen` or `unseen` for the object split and `gpt4o` or `gpt6` for the constraints. Use `--device cuda` for GPU evaluation (the default). Add `--dry-run` to preview the command. Use a fresh output path for each run.

To check sequence 0 against the archived results for all four split and model combinations, run the following command with the same assets in place.

```bash
python i2pack_verify.py --device cpu --cases 0
```

## Results

For the camera-ready evaluation, we re-evaluated all methods on the same 200 newly sampled sequences per split, with 25 objects per sequence. This supports paired comparisons and reporting of means and standard deviations.

| Directory | Contents |
| --- | --- |
| [results/full/](results/full/) | I2Pack logs for both splits and both models, plus summary statistics |
| [results/seen/](results/seen/) and [results/unseen/](results/unseen/) | Per-sequence baseline results |
| [results/ablation/](results/ablation/) | Ablation logs and recomputed tables for both splits |

The archived CSVs preserve each method's original column names and metric definitions. Four order-only ablation rows differ from the manuscript values. See [results/ablation/](results/ablation/) for the recorded differences.
