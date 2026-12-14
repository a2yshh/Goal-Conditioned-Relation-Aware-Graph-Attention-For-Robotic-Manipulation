# Goal-Conditioned Relation-Aware Graph Attention for Robotic Manipulation

This project proposes a goal-conditioned, relation-aware Graph Transformer that trains a Graph Transformer on the active manipulation objective to predict robot actions and study whether Transformer attention can be redistributed across objects in a scene conditioned on the manipulation objective. It uses demonstrations from nine tasks in [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO), ranging from opening a cabinet drawer to placing objects on a stove or rack. The notebooks cover scene-graph extraction, imitation learning, attention visualization, and one-step simulator diagnostics.

## 3D demonstrations

Each preview loops through four seconds of existing footage. Click it to open the short MP4.

| Bowl onto stove · side by side | Wine bottle onto rack · side by side |
| --- | --- |
| [![Bowl onto stove replay and goal-conditioned attention](demos/clips/bowl_on_stove_comparison.gif)](demos/clips/bowl_on_stove_comparison.mp4) | [![Wine bottle onto rack replay and goal-conditioned attention](demos/clips/wine_bottle_on_rack_comparison.gif)](demos/clips/wine_bottle_on_rack_comparison.mp4) |
| [Full bowl-on-stove comparison](demos/comparison/put_the_bowl_on_the_stove_side_by_side.mp4) | [Full wine-bottle-on-rack comparison](demos/comparison/put_the_wine_bottle_on_the_rack_side_by_side.mp4) |

[![Stove task with the 3D attention overlay](demos/clips/stove_attention.gif)](demos/clips/stove_attention.mp4)

[Full stove attention overlay](demos/attention/turn_on_the_stove_demo_0_goal_attention.mp4) · [Full stove side-by-side comparison](demos/comparison/turn_on_the_stove_side_by_side.mp4) · [All nine comparisons](demos/comparison/)

The comparison videos pair a normal MuJoCo replay on the left with a replay annotated by the goal-conditioned model on the right. The saved timing log records a matching goal and demonstration filename for bowl-on-stove. The other eight comparisons are matched by goal only and can show different expert trajectories. Both panels visualize recorded simulator states. The one-step intervention is a separate experiment. [Saved timing log](results/normal_vs_goal_attention_video_times.csv)

## Method and architecture

1. **Extract scene graphs.** Reconstruct MuJoCo states from HDF5 demonstrations using the LIBERO task definitions. The graph generator records robot and object state and derives geometric relations such as proximity, support, and containment.
2. **Build graph tensors.** Encode each timestep as a nine-node graph with 24 features per node and 13 features per edge. Use the corresponding expert action as a seven-dimensional target. The split code groups entire demonstrations within each goal and targets a 70/15/15 train, validation, and test split.
3. **Condition attention on the task.** The model encodes nodes at width 64 and embeds the nine goal IDs in 16 dimensions. Three transformer layers use four attention heads each. Learned relation and goal-dependent edge biases modify the query–key logits. Mean pooling across nodes feeds the seven-value action head.
4. **Fit and evaluate.** Standardize node features using training data, optimize action MSE, and select the checkpoint with the lowest validation MSE. The training run uses AdamW, a learning rate of 0.001, batch size 128, and 30 epochs. A relation-aware baseline without a goal embedding is included in the tensor notebook.

## Recorded results

| Metric | Goal-conditioned transformer |
| --- | ---: |
| Training / validation / test graphs | 37,677 / 7,467 / 8,376 |
| Trainable parameters | 112,243 |
| Best validation MSE | 0.023495 |
| Test MSE | 0.026858 |
| Test MAE | 0.080120 |

These values come from the saved [Kaggle training notebook](notebooks/04_train_goal_conditioned_transformer.ipynb), which ran on a Tesla T4. The saved [baseline run](notebooks/03_prepare_graph_tensors_and_train_baseline.ipynb) was interrupted before final test evaluation.

The [saved one-step diagnostic](results/all_goals_closed_loop_one_step.csv) records movement after a single predicted action for two goals, alignment failures for six, and a missing trajectory for one. Movement here means the simulator state changed after applying the predicted action. The diagnostic does not measure task completion. The [per-frame stove attention trace](results/turn_on_the_stove_demo_0_attention.csv) records the original attention scores and inference timings. The later corrected batch cell in the [attention notebook](notebooks/06_analyze_attention_and_control.ipynb) stopped at its checkpoint-loading precondition in the saved session.

## Reproduce the experiments

### Set up Python

From the repository root, create a Python 3.12 environment. If you want GPU training, install the PyTorch build for your platform and CUDA runtime before installing the remaining dependencies. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` from the repository root. Run the first setup cell in each notebook from a kernel started in the repository root or in `notebooks/`.

### Install the simulator if generating graphs or videos

Training from prepared tensors and basic HDF5 inspection use the core requirements. Scene-graph extraction, simulator replay, and one-step control also require the LIBERO checkout, MuJoCo, and a working offscreen renderer. Use a terminal for the first LIBERO import so you can initialize its path configuration when prompted.

```bash
python -m pip install -r requirements-simulator.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e third_party/LIBERO
python -c "from libero.libero.envs import OffScreenRenderEnv"
```

The notebooks default to GLFW when `MUJOCO_GL` is unset. On a headless Linux host, use a working EGL or OSMesa setup and export the corresponding backend before starting Jupyter. On native Windows, robosuite 1.4.1 expects `mujoco.dll` beside its `utils/binding_utils.py` and may default to EGL. The original Windows environment used the DLL from the installed MuJoCo package and disabled `MUJOCO_GPU_RENDERING` in robosuite. A Linux environment with a working offscreen renderer avoids that platform-specific setup. [LIBERO setup](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [robosuite renderer initialization](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/robosuite/utils/binding_utils.py)

### Use the notebook workflow

| Notebook | Input and purpose |
| --- | --- |
| [01 · Inspect LIBERO](notebooks/01_inspect_libero.ipynb) | Opens the bowl-on-cabinet HDF5, inspects observations and actions, and exports sample frames and CSVs under `outputs/inspection/`. |
| [02 · Generate scene graphs](notebooks/02_generate_scene_graphs.ipynb) | Run **Final generator** once per target task with the corresponding LIBERO-Goal HDF5. Writes JSON under `outputs/scene_graphs/`. The later cells contain earlier extraction experiments. |
| [03 · Prepare tensors and train the baseline](notebooks/03_prepare_graph_tensors_and_train_baseline.ipynb) | Reads the scene-graph JSONs, tensorizes them with PyTorch Geometric, applies the recorded goal mapping, and creates demo-level splits under `outputs/graph_splits/`. The final sections train the baseline and inspect action targets. |
| [04 · Train the goal-conditioned transformer](notebooks/04_train_goal_conditioned_transformer.ipynb) | Reads `libero_train.pt`, `libero_val.pt`, and `libero_test.pt`. Trains and evaluates the model and saves a checkpoint and normalization statistics under `outputs/checkpoints/`. |
| [05 · Render 3D demos](notebooks/05_render_3d_demos.ipynb) | Renders expert replay from HDF5. For overlays, load a goal-conditioned checkpoint and provide the graph test split and raw demonstrations. For comparisons, render or supply the normal videos in `outputs/videos/` and run the comparison section after rendering the overlays. |
| [06 · Analyze attention and one-step control](notebooks/06_analyze_attention_and_control.ipynb) | Loads the same checkpoint and uses the test graphs and matching HDF5 trajectories to render attention or run the one-step simulator diagnostics. Run the sections that match your available inputs. |

**Train from the saved splits.** Put the three original split files under `data/graph_splits/` or set `GOALCONDATT_GRAPH_DIR` to the folder containing them. Start at notebook 04. Load only trusted PyTorch artifacts because the notebooks deserialize PyTorch Geometric objects.

**Rebuild from LIBERO.** From the LIBERO checkout, run `python benchmark_scripts/download_libero_datasets.py --datasets libero_goal --use-huggingface`. Point `GOALCONDATT_RAW_DIR` to the resulting `libero_goal` directory. Generate JSON for the nine goals listed in [the tensor notebook](notebooks/03_prepare_graph_tensors_and_train_baseline.ipynb), then point `GOALCONDATT_SCENE_GRAPH_DIR` to `outputs/scene_graphs` before running notebook 03. Set `GOALCONDATT_GRAPH_DIR` to `outputs/graph_splits` before training notebook 04 on regenerated tensors. The original split files are the inputs for reproducing the reported protocol as closely as possible. Regeneration depends on the raw demonstration version and the scene-graph extraction run.

**Run on Kaggle.** Attach the three trusted graph splits, enable a GPU if available, and install any missing core dependencies. Set `GOALCONDATT_GRAPH_DIR` to your attached dataset directory and `GOALCONDATT_OUTPUT_DIR` to a writable directory. Set those variables and change into your project checkout before running the notebook setup cell. This uses the same notebook code as a local run.

### Configure paths

Set variables before launching Jupyter or before the first setup cell in a fresh kernel. Relative paths resolve from the repository root. Generated files are written under the configured output directory.

| Variable | Default |
| --- | --- |
| `GOALCONDATT_RAW_DIR` | `data/raw` |
| `GOALCONDATT_SCENE_GRAPH_DIR` | `data/scene_graphs` |
| `GOALCONDATT_GRAPH_DIR` | `data/graph_splits` |
| `GOALCONDATT_OUTPUT_DIR` | `outputs` |
| `GOALCONDATT_CHECKPOINT` | `<output directory>/checkpoints/goal_conditioned_graph_transformer.pt` |
| `GOALCONDATT_TASK` | `turn_on_the_stove` for graph extraction and single-demo rendering |
| `GOALCONDATT_DEMO` | `demo_0` for single-demo expert replay |

The reconstructed checkpoint referenced by the historical visualization runs and the stove HDF5 are absent from the local project snapshot. For a new visualization run, use a checkpoint produced by notebook 04, or set `GOALCONDATT_CHECKPOINT` to the original if you have it. Obtain the stove trajectory from the LIBERO-Goal download for stove-specific runs. The original checkpoint is required to reproduce the exact saved attention overlays. The archived input `data/raw/open_the_top_drawer_and_put_the_bowl_inside_demo.hdf5` is truncated and falls outside the nine-goal training set. Use a fresh upstream copy if you need that trajectory.

## Data and artifacts

The publishable project contains the notebooks, selected videos, and experimental CSVs. The local workspace also keeps the original notebooks and full video collection under `archive/`. The CSV copies under `results/` use project-relative paths where the source logs recorded absolute Windows paths. The original CSVs are preserved in the archive.

| Local location | Contents | Size |
| --- | --- | ---: |
| `data/raw/` | Nine raw HDF5 trajectory files | 5.27 GiB |
| `data/scene_graphs/` | Nine scene-graph JSONs, excluding Jupyter checkpoint copies | 673.49 MiB |
| `data/graph_splits/` | Three serialized graph splits | 285.06 MiB |
| `archive/` | Original notebooks, videos, CSVs, and video checkpoint copies | Local only |
| `outputs/` | Regenerated datasets, checkpoints, figures, and video outputs | Local only |

All nine HDF5s exceed GitHub's 100 MiB limit, as do `data/graph_splits/libero_train.pt` (200.94 MiB), `data/scene_graphs/put_the_wine_bottle_on_the_rack_scene_graph.json` (110.83 MiB), and a checkpoint copy of that JSON. The plate-to-stove scene-graph JSON is 96.05 MiB. All raw data, derived datasets, and checkpoints are covered by `.gitignore`. Use the upstream dataset source, separate artifact storage, or Git LFS if publishing these files later. [GitHub file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## Reference

Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS Datasets and Benchmarks, 2023. [Paper](https://arxiv.org/abs/2306.03310) · [Benchmark repository](https://github.com/Lifelong-Robot-Learning/LIBERO)
