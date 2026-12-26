<div align="center">

<h1>CLAP</h1>

<em>Contrastive Latent-Space Prompt Optimization for End-to-End Autonomous Driving</em>

<p>
<a href="https://www.python.org/"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue"></a>
<a href="https://github.com/autonomousvision/navsim"><img alt="Benchmark: NAVSIM" src="https://img.shields.io/badge/benchmark-NAVSIM-1f6feb"></a>
<img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1f6feb">
<a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green"></a>
<!-- TODO: arXiv badge, e.g.
<a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="arXiv XXXX.XXXXX" src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b"></a>
-->
</p>

<p>
Ruiyang Zhu<sup>1</sup>, Yuehan He<sup>1</sup>, Boyuan Zheng<sup>1</sup>, Zesen Zhao<sup>1</sup>, Ahmad Chalhoub<sup>1</sup>, Qingzhao Zhang<sup>2</sup>, Z. Morley Mao<sup>1</sup><br>
<sup>1</sup>University of Michigan &nbsp;·&nbsp; <sup>2</sup>University of Arizona
</p>

</div>

CLAP adapts a frozen vision-language-action (VLA) driving model to one road segment, a *roadblock*, by learning soft prompts from that roadblock's driving logs. A contrastive stage finds the direction that separates the roadblock's challenging frames from its normal ones. A regularized stage then optimizes a planning prompt along that direction while keeping normal-frame representations in place. No model weight is changed.

This repository contains the ReCogDrive results of the paper (AAAI 2027) and runs CLAP on DriveVLA-W0. It contains the CLAP code, the paper's per-roadblock labels and splits, the trained prompts, reference numbers for every roadblock, and the scripts for the paper's figures. 

## CLAP at a Glance

<div align="center">
<img src="assets/qualitative.png" width="100%" alt="Planned trajectories before and after CLAP on a construction zone (Alpamayo-R1.5) and a stop sign (ReCogDrive)">
<br>
<b>On 42 NAVSIM roadblocks, CLAP lowers ReCogDrive's ADE@4s on challenging frames from 2.334 m to 1.659 m (−29%), against 2.040 m for an unconstrained soft prompt of the same length, and on normal frames from 1.133 m to 1.033 m.</b>
</div>

<br>

The figure is Fig. 6 of the paper, a construction zone (Alpamayo-R1.5) and a stop sign (ReCogDrive): before CLAP in red, after CLAP in blue, ground truth in green.

## How It Works

<div align="center">
<img src="assets/overview.png" width="100%" alt="CLAP overview: vehicles upload long-tail traces, the cloud optimizes a per-roadblock prompt pair, vehicles retrieve and apply it">
</div>

- **Per-roadblock adaptation.** Hidden states of frames from one roadblock cluster tightly, so each roadblock gets its own prompts, trained on its trainval frames and evaluated on its held-out test frames.
- **Stage 1: contrastive Prompt A.** Prompt A is trained with a supervised contrastive loss so that hard and normal frames separate in the LLM's input representation. The top singular vector of the hard-minus-normal representations gives the hard-scene direction d\*.
- **Stage 2: regularized Prompt B.** With Prompt A frozen, Prompt B minimizes `L_plan + λ1·L_dir + λ2·L_reg`: planning loss on hard frames, a push of hard-frame representations along d\*, and a penalty on moving normal-frame representations.
- **Soft prompt baseline.** An unconstrained soft-prompt suffix of the same length (m + n tokens), trained with the planning loss only.

The two stages are in [`clap/stages.py`](clap/stages.py), with the contrastive loss in [`clap/loss.py`](clap/loss.py) and the Stage 2 loss in [`clap/stage2_loss.py`](clap/stage2_loss.py). The package is generated from the research repository, so `clap/` also contains code paths for other backbones and experiments that the scripts here do not use.

## Roadblocks and Labels

| Backbone | Roadblocks | Hard test frames | Normal test frames | Hidden size d |
| --- | ---: | ---: | ---: | ---: |
| ReCogDrive 2B | 42 | 1,664 | 2,146 | 1536 |
| DriveVLA-W0 | 42 | 377 | 6,607 | 4096 |

`labels/<rb>.json` fixes everything a ReCogDrive run is trained and evaluated on:

- `tv_ordered`, `hard_tokens`, `normal_tokens`: the training frames (up to 3 routes and 50 frames of the roadblock's trainval split) and their hard / normal labels.
- `test_ordered`, `test_hard_tokens`: the held-out test frames and their labels.
- `ade_scores`, `test_ade_scores`: base ReCogDrive ADE per frame.

Train and test frames come from different NAVSIM splits (`trainval` and `test`), so a run never trains on a test frame. Training hard frames are runs of consecutive frames with high base ADE (the segment rule is recorded in each file's `label_info`). Test labels are the ones of the paper's evaluation. DriveVLA uses its own labels in `drivevla/labels/` (see [DriveVLA-W0](#drivevla-w0)).

## Requirements

- Python 3.12 and a CUDA GPU with about 40 GB of memory
- NAVSIM (OpenScene v1.1) `trainval` and `test` splits plus `nuplan-maps-v1.0`, following the [NAVSIM instructions](https://github.com/autonomousvision/navsim)
- ReCogDrive 2B from [Hugging Face](https://huggingface.co/owl10/ReCogDrive): the VLM directory `ReCogDrive_VLM_2B` and the diffusion planner `Diffusion_Planner_For_2B.ckpt`
- For the DriveVLA-W0 results: a DriveVLA-W0 checkout with its weights (see [DriveVLA-W0](#drivevla-w0))

The dataset is expected in this layout:

```
$OPENSCENE_DATA_ROOT/
├── maps/                      nuplan-maps-v1.0
├── navsim_logs/{trainval,test}/
└── sensor_blobs/{trainval,test}/
```

## Installation

```bash
conda create -n clap python=3.12 -y && conda activate clap
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit/@ce3c323af01c0d7ec5672f7832ef53f9c679aab0"

export OPENSCENE_DATA_ROOT=/path/to/navsim/dataset
export VLM_PATH=/path/to/ReCogDrive_VLM_2B
export CKPT=/path/to/Diffusion_Planner_For_2B.ckpt
```

PyTorch is installed first from the CUDA wheel index, because its build must match the local CUDA driver. The NAVSIM devkit with the ReCogDrive agent is vendored in `navsim/`.

## Usage

### Evaluate the Paper's Prompts

```bash
bash eval_prompts.sh all               # all 42 roadblocks → results_prompts/<timestamp>/<rb>/result.json
bash eval_prompts.sh 19316 50413       # selected roadblocks
python aggregate.py results_prompts --reference reference/eval_prompts_42rb.csv
```

`prompts/<rb>.pt` holds the prompts trained for the paper: `prompt_a` [m, d], `prompt_b` [n, d] and the soft prompt baseline `suffix` [m + n, d]. Evaluation takes about 30 s per roadblock and needs no training. The planner's sampling noise is reseeded (`SEED`, default 2048) before each prompt of each roadblock, so reruns give identical numbers.

### Train from Scratch

```bash
bash run_clap.sh 14541                     # one roadblock: 0.5-6 h on one H200 (median 2 h)
bash run_clap.sh 14541 19086 50149         # several roadblocks, one after another
bash run_clap.sh all                       # all 42 roadblocks
bash run_clap.sh 14541 -- --s2-epochs 5    # flags after "--" override the recipe
python aggregate.py results --reference reference/clap_recogdrive_42rb.csv
```

`OUTPUT_DIR` (default `./results`), `SEED` (default 2048) and `PYTHON_BIN` can be set in the environment. Roadblocks are independent, so the 42 can be split across GPUs by running several `run_clap.sh` processes with different `CUDA_VISIBLE_DEVICES`. The recipe:

| | Setting |
| --- | --- |
| Stage 1 | Prompt A 50 tokens, 50 epochs, lr 1e-3, τ 0.07, representation at LLM layer 0 |
| Stage 2 | Prompt B 50 tokens, 100 epochs, lr 1e-3, λ1 = λ2 = 0.1; gradient averaged over all samples; Prompt B from the last epoch |
| Soft Prompt baseline | m + n tokens, planning loss on the same training frames |
| Seed | 2048 |

Seven roadblocks used shorter prompts in the paper (Prompt A 10 and Prompt B 10 or 20), listed in `configs/prompt_lengths.json`; `run_clap.sh` uses those lengths. Each roadblock writes `results/<timestamp>/<rb>/`:

| File | Contents |
| --- | --- |
| `result.json` | Per test frame: label and base / CLAP / suffix ADE; hard / normal / all means |
| `auto_label.json` | The train split and labels used |
| `stage1/` | Prompt A checkpoints, d\*, Stage 1 summary and t-SNE plots |
| `stage2/` | Prompt B checkpoints and loss curves |
| `clap_best_suffix.pt`, `baseline_best_suffix.pt` | The evaluated CLAP prompt [A; B] and the soft prompt baseline |

### DriveVLA-W0

```bash
git clone https://github.com/BraveGroup/DriveVLA-W0 && cd DriveVLA-W0 && git checkout a55766c
mkdir pretrained_models && bash scripts/misc/download_emu3_pretrain.sh   # Emu3-Stage1, Emu3-VisionTokenizer
huggingface-cli download liyingyan/DriveVLA-W0 --include "Emu3_Flow_Matching_Action_Expert_PDMS_87.2/*" --local-dir hf_drivevla
export DRIVEVLA_ROOT=$PWD    # expects hf_drivevla/Emu3_Flow_Matching_Action_Expert_PDMS_87.2 and pretrained_models/
cd -

bash eval_prompts_drivevla.sh all          # all 42 roadblocks: evaluate the trained prompts in drivevla/prompts/
python aggregate.py results_prompts_drivevla --reference drivevla/reference/drivevla_42rb.csv
bash run_clap_drivevla.sh all              # retrain all 42 roadblocks
python aggregate.py results_drivevla --reference drivevla/reference/drivevla_42rb.csv
```

DriveVLA-W0 (Emu3-Pi0) was fine-tuned on NAVSIM navtrain, which lies inside the `trainval` split CLAP normally trains on. Its median base ADE is 0.20 m on those frames against 0.95 m on test frames, so they carry almost no training signal. Each roadblock's training set is therefore extended with test frames the model has never seen:

- The roadblock's test frames are grouped into *passes*: runs of one log whose frame gaps are at most 20 frames.
- Passes with hard frames are dealt alternately to evaluation and to training, in descending order of hard-frame count, evaluation first. Passes without hard frames stay in evaluation.
- A pass is never split, and a run is never evaluated on a frame it trained on. Only roadblocks with hard frames in at least two passes qualify.

In `drivevla/labels/<rb>.json`, `tv_ext_test_tokens` lists the test frames added to training, and `test_extension` records the passes. All `test_*` fields cover only the evaluation passes. The DriveVLA recipe differs from ReCogDrive's:

| | Setting |
| --- | --- |
| Stage 1 | 1 token or Off |
| Stage 2 | Prompt B 5 tokens, 50 epochs, lr 1e-3; L_dir off; λ2 = 1.0, with L_reg on the planned trajectories of normal frames; gradient clip 1.0, L2 penalty 1e-4 on the prompt; Prompt B from the last epoch |
| Prompt position | After the last visual token, sharing that token's position id, so the tokens after it keep their positions |
| Soft Prompt baseline | 5 tokens, planning loss on the same training frames, same position handling |
| Initialisation | Prompt B: N(0, 0.01²); suffix: N(0, 0.02²) |
| Seed | 2048 |

### Reproduce the Paper Figures

```bash
python figures/scripts/plot_tsne_figures.py OUT_DIR           # Figs. 2 and 5 (numpy + matplotlib)
python figures/scripts/plot_roadblock_motivation.py OUT_DIR   # Fig. 4
python figures/scripts/paper_alpamayo_clap_viz.py \
    --cases figures/data/paper_cases_final2.json \
    --cache-dir figures/data/fig6_traj_cache \
    --output-dir OUT_DIR --grid --grid-cols 2 --no-singles --seed-sweep 4 \
    --data-root "$OPENSCENE_DATA_ROOT" --device cpu             # Fig. 6 → OUT_DIR/grid_1x2.pdf
```

Without `OUT_DIR`, the first two scripts write into `figures/`. Fig. 2 is written as three panels (`locality_tsne_v2.pdf`, `locality_tsne_alpamayo_v2.pdf`, `locality_tsne_drivevla_v2.pdf`) and a shared legend (`locality_tsne_legend.pdf`). Fig. 4 is written as `scope_motivation_avg_v2.pdf` and Fig. 5 as `locality_per_rb_tsne_v2.pdf`.

`figures/data/tsne_coords/<backbone>.json` holds the 2-D t-SNE coordinates of the layer-0 hidden states (`joint` for Fig. 2, `per_rb` for Fig. 5). The Alpamayo-R1.5 and DriveVLA coordinates are t-SNE runs with perplexity 10 and seed 42. The ReCogDrive coordinates were recovered from the vector graphics of the paper's submitted version, because the hidden-state cache behind them was not kept. The Fig. 4 values are written in its script. Fig. 6 needs the NAVSIM data for the map and camera images, but reads the planned trajectories from `figures/data/fig6_traj_cache/`, so it needs no GPU or model weights.


### Reproducibility Notes

- **Sampling noise.** ReCogDrive's diffusion planner samples noise at every forward pass, so the ADE of the same frame and prompt varies between evaluations (per-frame swings of up to ~1 m across seeds). Compare methods within one run and look at per-roadblock win counts, not single roadblocks.
- **Base ADE.** `test_ade_scores` were computed once with the released checkpoints and are reused by every run, so base numbers are identical across runs and match the paper's Table 1.

## Citation

```bibtex
@inproceedings{zhu2027clap,
  title={CLAP: Contrastive Latent-Space Prompt Optimization for End-to-End Autonomous Driving},
  author={Zhu, Ruiyang and He, Yuehan and Zheng, Boyuan and Zhao, Zesen and Chalhoub, Ahmad and Zhang, Qingzhao and Mao, Zhuoqing},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

This code is released under the [Apache License 2.0](LICENSE). The vendored NAVSIM devkit in `navsim/` is also under the Apache License 2.0, and the font in `figures/fonts/` is under the GUST Font License.