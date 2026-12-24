<h1 align="center">Environment-Free Learning from Agent Trajectories<br>with Bottleneck Upsampling</h1>

<p align="center">
  <b>Shuyao Xu</b><sup>1,2,3</sup>&nbsp;&nbsp;
  <b>Xinyu Zhu</b><sup>1</sup>&nbsp;&nbsp;
  <b>Wei-Lin Chen</b><sup>1</sup>&nbsp;&nbsp;
  <b>Zhepei Wei</b><sup>1</sup>&nbsp;&nbsp;
  <b>Rongcan Pei</b><sup>1</sup>&nbsp;&nbsp;
  <b>Kunjun Li</b><sup>4</sup>&nbsp;&nbsp;
  <b>Tongyan Hu</b><sup>2</sup>&nbsp;&nbsp;
  <b>Bryan Hooi</b><sup>2</sup>&nbsp;&nbsp;
  <b>Yu Meng</b><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;<img src="assets/logos/uva.svg" height="16" alt="">&nbsp;University of Virginia&nbsp;&nbsp;&nbsp;
  <sup>2</sup>&nbsp;<img src="assets/logos/nus.svg" height="16" alt="">&nbsp;National University of Singapore<br>
  <sup>3</sup>&nbsp;<img src="assets/logos/stanford.svg" height="16" alt="">&nbsp;Stanford University&nbsp;&nbsp;&nbsp;
  <sup>4</sup>&nbsp;<img src="assets/logos/berkeley.svg" height="16" alt="">&nbsp;University of California, Berkeley
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.38896"><img src="https://img.shields.io/badge/arXiv-2612.38896-b31b1b" alt="arXiv"></a>
  <a href="https://openreview.net/forum?id=Mw3lXYlgYU"><img src="https://img.shields.io/badge/ICLR-2027-8c1515" alt="ICLR 2027"></a>
  <a href="https://timxsy.com/cdup"><img src="https://img.shields.io/badge/Project-Page-1f6feb" alt="Project page"></a>
  <a href="https://huggingface.co/collections/Tim-Xu/cdup-checkpoints-6acad8e36b97a2fd63b3220a"><img src="https://img.shields.io/badge/Hugging%20Face-Models-ffd21e?logo=huggingface&logoColor=black" alt="Hugging Face models"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="92%" alt="Overview of CDUP">
</p>

## News

- **2026-12**: CDUP is accepted to ICLR 2027. The paper is on [arXiv](https://arxiv.org/abs/2612.38896), and the project page is at [timxsy.com/cdup](https://timxsy.com/cdup).

## Abstract

Language agents are increasingly deployed in complex environments, and every deployment leaves behind trajectories. Rebuilding the environment for post-training, as reinforcement learning requires, is often impractical: it may be proprietary, involve real users, or be too expensive to run again. Environment-free learning, which improves an agent from these trajectories alone, is therefore an important problem. A natural approach is to relabel the trajectories: at every step, a teacher shows what should have been done, and the agent is trained to follow. In context distillation (CD) and on-policy context distillation (OPCD), the teacher is the same model conditioned on experience summarized from the trajectories. We find that this recipe works well on some benchmarks but delivers limited gains on others, and we trace the shortfall to the trajectories. The deployed agent that collected them is weak, so few episodes reach the later stages of a task, and the training data hold few steps from them.

For example, on a shopping task, few episodes reach a product page, so the trained agent does not learn what to do there, such as choosing options and placing the order. We call the first stage that few episodes reach the *bottleneck*. We propose **CDUP** (Context Distillation with bottleneck UPsampling), a simple and effective recipe that has an LM agent segment the trajectories into task stages, locates the bottleneck from the share of episodes reaching each stage, and upsamples the steps from it onward at a fixed ratio. On WebShop, CDUP improves success over CD by 16.4 percentage points with Llama-3.2-3B and 3.1 with Qwen2.5-3B, and on ScienceWorld by 16.9 and 9.9. Bottleneck upsampling also raises WebShop success under OPCD and with an external expert teacher.

## Results

The in-context teacher keeps the experience in its prompt at every step, which makes inference expensive, so it is shown only for reference. All other methods internalize the experience into the model weights and act from the ordinary prompt. CDUP adds bottleneck upsampling on top of standard context distillation and improves over both CD and OPCD.

<table align="center">
  <tr>
    <th rowspan="2" align="left">Method</th>
    <th colspan="2">WebShop</th>
    <th colspan="2">ScienceWorld</th>
  </tr>
  <tr>
    <th>Llama-3.2-3B</th><th>Qwen2.5-3B</th><th>Llama-3.2-3B</th><th>Qwen2.5-3B</th>
  </tr>
  <tr><td><i>In-context teacher (reference)</i></td><td align="center"><i>40.4</i></td><td align="center"><i>21.9</i></td><td align="center"><i>56.3</i></td><td align="center"><i>45.8</i></td></tr>
  <tr><td>Base policy</td><td align="center">0.0</td><td align="center">0.0</td><td align="center">9.6</td><td align="center">6.5</td></tr>
  <tr><td>CD</td><td align="center">2.3</td><td align="center">7.8</td><td align="center">21.4</td><td align="center">15.4</td></tr>
  <tr><td>OPCD</td><td align="center">2.6</td><td align="center">7.3</td><td align="center">21.1</td><td align="center">18.5</td></tr>
  <tr><td><b>CDUP (ours)</b></td><td align="center"><b>18.8</b></td><td align="center"><b>10.9</b></td><td align="center"><b>38.3</b></td><td align="center"><b>25.3</b></td></tr>
</table>

Bottleneck upsampling also improves OPCD and training with an external expert teacher. See the [paper](https://arxiv.org/abs/2612.38896) for the full results.

## Models

All 16 trained policies from the main results are on the [Hugging Face Hub](https://huggingface.co/collections/Tim-Xu/cdup-checkpoints-6acad8e36b97a2fd63b3220a).

| Benchmark | Base model | CD | OPCD | CDUP |
| --- | --- | --- | --- | --- |
| WebShop | Llama-3.2-3B | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-CD-WebShop) | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-OPCD-WebShop) | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-CDUP-WebShop) |
| WebShop | Qwen2.5-3B | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-CD-WebShop) | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-OPCD-WebShop) | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-CDUP-WebShop) |
| ScienceWorld | Llama-3.2-3B | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-CD-ScienceWorld) | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-OPCD-ScienceWorld) | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-CDUP-ScienceWorld) |
| ScienceWorld | Qwen2.5-3B | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-CD-ScienceWorld) | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-OPCD-ScienceWorld) | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-CDUP-ScienceWorld) |
| ALFWorld | Llama-3.2-3B | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-CD-ALFWorld) | [link](https://huggingface.co/Tim-Xu/Llama-3.2-3B-OPCD-ALFWorld) | |
| ALFWorld | Qwen2.5-3B | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-CD-ALFWorld) | [link](https://huggingface.co/Tim-Xu/Qwen2.5-3B-OPCD-ALFWorld) | |

ALFWorld has no CDUP model because uniform CD already reaches the in-context teacher there.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,inference,data]'
bash scripts/setup_external.sh
```

The setup script checks out the pinned [SEED](https://github.com/jinyangwu/SEED) and [OPD](https://github.com/thunlp/OPD) sources into `external/`. Install ALFWorld and WebShop following the SEED instructions, and ScienceWorld with `pip install scienceworld==1.2.3` (requires Java). OPCD additionally needs the requirements of `external/OPD/verl`.

## Training

The commands below train CDUP on ScienceWorld from the training-split trajectories in `data/train.jsonl`, with the initial Qwen2.5-3B-Instruct checkpoint in `models/qwen` served at `http://127.0.0.1:8000/v1`. The trajectory file has one episode per line, with a `task_description` and a list of `steps`, each recording `prompt`, `observation`, `projected_action`, `next_observation`, and `reward`.

```bash
cdup prepare --benchmark scienceworld --trajectories data/train.jsonl --out data/states
cdup label --benchmark scienceworld --model qwen \
  --states data/states/states.jsonl --experience configs/scienceworld_qwen_context.json \
  --base-url http://127.0.0.1:8000/v1 --model-name policy --out data/labels
cdup allocate --states data/states/states.jsonl \
  --targets data/labels/targets.jsonl --method cdup --out data/cdup
python -m cdup.training.sft --model models/qwen \
  --data data/cdup/visits.jsonl --out checkpoints/scienceworld-cdup
```

Use `--method uniform` for standard CD. For OPCD, convert the visits to prompts and run the OPCD trainer:

```bash
cdup prefixes --visits data/cdup/visits.jsonl --out data/prefixes.parquet
MODEL=models/qwen DATA=data/prefixes.parquet OUT=checkpoints/opcd \
  PREFIX_ROWS=26250 bash scripts/train_opcd.sh
```

Hyperparameters follow the paper's appendix, and `configs/paper.json` records the training budgets.

### Stage segmentation

The task stages used in the paper are in `src/cdup/stages/`. To segment new trajectories with an LM agent, export them and run the segmentation prompt with [Codex CLI](https://developers.openai.com/codex/noninteractive):

```bash
python -m cdup.discovery export --benchmark scienceworld \
  --trajectories data/train.jsonl --out data/stage-evidence
python -m cdup.discovery run --episodes data/stage-evidence/episodes.jsonl \
  --prompt docs/stage_discovery_prompt.txt --out outputs/stage-discovery
```

## Evaluation

```bash
MODEL=checkpoints/scienceworld-cdup/final BENCHMARK=scienceworld \
  OUT=outputs/scienceworld-cdup bash scripts/with_server.sh bash scripts/evaluate.sh
```

This serves the checkpoint and runs it on the held-out test tasks. Set `BENCHMARK` to `webshop`, `scienceworld`, or `alfworld`. To evaluate the in-context teacher, also set `TEACHER_MODEL=qwen` or `llama`.

## Citation

```bibtex
@inproceedings{xu2027cdup,
  title     = {Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling},
  author    = {Xu, Shuyao and Zhu, Xinyu and Chen, Wei-Lin and Wei, Zhepei and Pei, Rongcan and Li, Kunjun and Hu, Tongyan and Hooi, Bryan and Meng, Yu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.38896}
}
```

## Acknowledgments

We thank the authors and maintainers of the resources that make this work possible.

- [SEED](https://github.com/jinyangwu/SEED), whose environment wrappers, prompt handling, action projection, and evaluation utilities form the basis of our benchmark adapters.
- [OPD](https://github.com/thunlp/OPD) and [verl](https://github.com/verl-project/verl), which provide the training infrastructure adapted for our separate-prompt on-policy context distillation.
- [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), and [ScienceWorld](https://github.com/allenai/ScienceWorld), for the benchmark environments and task assets.
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), for the base checkpoints, and [Spark-1.5B-WebShop](https://huggingface.co/Jinyang23/Spark-1.5B-WebShop), for the external-teacher checkpoint and its WebShop prompting setup.
- [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [vLLM](https://github.com/vllm-project/vllm), and [Ray](https://github.com/ray-project/ray), for training, inference, and parallel environment execution.

The code in this repository is released under the [MIT License](LICENSE). The SEED license notice is retained in [docs/SEED_LICENSE.txt](docs/SEED_LICENSE.txt). Upstream code, models, and benchmark assets keep their own licenses and citation requirements.
