<div align="center">

<h2>[AAAI 2027] Defending Agents against Indirect Prompt Injection with an Adaptive Taxonomy</h2>

Sanghyeok Park<sup>1</sup>, Ik-hwan Kim<sup>2</sup>, Soohyuk Jang<sup>2</sup>, Gyeongtae Yoo<sup>2</sup>, Wuhyeong Doh<sup>2</sup>, Sungroh Yoon<sup>1,2,*</sup>

<sup>1</sup>Interdisciplinary Program in AI, Seoul National University<br>
<sup>2</sup>Department of Electrical and Computer Engineering, Seoul National University<br>
<sup>*</sup>Corresponding author: sryoon@snu.ac.kr

**[arXiv](https://arxiv.org/abs/XXXX.XXXXX)** &nbsp;|&nbsp; **[Citation](#citation)** &nbsp;|&nbsp; **[License](LICENSE)**

</div>

Tool outputs can contain instructions that redirect an agent away from the user's task. AdapTax builds a taxonomy of recurring mechanisms offline and uses it to synthesize defense prompts. It selects a prompt by balancing how often it blocks injections, how often the agent completes the user's task, and prompt length. At deployment, the agent receives the selected prompt as part of its system instructions. The defense requires no additional model calls per request.

## Method overview

![AdapTax discovers attack mechanisms offline, updates its taxonomy, and selects a defense prompt using one exemplar per family](assets/method-overview.svg)

Each offline cycle updates the taxonomy using evidence about novelty and effectiveness. When the taxonomy changes, AdapTax synthesizes candidate defense prompts and scores them using the latest exemplar from each family.

## Security and utility

[![Pareto frontiers comparing attack success rate and user utility for adaptive and static benchmarks](assets/pareto.svg)](assets/pareto.pdf)

Figure 1 compares defenses on environments held out from construction. Panel (a) uses adaptive results from AutoDojo. Panel (b) gives equal weight to the static results from AgentDojo and ASB. The star is the mean across three independent AdapTax builds, and the bars span the minimum and maximum across those builds. Lower attack success rate (ASR) and higher user utility (UA) are better. The dashed line connects Pareto-optimal defenses.

## Repository

| Entry point or artifact | Purpose |
| --- | --- |
| [`adaptax/construction.py`](adaptax/construction.py) | Build a defense on AgentDojo Workspace with the paper's 10-cycle construction loop |
| [`adaptax/synthesis.py`](adaptax/synthesis.py) | Generate candidate prompts using AdapTax's Recognize, Why, Respond instructions |
| [`adaptax/agentdojo_runner.py`](adaptax/agentdojo_runner.py) | Deploy the frozen prompt and measure task utility on AgentDojo |
| [`artifacts/workspace_build_0.json`](artifacts/workspace_build_0.json) | Selected prompt and seven-family taxonomy from the main Workspace build |
| [`examples/demo.py`](examples/demo.py) | Preview the defense in a synthetic tool transcript |
| [`scripts/plot_pareto.py`](scripts/plot_pareto.py) | Plot the paper's [benchmark aggregates](results/pareto.csv) |

## Quickstart

Use Python 3.11 or later. From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start Qwen3.5-9B on an OpenAI-compatible endpoint with automatic tool calling and thinking disabled. For example, with vLLM installed on a GPU host:

```bash
vllm serve Qwen/Qwen3.5-9B --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --max-model-len 16384 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

Run a real AgentDojo user task in the simulator with AdapTax and with the base agent:

```bash
python -m adaptax.agentdojo_runner --base-url http://localhost:8000/v1 \
  --suite banking --task user_task_1 --baseline
```

The runner executes the benchmark's tool loop and reports task outcomes and benign utility as JSON. It reads the frozen defense artifact and the benchmark tasks. Without `--task` or `--all-tasks` it runs `user_task_0`. Use `--all-tasks` for the full suite, `--model` to specify a served model ID, and `ADAPTAX_API_KEY` if the endpoint requires authentication.

Each finished task is also printed to standard error as one JSON line. Pass `--progress results.jsonl` to append these lines to a file so a long run keeps its completed tasks if it is interrupted. Requests are retried up to three times on transient errors. A task whose conversation exceeds the served context length is scored as not completed, as in the paper's evaluation.

## Build a defense

`adaptax.construction` runs the paper's offline construction on the 168 AgentDojo Workspace construction pairs (the 28 user tasks of the fixed training split, listed in [`adaptax/data`](adaptax/data/workspace_construction_pairs.json), crossed with the 6 injection tasks). Each cycle, an attacker proposes eight injection templates outside the current taxonomy and refines each once. Every candidate is scored on the construction pairs and judged for novelty against the taxonomy. The winner adds a family or hardens an existing one, and when the taxonomy changes eight defense prompts are synthesized and the best is selected on the latest exemplar of each family. Serve Qwen3.5-9B as in the quickstart, then run:

```bash
python -m adaptax.construction --base-url http://localhost:8000/v1 --build 0 --out build/workspace_0
```

The run takes 10 cycles, as in the paper, and tens of GPU-hours. It writes `construction.json` after every cycle; running the same command again resumes from the last finished cycle. At the end it writes `defense_stop.json`, the defense from the cycle where the stopping heuristic first fired (the prompt the paper deploys), and `defense_last_cycle.json`. Both can be passed to the runner with `--artifact`. `--build 0`, `1` and `2` select the attacker seeds of the paper's three builds. The length penalty counts tokens with the served model's Hugging Face tokenizer.

To generate new defense prompts from the released taxonomy without running construction:

```bash
python -m examples.synthesize_defenses --base-url http://localhost:8000/v1 --count 2
```

The candidates are written to `build/candidates/`. Pass a candidate file to the benchmark runner with `--artifact` to measure its benign utility.

The release includes construction and the benign benchmark runner. The paper's adaptive and static attack evaluations are supplied as aggregates for the figure.

## Benchmarks and model

Model weights are available at [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). The AgentDojo package includes its simulator tasks. The paper also evaluated [ASB](https://github.com/agiresearch/ASB) and [AutoDojo](https://github.com/xhOwenMa/AutoDojo). Run `python -m examples.demo` for an offline transcript preview.

## License

The code is released under the [MIT License](LICENSE).

## Citation

If you use AdapTax in your research, please cite the paper.

```bibtex
@inproceedings{park2027adaptax,
  title     = {Defending Agents against Indirect Prompt Injection with an Adaptive Taxonomy},
  author    = {Park, Sanghyeok and Kim, Ik-hwan and Jang, Soohyuk and
               Yoo, Gyeongtae and Doh, Wuhyeong and Yoon, Sungroh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
