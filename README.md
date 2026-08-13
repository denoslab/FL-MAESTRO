# FL-MAESTRO

**Accepted at IEEE GLOBECOM 2026.**

Multi-agent orchestration of coupled federated learning decisions.

FL-MAESTRO uses three tool-grounded LLM specialist agents to jointly orchestrate
three normally-decoupled FL runtime decisions — **communication topology**,
**per-client resource allocation**, and **aggregation weighting** — once per
federated round. Each specialist produces a constraint analysis backed by
analytical cost models rather than free-form opinion, and a coordinator solves
the intersection of those constraints into a single feasible joint decision.

Every battery-eligible client participates by default. The system's value is not
better client selection but finding topology/resource/aggregation configurations
that cut energy and communication cost at accuracy parity — in particular, the
ResourceAgent reads predicted mid-round battery failures out of the FL state and
proactively excludes clients that would otherwise waste energy by dropping out
partway through training.

This repository contains the simulation code, the agent layer, the baselines we
designed, and the experiment harness.

## Requirements

- Python 3.11+
- PyTorch 2.x (CUDA optional; baselines run fine on CPU)
- An LLM backend for the agent strategies — either an `OPENAI_API_KEY`, or a
  self-hosted vLLM/Ollama server. See [Running the LLM agents](#running-the-llm-agents).
  The non-LLM baselines need neither.

## Install

```bash
pip install -r requirements.txt
```

Or create a conda environment from scratch:

```bash
bash setup_env.sh          # creates conda env "ml" with Python 3.11 + CUDA 12.4 wheels
```

CIFAR-10 downloads automatically into `./data/` on first run (~170 MB).

## Quickstart

Run all baselines on a small scenario — no API key needed:

```bash
python run_experiment.py --scenario easy --baselines-only --quick
```

`--quick` caps the run at 5 rounds with a single seed. Drop it for the full
50-round configuration.

Run the full FL-MAESTRO orchestrator — this needs an LLM backend
([setup below](#running-the-llm-agents)):

```bash
export OPENAI_API_KEY=sk-...
python run_experiment.py --scenario hard --strategy coupled --quick
```

Run the ablation (single agent vs. three uncoupled agents vs. full coupling):

```bash
python run_experiment.py --scenario hard --ablation
```

Both agent commands make LLM calls on every FL round. Read
[Cost and runtime](#cost-and-runtime-before-you-start-a-long-run) before
dropping `--quick`.

## Scenarios

All scenarios use 30 clients on CIFAR-10 with a Dirichlet label partition.

| Scenario | Rounds | Dirichlet α | Resources | Battery failure pressure | Target acc. |
|---|---|---|---|---|---|
| `homogeneous` | 100 | 1.0 | equal | — | 0.65 |
| `heterogeneous` | 100 | 0.5 | mixed | — | 0.55 |
| `easy` | 50 | 1.0 | equal | 0.0 | 0.65 |
| `medium` | 50 | 0.5 | mixed | 0.2 | 0.50 |
| `hard` | 50 | 0.3 | mixed | 0.4 | 0.45 |
| `extreme` | 50 | 0.1 | mixed | 0.6 | 0.40 |

`easy` → `medium` → `hard` → `extreme` form the primary pressure gradient:
increasing label skew and increasing risk of mid-round battery failure.

## Strategies

**Baselines** (no LLM):

| Strategy | Description |
|---|---|
| `FedAvg` | Standard federated averaging over a star topology — the control |
| `TopologyBestFixed` | Best fixed topology per scenario, uniform resources |
| `ResourceAware` | Adapts per-client epochs and compression to battery and bandwidth, but does not predict mid-round failures |
| `PipelineIndependent` | Topology and resources decided in separate uncoupled layers |
| `RuleBasedJoint` | Hand-written joint heuristic: topology rule + battery-tiered epochs |

`ResourceAware` is the strongest non-LLM comparison: the gap between it and
the coupled agent isolates the value of explicit failure prediction, since
it adapts resources but never calls `predict_client_failure`.
`PipelineIndependent` isolates the value of coupling itself.

This repository ships only the baselines we designed, plus `FedAvg` as the
standard control. It is not intended as a benchmark suite — published
methods from other groups are not reimplemented here.

**Agent variants** (`--strategy`):

| Flag | Strategy | Description |
|---|---|---|
| `single` | `JointFL-Single` | One agent makes all three decisions |
| `independent` | `JointFL-Independent` | Three specialists, no cross-domain coupling |
| `coupled` | `JointFL-Coupled` | Full coupled constraint reasoning |
| `coupled-a` | `JointFL-Coupled+A` | Coupled + feature A |
| `coupled-b` | `JointFL-Coupled+B` | Coupled + feature B |
| `coupledpp` | `JointFL-Coupled++` | Coupled + both features |

Internal strategy identifiers keep the project's original `JointFL-` prefix;
these are the same systems the paper reports as FL-MAESTRO variants
(`JointFL-Coupled` = FLM-Coupled, and so on).

## Running the LLM agents

The agents need an LLM backend. Pick one of the three below and pass it with
`--model-backend`. **Only the agent strategies need this — `--baselines-only`
runs with no LLM at all.**

### Requirement: the model must support tool calling

Every specialist agent is given CAMEL `FunctionTool`s (`estimate_communication_cost`,
`estimate_client_energy`, `check_battery_feasibility`,
`evaluate_aggregation_scheme`) and is expected to invoke them. A backend whose
model cannot reliably emit function calls will produce unusable analyses. Verify
tool calling works on your model before committing to a long run — this is the
most common failure mode with small local models.

### Option A — OpenAI (default)

```bash
export OPENAI_API_KEY=sk-...
python run_experiment.py --scenario hard --strategy coupled
```

Or write `.api_keys.json` at the repository root instead of exporting:

```json
{"OPENAI_API_KEY": "sk-..."}
```

`run_experiment.py` loads that file into the environment if it exists. It is
gitignored.

The model is `gpt-4.1-mini`. To change it, edit `DEFAULT_MODEL_TYPE` in
`src/agent/specialists.py`, or construct a `ModelBackendConfig` with a
different `model_type`.

### Option B — self-hosted vLLM

Start a vLLM server exposing the OpenAI-compatible API:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85
```

Then point the run at it:

```bash
python run_experiment.py --scenario hard --strategy coupled \
    --model-backend local-qwen --vllm-url http://localhost:8000/v1
```

| `--model-backend` | Model served |
|---|---|
| `local-qwen` | `Qwen/Qwen2.5-7B-Instruct` |
| `local-mistral` | `mistralai/Mistral-7B-Instruct-v0.3` |
| `local-llama` | `meta-llama/Llama-3.1-8B-Instruct` (gated — accept the license on Hugging Face first) |

The `--model` you serve must match the flag you pass. `--vllm-url` defaults to
`http://localhost:8000/v1`. No API key is needed; the client sends a
placeholder.

### Option C — Ollama

Pull the model, then run:

```bash
ollama pull qwen3.5:35b
python run_experiment.py --scenario hard --strategy coupled \
    --model-backend ollama-qwen3-35b
```

| `--model-backend` | Ollama tag to pull |
|---|---|
| `ollama-qwen3-35b` | `qwen3.5:35b` |
| `ollama-qwen3-122b-moe` | `qwen3.5:122b-a10b-q4_K_M` |
| `ollama-gemma4-e4b` | `gemma4:e4b-64k` |

`--ollama-url` defaults to `http://localhost:11434/v1`. For an Ollama host on
another machine, pass `--ollama-url http://<host>:11434/v1` or set
`$OLLAMA_BASE_URL`. No API key is needed.

### Cost and runtime before you start a long run

Agent runs are far more expensive than baseline runs, and the defaults are not
small:

- **Every run uses 3 seeds by default** (`42, 123, 456`) unless you pass
  `--seeds`. That triples everything.
- Each FL round runs up to 3 analysis rounds x 3 specialists, plus one
  coordinator call — **up to 10 LLM calls per FL round**, fewer when the agents
  reach consensus early.
- A default 50-round scenario across 3 seeds is therefore on the order of a
  thousand LLM calls.

Start small and scale up:

```bash
python run_experiment.py --scenario easy --strategy coupled --quick
```

`--quick` caps the run at 5 rounds and one seed (42). `--rounds N` overrides
the round count only, leaving all 3 seeds in play — so `--rounds 10` is three
10-round runs, not one. Combine with `--seeds 42` to hold it to a single seed.

## Repository layout

```
src/fl/           FL simulation — client training, 4 aggregation topologies
                  (star, hierarchical, ring, P2P), energy and comm cost models
src/baselines/    5 baseline strategies, all implementing Strategy.decide()
src/agent/        TopologyAgent, AggregationAgent, ResourceAgent, coordinator,
                  Pydantic schemas, CAMEL function tools, feasibility validator
src/experiment/   Scenario definitions, metrics collection, runner, plotting
tools/            Post-hoc analysis: result tables, paired significance tests,
                  orchestration-overhead accounting, figure rendering
tests/            220 tests
```

Every decision-maker — baseline or agent — implements one interface:

```
FLState (Pydantic) → Strategy.decide() → JointFLDecision (Pydantic)
```

All data models live in `src/agent/schemas.py`.

## Output and analysis

Runs write `<Strategy>_<scenario>_seed<N>_rounds.json` (per-round trace) and
`_summary.json` (aggregate metrics) into `--output` (default `results/`).

```bash
python tools/compare_pivot_results.py results --markdown       # comparison table
python tools/paired_tests.py --results-dir results --scenario extreme
python tools/orchestration_overhead.py --results-dir results
python tools/render_convergence_figure.py --results-dir results --out figures/convergence.pdf
python tools/render_pareto_figure.py --results-dir results --out figures/pareto.pdf
```

Result files are not included in this repository — regenerate them with
`run_experiment.py`.

## Tests

```bash
python -m pytest tests/ -q
```

## Citation

```bibtex
@inproceedings{wu2026flmaestro,
  title     = {{FL-MAESTRO}: Multi-Agent {LLM} Orchestration for
               Resource-Constrained Federated Learning},
  author    = {Wu, Jiajun and Wang, Zirui and Zhou, Jiayu and
               Ye, Qiang and Drew, Steve},
  booktitle = {IEEE Global Communications Conference (GLOBECOM)},
  year      = {2026},
}
```

## License

MIT — see [LICENSE](LICENSE).
