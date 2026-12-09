# cyborg_lm.core

The whole method, in the order it runs. Each module is one step and can be read on its own.

| Module | Step |
|---|---|
| [`config.py`](config.py) | The TOML file that drives a run. No setting has a default in code. |
| [`data.py`](data.py) | Token windows and the fold each belongs to. |
| [`model.py`](model.py) | A frozen transformer split at one layer, with the SAE read there. |
| [`collect.py`](collect.py) | Every nonzero SAE activation, plus each latent's scale and firing rate. |
| [`explainers/lists.py`](explainers/lists.py) | Token-list programs: unigram and bigram, cutoff chosen in-sample or held out. |
| [`programs/program.py`](programs/program.py), [`programs/sandbox.py`](programs/sandbox.py) | What a program is, and the sandbox that runs model-written Python. |
| [`programs/score.py`](programs/score.py), [`programs/selection.py`](programs/selection.py) | F1 and weighted F1 (`wf1`: recall counts each firing by its strength); choosing one program per latent. |
| [`explainers/prompts.py`](explainers/prompts.py) | What a program writer is shown: examples, then its mistakes. |
| [`explainers/llm.py`](explainers/llm.py) | Path A: a language model writes and refines a program per latent. |
| [`explainers/swarm.py`](explainers/swarm.py) | Path B: a scoring server that outside agents write programs against. |
| [`replacement/`](replacement/) | The replacement model, its least-squares start, KL training, evaluation. |
| [`results.py`](results.py) | The two result tables. |
| [`stages.py`](stages.py) | The run directory: which stage reads and writes which file. |

## Writing programs

One TOML file drives a run; [`example.toml`](../../example.toml) lists every setting. Each of the nine commands reads what earlier ones left in the run directory. Run them from the repository root.

`llm` and `serve` are both optional and can be combined: `select` picks from whatever programs exist. Programs written by a model run in a WebAssembly sandbox, which needs [`wasmtime`](https://wasmtime.dev); `[sandbox] wasmtime` in the config names its executable.

For path B, start the server, then the agents:

```bash
cyborg-lm serve run.toml
bash swarm/launch.sh 4 claude    # four windows of the tmux session `swarm`; or: 4 codex
```

Each agent reads [`swarm/WORKER.md`](../../swarm/WORKER.md), a shortened form of the instructions the paper's swarm worked from. Agents coordinate over [arke](https://github.com/mivanit/arke) if it is installed, and work alone if not. Two things to set up first: an agent stops to ask before each shell command unless its settings allow `curl` and `python3`; and if the server is not at `http://127.0.0.1:8765`, give its address as the launcher's third argument.

A latent gets one program. An agent can also file *extras*: further programs for a latent that already has one, each naming one part of what the latent fires on. `select` keeps them beside the chosen program, and with `[train] extras = true` the replacement gives each its own vector.

## What to set for your machine

Every field is required. Paths are relative to the TOML file, or absolute. Everything a run writes goes under `run`, which can be a link to another disk.

| Setting | What it is |
|---|---|
| `run` | the run's output directory |
| `[model] device` | `"cuda"` or `"cpu"`; which GPU is `CUDA_VISIBLE_DEVICES`, as usual |
| `[sandbox] wasmtime` | the [wasmtime](https://wasmtime.dev) executable: a name on the path, or a path |
| `[data] source` | your documents: JSON lines with a `text` field |
| `[llm] model`, `max_spend`, `prices` | the model that writes programs and what it may cost; the key is read from `ANTHROPIC_API_KEY` |
| `[swarm] host`, `port` | where the scoring server listens |

Worker processes are forked, so Linux or macOS. Wasmtime was tested at versions 35 and 42.

## Folds

Documents never straddle folds.

| Fold | Used for |
|---|---|
| `census` | Each latent's activation scale and firing rate. |
| `fit` | What program writers see. |
| `tune` | Choosing a list's cutoff, or which round of a writer's programs to keep. |
| `val` | Choosing between programs for a latent. Never shown to a writer. |
| `test` | Reported program scores. |
| `train`, `dev`, `lm_test` | Training the replacement, and reporting what it costs. |

## The replacement

At one layer, the residual stream is replaced by

    sum over firing programs of a write vector  +  bias  +  readout(token embeddings)

A program for latent `f` writes a vector for that latent, scaled by the latent's mean activation. The vector is the SAE's decoder vector only to begin with: the least-squares start refits it and training changes it further. `readout` (the paper's *learned map*) is `none` (programs alone), `embed1` (the paper's *token map*: linear in the current token's embedding) or `mlp2` (the paper's *pair MLP*: a linear map plus a one-hidden-layer MLP, both reading the current and the previous token's embeddings). Setting `tune_layers` also trains a copy of the blocks after the replaced layer. Everything is initialised by least squares against the true residual stream and trained for one epoch on KL to the untouched model.

## What is not here

No resumable training, no content hashes binding files together, no readers for other formats. A run directory is produced by these stages and read by them. Reproducing the paper from its published files is [`cyborg_lm.clm`](../clm/)'s job.
