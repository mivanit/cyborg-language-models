# cyborg_lm.clm: reproducing the paper

`python -m cyborg_lm.clm <command> <toml>` (or `cyborg-clm`), run from the repository root. The settings of the paper's runs at 262,144 training windows are in [`paper.toml`](../../paper.toml), with the values the paper measured, which `report` prints beside yours. Every field is required: nothing is defaulted in the code. Paths are relative to the TOML file, or absolute.

```
config.py  pile.py  hub.py     the paper TOML, its windows of The Pile, the dataset reader
programs/      the published program set; the paper's rule for choosing programs
replacement/   masks at scale, published checkpoints, arms, controls, benchmarks, ablation
commands.py  results.py        the paper commands; paired statistics
chat.py  chat.html             a prompt continued by the model and by a checkpoint: terminal and web page
```

## What to set for your machine

Three paths are yours to set: where The Pile is, where the paper's dataset is, and the wasmtime executable. Everything a run writes, the tokenised Pile included, goes under `runs/` beside the config; that can be a link to another disk.

| Setting | What it is |
|---|---|
| `run` | the run's output directory |
| `[model] device` | `"cuda"` or `"cpu"`; which GPU is `CUDA_VISIBLE_DEVICES`, as usual |
| `[sandbox] wasmtime` | the [wasmtime](https://wasmtime.dev) executable: a name on the path, or a path |
| `[pile] raw` | where shards of The Pile are, as `train/NN.jsonl.zst`; `fetch` downloads the ones missing (about 15 GB) |
| `[pile] tokens` | where `tokenize` writes its token stores (about 35 GB); under `runs/` as shipped |
| `[pile] workers`, `[masks] workers` | processes for tokenising and for running programs |
| `[published] kind` and `repo`, `revision`, `url`, `directory` | where the paper's dataset is read from: Hugging Face, a URL, or a downloaded copy |
| `[verify] train_gpu`, `side_gpu` | the GPUs [`verify.sh`](../../verify.sh) uses, numbered as `nvidia-smi` does |
| `[chat] host`, `port`, `workers` | where `chat_serve` serves its page, and the sandbox processes that run programs while a checkpoint generates |

Worker processes are forked, so Linux or macOS. Wasmtime was tested at versions 35 and 42. Training at the paper's batch size of 32 peaks near 25 GB of GPU memory (the code that produced the paper's data peaked at 14.5 GB; this rewrite is simpler and uses more).

## The dataset

The commands read the paper's dataset (about 5 GB). As shipped, `[published] kind = "local"` expects a copy beside the config:

```bash
hf download mivanitskiy/clm-data-v1 --repo-type dataset --revision 5ae88d77e0ca43171a683b65f284d077baca7198 --local-dir data/clm-data-v1
```

With `kind = "hub"` they read the same files from Hugging Face instead, at the commit named by `revision`. Anonymous access works but is rate-limited, and a full run reads tens of thousands of files, so set `HF_TOKEN` or run `hf auth login` first. The reader sends the token to Hugging Face's own address only, never to the download links that address redirects to.

## The commands

```bash
cyborg-clm fetch     paper.toml   # The Pile: prefixes of eight shards, and one whole shard to train on
cyborg-clm tokenize  paper.toml
cyborg-clm prepare   paper.toml   # the paper's windows; prints fingerprints to compare
cyborg-clm collect   paper.toml   # activations on the explanation windows
cyborg-clm import    paper.toml   # the published programs: one per latent, plus extras
cyborg-clm masks     paper.toml   # run them on the training windows, in blocks
cyborg-clm compare   paper.toml   # the blocks built so far against the paper's own masks
cyborg-clm train     paper.toml ARM          # one replacement; arms are named in the TOML
cyborg-clm evaluate  paper.toml CHECKPOINT MASKS   # a published checkpoint on dev and test
cyborg-clm benchmark paper.toml CHECKPOINT [TASK ...]   # HellaSwag, PIQA, ARC-Easy, or the ones named (needs the benchmarks extra)
cyborg-clm ablate    paper.toml   # programs in place of latents, nothing trained
cyborg-clm report    paper.toml   # report.md
```

[`verify.sh`](../../verify.sh) runs all of it unattended and in order, on one GPU or two: `bash verify.sh paper.toml`. It stops if the windows it prepared are not the paper's, keeps one log per step under the run directory, and picks up where an interrupted run stopped. We ran it end to end on one 32 GB V100 with 64 CPU threads, as `paper.toml` ships it: 9 hours 38 minutes, nine hours of it training seven arms at 72 to 84 minutes each, with The Pile already downloaded and tokenized. Every KL and cross-entropy in its report matched an earlier run of the same steps split across two GPUs. It takes about 60 GB of disk: 15 for The Pile, 35 for its tokens, 5 for the dataset, the rest for the run.

To try the commands first, [`smoke.toml`](../../smoke.toml) is the same recipe at toy sizes (a few thousand documents per shard, kept in their own folder; its numbers are not comparable with the paper's; it still needs the dataset copy and a GPU), and [`smoke-core.toml`](../../smoke-core.toml) does the same for the core's nine commands, swarm server included. The second reads Pile shard 27, which `fetch` does not download: put it at `data/pile/train/27.jsonl.zst` yourself, or point `[data] source` at any other documents.

An arm says what fires (nothing, the programs, the SAE's own latents, or one of two of the paper's four controls: random token sets, shuffled extras), whether extras take part, and which readout is added. `MASKS` says which firings a published checkpoint is given: `none` (it uses no programs), `original` (the paper's own masks, from the dataset) or `built` (the ones `masks` built here).

To choose programs afresh instead of importing the published set, write candidates with the core's `lists`, `llm` and `serve` pointed at the run's `explain/` folder, then:

```bash
cyborg-clm collect_xl   paper.toml   # activations on the two large held-out sets
cyborg-clm select       paper.toml   # the paper's rule; writes programs.jsonl in place of `import`
cyborg-clm explanations paper.toml   # the chosen programs scored on the held-out test set
```

## Talking to a published checkpoint

Two commands continue a prompt twice, once with Gemma 3 270M as it is and once with its blocks 0 to 3 replaced by a published checkpoint, so that the two texts can be read side by side. Of a run they need only the dataset copy and `import`.

```bash
cyborg-clm chat       paper.toml pair-mlp-programs-extras   # in the terminal: type a prompt, read both continuations
cyborg-clm chat_serve paper.toml pair-mlp-programs-extras   # the same as a web page, at [chat] host and port
```

This is plain continuation with no chat template, because the model is the pretrained one. The two share their sampling noise, so their texts part only where the models differ. The settings are in `[chat]`. As shipped they are those of Gemma 3 270M's own generation config (temperature 1, top-k 64, top-p 0.95) with 200 new tokens; the paper's example generations are greedy (always the likeliest token, 40 new tokens), and the page has that as a preset. `dry` turns on the DRY repetition penalty (0.8 is a usual strength; 0, as shipped, is off): a token that would extend a stretch of the text that already appeared loses score, more the longer the stretch. It is subtracted from each model's own scores before the shared noise, so the two columns stay comparable. Any name under `[published.checkpoints]` works. In the terminal, end a line with a backslash to carry the prompt on to the next line. A prompt that spells one of the tokenizer's special tokens, such as `<eos>` or `<start_of_turn>`, is refused.

A checkpoint that fires on programs has every one of them run on each token it reads. Token and pair lists are looked up; the other programs are defined once in `[chat] workers` sandbox processes, which stay up for the session and answer one call per new token. The page marks the first token at which the two texts part, lists for each token of the replaced model's text the latents whose programs fired on it, and shows the time per token. A program that raises at a token does not fire there, and both interfaces count these failures (`masks` instead drops such a program for a whole block of windows). If the workers do not answer a call within `[chat] timeout` seconds the session ends. The page has no login, and every request runs the model and the programs, so `[chat] host` decides who can reach it: as shipped it is `127.0.0.1`, the machine itself; `0.0.0.0` opens it to anyone on a network the machine is on, so use that only on a network you trust.

The page links Gemma's name to `[chat] model_page`, and with `[chat] site` set (the paper's website) the replaced model's name to its model page there (for the checkpoints `[chat.site_runs]` lists) and each latent that fired to its page on the site.

`cyborg-clm rollouts paper.toml rollouts.toml` does the same without a page, for many prompts at once: it continues every prompt in [`rollouts.toml`](../../rollouts.toml) with Gemma and with each published checkpoint (or only those named after the file), under each of its settings and seeds, and writes `rollouts/<checkpoint>.jsonl` in the run directory, one line per prompt and run with the same records as the page receives. The website's [example generations](https://miv.name/clm-website/explore/rollouts.html) are these.

On our machine (72 threads), `pair-mlp-programs-extras` with its 23,557 programs took about 150 ms per token and no program failed. With the greedy preset both models soon repeat themselves, as a small pretrained model does when it always takes the likeliest token; sampling, or DRY, helps. On "In 1969, Neil Armstrong became the first person to", greedy with 200 new tokens, Gemma repeats one sentence year after year and the replaced model one sentence about relativity; with `dry = 0.8` neither loops (repeated 4-token stretches fall from 71% to 26% for Gemma and from 74% to 3% for the replaced model).

## The paper's names in the code

| In the paper | In the code |
|---|---|
| learned map | `readout` |
| token map, pair MLP, programs alone | `readout = "embed1"`, `"mlp2"`, `"none"` |
| oracle | `firing = "oracle"`: the SAE's own latents, on or off |
| best+extras | `firing = "program"` with `extras = true`, on the published program set |
| dev set, replacement test | folds `dev` (Pile shard 5) and `lm_test` (shard 6) |
| selection shard, test-xl | folds `val_xl` (shard 7) and `test_xl` (shard 4) |
| weighted F1 | `wf1` |
| replacing some of the latents at one layer (splicing) | `ablate`, the decoder ablation |
| splice oracle, cyborg | `ablate`'s rows `oracle` and `cyborg` |
| a row of a results table | an arm: `[arms.NAME]` in the TOML |

## What it reproduces

`verify.sh` measures these, and `report` sets each beside the paper's value. On our hardware every one agreed: the windows are identical, the trained arms come within 0.001 of the paper's dev and test KL, the published checkpoints score what their own training runs recorded to six digits, and the ablation rows match to three decimals.

- The paper's windows of The Pile, checked by fingerprint and token hash.
- KL to Gemma after training on 262,144 windows, one seed: the token map and the pair MLP, each alone and with best+extras; the pair MLP with the oracle; the shuffled-extras and random-token-set controls.
- Dev and test KL of the six published checkpoints, which were trained on 1,048,576 windows. The paper's tables give means of three seeds; the checkpoints are seed 0, so they differ from the tables in the fourth decimal.
- The decoder ablation with all 8,434 main latents replaced (the paper's section on replacing some of the latents at one layer, with nothing trained), on the programs the paper's ablation used, which `ablate` finds through the dataset's ablation record and catalog. It gives seven rows: Gemma, the full SAE, the reference, the oracle, the programs, and the replaced latents set to their mean or to zero.
- PIQA on the six published checkpoints, every question. `verify.sh` does not run this one: run `benchmark CHECKPOINT piqa` for each (install its dependency with `uv sync --extra benchmarks`). All six gave the paper's accuracy to the last digit, the two that fire on programs included. For those two, every program is first run on every prompt, which took 45 minutes on 64 threads; the second reuses the first one's work.

Also run in full, with no number in the paper to compare against: `rollouts` with the shipped `rollouts.toml` on the six published checkpoints (29 prompts, three sampled seeds and one greedy run each, 200 tokens). It took about 7.4 hours on one GPU, about an hour per checkpoint without programs and 1.6 hours with them, and no program failed.

This package is a simplified rewrite of the code that produced the paper's data, and the checks above are how we know it matches that data. The remaining commands were only tested on small samples, not at the paper's scale: `benchmark` on HellaSwag and ARC-Easy, and choosing programs afresh with `collect_xl`, `select` and `explanations`.

## What it does not reproduce

- **Program firings built here differ slightly from the paper's.** This code runs every program that is not a token or pair list in the sandbox, with `[sandbox] timeout` seconds per block; the paper ran most natively in PyPy. On the three blocks `compare` checks, 0.08% of firings differ, nearly all from two dozen programs that failed in one build or the other (the paper's appendix lists them). The limit is on elapsed time, so which programs fail varies a little with how busy the machine is: building one block twice, 5 of 23,557 programs passed one time and failed the other. Each block's failures are written beside it as `<block>.failed.json`. The arms in `paper.toml` therefore read the paper's own firings from the dataset (`masks = "original"`). The arm `pair-mlp-programs-extras-built` trains on firings built here instead; it needs `masks` to finish every block first, about an hour each on 64 threads, and `verify.sh` does not run it.
- **`select` is not the paper's whole rule.** It leaves out the swarm's nominations (which decided 572 latents) and applies the near-tie rule to token lists only, where the paper applied it to lists and decision trees.
- **Decision trees** are read only as published Python, never fitted.
- **The shuffled-extras control** draws other random positions than the paper's run did, so its KL before training is 0.5480 where the paper's run gave 0.5485; after training the two agree to three decimals.
- **Two details of training differ from the paper's code.** That code returned the weights with the lowest dev KL, which are those from before training if training did not lower it, and sorted the window numbers inside each batch. This code returns the weights it ends with and leaves each batch in its shuffled order. The arms trained here still come within 0.001 of the paper's KL.
- **Not checked against the paper:** programs alone (an arm with `readout = "none"`), which `paper.toml` has no arm for.
- **Not here at all:** training on 1,048,576 windows with three seeds (the paper's headline numbers; its firings for those windows are not in the dataset); the best set without extras, the smaller size caps, and token lists in place of programs; the pair table and the float oracle; the other two controls; the rest of the decoder ablation (the resampled comparison, programs for only the latents above a score cutoff, magnitudes from activation bins or from the token lists themselves, and the four pools of programs); training the later blocks along with the replacement; the width, context and depth sweeps; longer text; the comparison of explainers and explanation scores at layers 0 to 4; the language-model and swarm passes that wrote the programs; adding programs to a Gemma that is then finetuned whole.
