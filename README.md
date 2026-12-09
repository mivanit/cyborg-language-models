# Cyborg Language Models

| [Paper](https://miv.name/clm) | [Website](https://miv.name/clm-website/explore/) | [Dataset](https://huggingface.co/datasets/mivanitskiy/clm-data-v1) |
|:-:|:-:|:-:|

Explain the latents of a sparse autoencoder with programs, then run the language model on what the programs predict instead of on its own activations.

Code for [*Cyborg Language Models*](https://miv.name/clm). Contact: mivanits@umich.edu

One package, `cyborg_lm`, in two parts. `core` never imports from `clm`.

- [`cyborg_lm.core`](cyborg_lm/core/): the core methodology. Its [README](cyborg_lm/core/README.md) covers the two ways to write programs, the swarm of coding agents (which coordinate over [arke](https://github.com/mivanit/arke)), and the settings that depend on your machine.
- [`cyborg_lm.clm`](cyborg_lm/clm/): everything else needed to reproduce the paper's numbers, built on the core: the exact data sampling, readers for the published programs and checkpoints, control experiments, benchmarks, the decoder ablation. Its [README](cyborg_lm/clm/README.md) is the reproduction manual: commands, talking to a published checkpoint, and what is and is not reproduced.

## Requirements

Linux or macOS, [`uv`](https://docs.astral.sh/uv/), and [wasmtime](https://wasmtime.dev) (`curl -sSf https://wasmtime.dev/install.sh | bash` installs it to `~/.wasmtime/bin`). PyTorch is held at 2.6 (below 2.7): the older GPUs we ran on (V100, P40) needed it, and newer versions are untested. Gemma is a gated model: accept its terms on [Hugging Face](https://huggingface.co/google/gemma-3-270m) and run `hf auth login`. Training at the paper's batch size of 32 needs about 25 GB of GPU memory.

Run `make dep` or `uv sync` to install python dependencies.

Every config sets `run` (the output directory), `[model] device` and `[sandbox] wasmtime`; the rest is in the package READMEs. Paths are relative to the TOML file.

## The method in nine commands

Copy [`example.toml`](example.toml), which lists every setting, to `run.toml` and edit it.

```bash
uv sync
source .venv/bin/activate    # or put `uv run` before each command below
cyborg-lm prepare run.toml   # cut documents into token windows, by fold
cyborg-lm collect run.toml   # record every SAE latent's activations
cyborg-lm lists   run.toml   # fit unigram and bigram token-list programs
cyborg-lm llm     run.toml   # path A: a language model writes Python programs
cyborg-lm serve   run.toml   # path B: scoring server for a swarm of agents
cyborg-lm select  run.toml   # keep the best program per latent, judged on val
cyborg-lm masks   run.toml   # run the kept programs on every window
cyborg-lm train   run.toml   # train the replacement for the residual stream
cyborg-lm eval    run.toml   # results.json and results.md
```

## Reproducing the paper

Download the dataset, and run:

```bash
hf download mivanitskiy/clm-data-v1 --repo-type dataset --revision 5ae88d77e0ca43171a683b65f284d077baca7198 --local-dir data/clm-data-v1
bash verify.sh paper.toml    # or: make run
```

[`verify.sh`](verify.sh) downloads and tokenizes The Pile, rebuilds the paper's windows, trains seven replacements at 262,144 windows and evaluates the published checkpoints and the decoder ablation, with [`paper.toml`](paper.toml)'s settings. On one 32 GB V100 it took about 10 hours with The Pile already downloaded and tokenized, plus about 60 GB of disk. Everything it checks agreed with the paper within tolerances (trained KL within 0.001); the differences are in [What it does not reproduce](cyborg_lm/clm/README.md#what-it-does-not-reproduce).

## Development

```bash
make check    # dep-check, format-check, typing (ty) and test; `make help` lists the rest
```

The tests run programs in the real sandbox, so they need wasmtime.

## Licences and terms

- This code: GPL-3.0 ([`LICENSE`](LICENSE)), as are the libraries of ours it builds on (`muutils`, `zanj`, `wasm-safe-eval`).
- No model weights are included. Gemma 3 270M is downloaded from Google. Gemma is provided under and subject to the Gemma Terms of Use found at [gemma.ai/resources/terms](https://gemma.ai/resources/terms). A replacement trained with this code is fitted to Gemma's activations and outputs; if you share one, treat it as a Model Derivative under those terms.
- Gemma Scope 2 SAEs: Google DeepMind, CC BY 4.0, [google/gemma-scope-2-270m-pt](https://huggingface.co/google/gemma-scope-2-270m-pt).
- The Pile ([Gao et al., 2020](https://arxiv.org/abs/2101.00027)), read from [`monology/pile-uncopyrighted`](https://huggingface.co/datasets/monology/pile-uncopyrighted): no licence is granted for its text; rights remain with the original authors.
- Programs run in [RustPython](https://github.com/RustPython/RustPython) (MIT) through [`wasm-safe-eval`](https://github.com/mivanit/wasm-safe-eval), which ships a built copy of it with the Python standard library (PSF License) inside; both licence texts are installed with that package as `THIRD_PARTY_NOTICES.txt`.
- The paper's dataset states its own terms on its [card](https://huggingface.co/datasets/mivanitskiy/clm-data-v1).

## Citation

Please cite this work as

```bibtex
@misc{ivanitskiy2026cyborglm,
  title        = {Cyborg Language Models},
  author       = {Ivanitskiy, Michael and Hu, Nathan and Sharkey, Lee},
  year         = {2026},
  month        = dec,
  howpublished = {Blog post},
  url          = {https://miv.name/clm}
}
```
