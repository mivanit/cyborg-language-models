"""Bare-bones cyborg language models.

The pipeline, in reading order:

1. ``data``, ``model``: token windows, and a frozen transformer with its SAE.
2. ``collect``: sparse SAE activations over the windows.
3. ``programs``: what a program is, the sandbox that runs one, how well it
   predicts its latent, and which one is kept.
4. ``explainers``: three ways to get programs. ``lists`` fits unigram and
   bigram token-list programs for each latent; ``llm`` (path A) and ``swarm``
   (path B) have Python programs written by a language model, or by agents
   working against a scoring server.
5. ``replacement``: train program write directions, with an optional readout
   from token embeddings, to stand in for the residual stream.
6. ``results``: how well programs predict latents, and what the swap costs.
7. ``stages``: the run directory, and which stage reads and writes which file.
"""
