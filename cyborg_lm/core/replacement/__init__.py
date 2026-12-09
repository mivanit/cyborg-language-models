"""Replace the residual stream at one layer with what programs predict.

The replacement writes ``sum over firing programs of a vector`` plus a bias,
optionally adds a readout of the token embeddings, and hands the result to the
rest of the model. It is initialised by least squares against the true residual
stream and then trained for one epoch so the model's output distribution stays
close (in KL) to the untouched model's.
"""
