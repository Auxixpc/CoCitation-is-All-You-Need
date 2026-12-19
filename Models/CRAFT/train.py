"""BPR update with candidate histories truncated strictly before the query."""
import numpy as np
import jittor as jt
from .model import CRAFT


def scores(model, batch):
    # h is a zero-padded recent history; c contains the candidate IDs.
    h, c, t, last = [np.asarray(batch[k]) for k in ("h", "c", "t", "last")]
    if (last >= t[:, None]).any():
        raise ValueError("Last interaction must be strictly earlier than the query")
    length = jt.array((h != 0).sum(1).astype("int32"))
    neighbors = jt.array(h)
    targets = jt.array(c)
    if model.dst_min_idx != 1:
        neighbors = (neighbors - model.dst_min_idx + 1).maximum(0)
        targets = targets - model.dst_min_idx + 1
    # Course CRAFT disables input-side time features.
    return model.forward(neighbors, length, jt.zeros_like(neighbors),
                         jt.array(t), targets, jt.array(last)).reshape(c.shape)


def train_step(model, optimizer, batch):
    model.train()
    if not np.any(batch["h"]):
        return None
    y = scores(model, batch)
    if y.shape[1] != 2:
        raise ValueError("BPR requires a positive and a negative")
    loss = model.loss_fct(y[:, 0], y[:, 1])
    optimizer.zero_grad()
    optimizer.step(loss)
    return float(loss.item())
