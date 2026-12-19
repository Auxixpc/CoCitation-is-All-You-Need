"""Two independent uses of causal common-source evidence in Jittor CRAFT."""
import numpy as np
import jittor as jt

from Models.CRAFT.model import CRAFT
from Models.CRAFT.train import scores
from Models.CRAFT.experiment import map_unseen

SCALE = 100.0


def recency(history, half_life):
    """Position j is counted back from the last real event, ignoring right padding."""
    valid = history != 0
    if half_life == 0:
        return valid.astype('f')
    if half_life < 0:
        raise ValueError("Negative half-life")
    age = valid.sum(1, keepdims=True) - 1 - np.arange(history.shape[1])
    return (valid * np.exp2(-np.maximum(age, 0) / half_life)).astype('f')


class CoCRAFT(CRAFT):
    """Use the original CRAFT parameters. The additive bias applies to every head."""
    _prior = None

    def get_attention_mask(self, mask_a, mask_b):
        mask = super().get_attention_mask(mask_a, mask_b)
        if self._prior is None:
            return mask
        # Shape [batch, 1, candidate, position]. Keep padding masked even for
        # unseen node IDs that were mapped to 0 after the graph lookup.
        return jt.where(mask == 0, self._prior, mask)

    def logits(self, batch, terms, beta):
        if beta:
            self._prior = (beta * jt.log(1.0 + SCALE * terms)).unsqueeze(1)
        try:
            return scores(self, batch)
        finally:
            self._prior = None


class Candidates:
    """Share CRAFT passes and graph features within one batch of ablations."""
    def __init__(self, net, batch, terms):
        self.net = net
        self.history = batch['h']
        self.batch = dict(batch, h=map_unseen(batch['h'], net.n_nodes),
                          c=map_unseen(batch['c'], net.n_nodes))
        self.terms = jt.array(terms)
        self._logits = {}
        self._features = {}

    def logits(self, beta):
        if beta not in self._logits:
            self._logits[beta] = self.net.logits(self.batch, self.terms, beta)
        return self._logits[beta]

    def feature(self, half_life):
        if half_life not in self._features:
            weighted = self.terms
            if half_life:
                w = jt.array(recency(self.history, half_life)).unsqueeze(1)
                weighted = weighted * w
            self._features[half_life] = jt.log(1.0 + SCALE * weighted.sum(dim=2))
        return self._features[half_life]

    def score(self, beta=0, weight=0, half_life=0):
        z = self.logits(beta)
        return z + weight * self.feature(half_life) if weight else z
