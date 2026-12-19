import numpy as np
import jittor as jt
from .train import scores


def reciprocal_rank(scores, positive=0):
    scores = np.asarray(scores)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite matrix of candidate scores")
    pos = scores[np.arange(len(scores)), positive, None]
    rank = 1 + (scores > pos).sum(1) + 0.5 * ((scores == pos).sum(1) - 1)
    return 1.0 / rank


def test(model, batches):
    model.eval()
    with jt.no_grad():
        return float(np.concatenate([reciprocal_rank(scores(model, b).numpy())
                                     for b in batches]).mean())
