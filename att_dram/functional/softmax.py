import torch


def bg_softmax(scores, valid, c):
    """BG-local operation over the last (block token) axis only."""
    mask = valid.unsqueeze(-2)
    scores = scores.masked_fill(~mask, -torch.inf)
    m = scores.amax(-1)
    safe = m.masked_fill(~mask.any(-1), 0)
    e = torch.exp(scores - safe.unsqueeze(-1))
    w = e.half() if c.weight == 'fp16' else e
    return m, (w.float() if c.round_sum else e).sum(-1), w
