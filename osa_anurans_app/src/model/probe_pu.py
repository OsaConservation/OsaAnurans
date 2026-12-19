"""Species-wise positive-unlabeled objectives for frozen Perch inputs."""

import math

import torch
from torch.nn import functional as F

PU_SETTINGS = {
    "pool": "annotated-training-windows",
    "gamma": 0.55,
    "alpha": 1.0,
    "temperature_floor": 1e-6,
    "mix_beta": 0.3,
    "consistency_weight": 1.0,
}


def variational_loss(logits, positive, gamma=0.0):
    """Yuan et al. Eq. 7 on columns with at least one positive."""
    log_p = F.logsigmoid(logits)
    log_mean = torch.logsumexp(log_p, dim=0) - math.log(len(logits))
    positive_mean = log_p.masked_fill(~positive, 0).sum(0) / positive.sum(0)
    if gamma:
        log_mean = log_mean * (gamma * log_mean.detach()).exp()
    return (log_mean - positive_mean).sum()


def _consistency(model, inputs, logits, positive, active, pairs, beta):
    """Adapt the authors' input Mixup to embeddings. Keep pseudo-label gradients."""
    half = len(inputs) // 2
    if not half:
        return logits.new_zeros(())
    first = torch.as_tensor(pairs.permutation(half), device=inputs.device)
    shape = PU_SETTINGS["mix_beta"]
    weight = beta.beta(shape, shape)
    mixed = torch.lerp(inputs[-half:], inputs[first], weight)
    predicted = F.logsigmoid(model(mixed)[:, active])

    # Mix probabilities in log space to keep extreme negative logits finite.
    pseudo = F.logsigmoid(logits).masked_fill(positive, 0)
    target = torch.logaddexp(
        pseudo[first] + (math.log(weight) if weight else -math.inf),
        pseudo[-half:] + (math.log1p(-weight) if weight < 1 else -math.inf),
    )
    return (target - predicted).square().mean(0).sum()


def pu_loss(model, inputs, positive, objective, pairs, beta):
    active = positive.any(0)
    logits = model(inputs)[:, active]
    positive = positive[:, active]
    if objective == "vpu":
        return variational_loss(logits, positive)

    # The released PU-MLC loss detaches both temperature and rebalancing weights.
    temperature = logits.detach().std(dim=0, unbiased=False) * PU_SETTINGS["alpha"]
    temperature = temperature.clamp(PU_SETTINGS["temperature_floor"], 1.0)
    loss = variational_loss(logits / temperature, positive, PU_SETTINGS["gamma"])
    regularizer = _consistency(model, inputs, logits, positive, active, pairs, beta)
    return loss + PU_SETTINGS["consistency_weight"] * regularizer
