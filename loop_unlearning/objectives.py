"""The losses used for TOFU. Depths are independent until the final average."""

import torch
from torch.nn import functional as F

from .tofu import IGNORE_INDEX


def next_token_nll(logits, labels):
    """Return [batch, time - 1] NLLs. Ignored targets contribute zero."""
    return F.cross_entropy(
        logits[:, :-1].float().transpose(1, 2),
        labels[:, 1:],
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )


def stage_one(nll, labels, exit_pdf, entropy_weight=0.05):
    """Expected token loss under Ouro's trainable exit probabilities, minus entropy.

    nll has shape [batch, time - 1, loops]. The gate at position t applies
    to the token predicted at t+1. Mask the entropy term on the same positions.
    """
    prob = exit_pdf[:, :-1].float()
    entropy = -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)
    target = labels[:, 1:].ne(IGNORE_INDEX)
    loss = (nll * prob).sum(dim=-1) - entropy_weight * entropy
    return (loss * target).sum() / target.sum()


def token_mean(nll, labels):
    """Average across all valid tokens, then across supervised depths."""
    return nll.sum(dim=(0, 1)).mean() / labels[:, 1:].ne(IGNORE_INDEX).sum()


def npo(policy_logp, reference_logp, beta=0.1):
    """Inputs are *sums* of answer log-probabilities, shaped [batch, depths]."""
    if policy_logp.shape != reference_logp.shape:
        raise ValueError("NPO requires an original score for every example and depth")
    change = policy_logp - reference_logp.detach()
    return (-2 / beta) * F.logsigmoid(-beta * change).mean()


def simnpo(nll, labels, beta=4.5, delta=2.0):
    """Use per-answer mean NLL in place of NPO's difference of sums."""
    lengths = labels[:, 1:].ne(IGNORE_INDEX).sum(dim=1, keepdim=True)
    return (-2 / beta) * F.logsigmoid(beta * (nll.sum(dim=1) / lengths - delta)).mean()


def forget_loss(method, nll, labels, *, beta, delta, reference_logp=None):
    """A [batch, time - 1, depths] NLL tensor suffices for all logit objectives."""
    if method == "npo":
        if reference_logp is None:
            raise ValueError("Missing the original model's answer log-probabilities")
        return npo(-nll.sum(dim=1), reference_logp, beta)
    if method == "simnpo":
        return simnpo(nll, labels, beta, delta)
    if method == "graddiff":
        return -token_mean(nll, labels)
    raise ValueError(f"Unknown logit objective {method!r}")


def steering_vector(width, seed, coefficient=2.0):
    """Draw once per seed, without advancing the training sampler's RNG."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    vector = torch.rand((1, 1, width), generator=generator, device="cpu")
    return coefficient * (vector / vector.norm())


def activation_loss(states, target, labels):
    """RMU uses unshifted answer positions and gives examples equal weight."""
    squared = (states.float() - target.detach().float()).square().mean(dim=-1)
    mask = labels.ne(IGNORE_INDEX)
    return ((squared * mask).sum(dim=-1) / mask.sum(dim=-1)).mean()
