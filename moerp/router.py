"""Router lens and physical gate reconstruction.

Two router families appear in the studied models:
  * Qwen3: softmax over the router logits; top-k on the raw logits.
  * DeepSeek-style (Moonlight, Instella): sigmoid scores plus a per-expert
    correction bias for selection, with optional group-limited top-k
    (n_group groups, keep the topk_group groups with the largest sum of their
    two best scores). Mixing weights use the unbiased sigmoid, renormalized.
All top-k choices use a stable argsort, so ties go to the lower expert ID.

The router lens applies a later layer's router to an earlier hidden state:
    lens_logits = RMSNorm_target(h_source) @ (W_target * gamma_target).T
(raw logits, no correction bias), where gamma is the target layer's
post-attention RMSNorm weight.
"""
import numpy as np
from scipy.special import expit, softmax


def is_softmax_router(model):
    """True for Qwen-style softmax routers (the source switches on the model name)."""
    return model.startswith('Qwen')


# from 代码/step_hidden_geometry_v1.py
def geometry_from_config(config):
    """Group-limited routing parameters from a Hugging Face config dict."""
    return dict(n_group=config.get('n_group', 1), topk_group=config.get('topk_group', 1),
                norm_eps=config['rms_norm_eps'])


# from 代码/step_hidden_geometry_v1.py and 代码/step_features_v1.py
def folded_router(gate_weight, norm_weight):
    """W * gamma: the router matrix with the RMSNorm scale folded in, [E, hidden]."""
    return gate_weight*norm_weight[None]


# from 代码/step_features_v1.py (norm_hook)
def router_lens(h_source, folded_target, eps):
    """Raw lens logits of the target router applied to source hidden states.

    h_source [n, hidden] is the pre-RMSNorm residual entering the source MoE
    layer; folded_target = W_target * gamma_target [E, hidden]; eps is the target
    RMSNorm epsilon. Works on numpy arrays or torch tensors.
    """
    try:
        import torch
        if isinstance(h_source, torch.Tensor):
            x = h_source.float()
            z = x*torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            return torch.nn.functional.linear(z, folded_target.to(z))
    except ImportError:
        pass
    x = np.asarray(h_source, np.float32)
    z = x/np.sqrt(np.square(x).mean(-1, keepdims=True) + eps)
    return z @ np.asarray(folded_target, np.float32).T


# from 代码/step_hidden_fit_v1.py
def norm(q):
    """Floor at 1e-8 and renormalize to a distribution (float32)."""
    q = np.maximum(q, 1e-8).astype(np.float32)
    return q/q.sum(-1, keepdims=True)


# from 代码/step_hidden_fit_v1.py
def gate(g, k, model, bias, n_group=1, topk_group=1):
    """Physical gate from logits g [n, E].

    Returns (mixing distribution q, selection score, group mask, hard top-k
    indicator). Experts outside the kept groups get selection score -1e6.
    """
    if is_softmax_router(model):
        q = softmax(g, axis=-1)
        choice = g
        mask = np.ones_like(g, dtype=bool)
    else:
        s = expit(g)
        q = s/np.maximum(s.sum(-1, keepdims=True), 1e-20)
        choice = s + bias
        grouped = choice.reshape(len(g), n_group, -1)
        gs = np.sort(grouped, axis=-1)[..., -2:].sum(-1)
        gi = np.argsort(-gs, axis=-1, kind='stable')[:, :topk_group]
        gm = np.zeros_like(gs, dtype=bool)
        np.put_along_axis(gm, gi, True, axis=-1)
        mask = np.broadcast_to(gm[..., None], grouped.shape).reshape(g.shape)
        choice = np.where(mask, choice, -1e6)
    ix = np.argsort(-choice, axis=1, kind='stable')[:, :k]
    hard = np.zeros_like(g)
    np.put_along_axis(hard, ix, 1, axis=1)
    return q.astype(np.float32), choice.astype(np.float32), mask, hard


# from 结果/10-逐步预测上限/analyze.py (native_current)
def native_topk(logits, model, bias, k, n_group=1, topk_group=1):
    """Deterministic native selection used for the N = 0 fork target.

    Same rule as gate(), except that experts in dropped groups get score 0
    (the source's convention); tie order cannot change rho or Recall* at N = 0.
    """
    score = logits if is_softmax_router(model) else expit(logits) + bias
    if n_group > topk_group:
        grouped = score.reshape(len(score), n_group, -1)
        gs = np.sort(grouped, axis=-1)[..., -2:].sum(-1)
        selected = np.argsort(-gs, axis=-1, kind='stable')[:, :topk_group]
        mask = np.zeros(gs.shape, bool)
        np.put_along_axis(mask, selected, True, -1)
        score = np.where(np.repeat(mask, grouped.shape[-1], axis=-1), score, 0)
    return np.argsort(-score, axis=-1, kind='stable')[:, :k]


# from 代码/step_sig5_v1.py (physical)
def physical(g, model, bias, k):
    """Selection score and hard top-k indicator without group limiting (lens path)."""
    choice = g if is_softmax_router(model) else expit(g) + bias
    ids = np.argsort(-choice, axis=-1, kind='stable')[:, :k]
    y = np.zeros((*ids.shape[:-1], g.shape[-1]), np.float32)
    np.put_along_axis(y, ids.astype(int), 1., -1)
    return choice, y


# from 代码/step_hidden_fit_v1.py (inclusion); equals 代码/step_sig5_v1.py when mask is None
def inclusion(choice, k, factor=1., mask=None):
    """Soft top-k inclusion probabilities that sum to k over allowed experts.

    Finds a threshold by 20 bisection steps so that
    sum_e sigmoid((choice_e - threshold)/scale) = k, with
    scale = factor * std(choice over allowed experts).
    """
    if mask is None:
        mask = np.ones(choice.shape, bool)
    if mask.all():
        scale = np.std(np.where(mask, choice, np.nan), axis=-1, keepdims=True)
    else:
        scale = np.nanstd(np.where(mask, choice, np.nan), axis=-1, keepdims=True)
    scale = np.maximum(scale*factor, 1e-5)
    lo = np.where(mask, choice, np.inf).min(-1) - 20*scale[:, 0]
    hi = np.where(mask, choice, -np.inf).max(-1) + 20*scale[:, 0]
    for _ in range(20):
        mid = (lo+hi)/2
        p = expit((choice - mid[:, None])/scale)*mask
        above = p.sum(-1) > k
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return (expit((choice - ((lo+hi)/2)[:, None])/scale)*mask).astype(np.float32)


# from 代码/step_hidden_fit_v1.py
def calibrated_gate(g, y, k, model, bias, n_group, topk_group, selection):
    """Pick the inclusion temperature factor in (0.25, 0.5, 1, 2) by MSE on the
    selection rows, then return (inclusion, mixing q, hard top-k, info)."""
    q, ch, mask, hard = gate(g, k, model, bias, n_group, topk_group)
    factors = (.25, .5, 1., 2.)
    losses = [float(np.square(inclusion(ch[selection], k, v, mask[selection]) - y[selection]).mean())
              for v in factors]
    chosen = factors[int(np.argmin(losses))]
    return inclusion(ch, k, chosen, mask), q, hard, dict(factor=chosen, selection_mse=min(losses))
