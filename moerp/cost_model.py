"""Peak roofline cost model for routed-MoE decode steps with expert offloading.

All numbers are theoretical peak estimates (BF16, routed experts only; no
attention, KV cache, shared experts or copy contention), never measurements.
One expert is a SwiGLU FFN with hidden size h and expert width f:
    expert bytes S = 3 * h * f * 2          (three BF16 matrices)
    weight-read time alpha = S / HBM bandwidth
    FLOP time beta = 6 * h * f / peak FLOPS per token
    load time t_load = S / link bandwidth   (one expert copy)

Profiles: one MI250X GCD (1.6 TB/s HBM, 191.5 TFLOPS BF16) behind a 25 GB/s
host link, a 50 GB/s single Infinity Fabric link or 200 GB/s over the four
same-package links, plus a hypothetical H200 at 25 GB/s. Sources for the
MI250X figures: the AMD MI250X product page and MI200 datasheet, and AMD lab
notes on Infinity Fabric affinity.
"""
import numpy as np

# from 代码/step_cost_mi250_v1.py
PROFILES = {
    'h200_host25': dict(hbm=4.8e12, flops=989.4e12, link=25e9,
                        scope='hypothetical H200, host-to-device 25 GB/s assumed effective'),
    'mi250x_xgmi50': dict(hbm=1.6e12, flops=191.5e12, link=50e9,
                          scope='one MI250X GCD, one IF link, peer-GPU weights, theoretical unidirectional peak'),
    'mi250x_xgmi200': dict(hbm=1.6e12, flops=191.5e12, link=200e9,
                           scope='one MI250X GCD, same-OAM four IF links, peer-GPU weights, theoretical unidirectional peak'),
    'mi250x_host25': dict(hbm=1.6e12, flops=191.5e12, link=25e9,
                          scope='one MI250X GCD, host-to-device 25 GB/s assumed effective, transport-controlled comparison'),
}
# The cache replays use the three MI250X links only.
LINKS = tuple(p for p in PROFILES if p.startswith('mi250x'))
MI250X_HBM = 1.6e12
MI250X_FLOPS = 191.5e12


# from 代码/step_cost_mi250_v1.py
def model_dims(model):
    """Hidden size, expert width, top-k and MoE layer count of the five chat models."""
    qwen = model.startswith('Qwen')
    return dict(hidden=2048, width=768 if qwen else 1408, k=8 if qwen else 6, layers=48 if qwen else 26)


# from 代码/step_cost_mi250_v1.py
def expert_bytes(hidden, width):
    return 3*hidden*width*2


# from 代码/step_cost_mi250_v1.py
def roofline(profile, hidden, width, k, layers):
    """Per-expert and per-step roofline times (seconds) for one profile."""
    p = PROFILES[profile]
    S = expert_bytes(hidden, width)
    alpha = S/p['hbm']
    beta = 6*hidden*width/p['flops']
    layer = k*(alpha+beta)
    return dict(expert_bytes=S, k=k, layers=layers, alpha_seconds=alpha, beta_seconds=beta,
                layer_seconds=layer, step_seconds=layers*layer, t_load_seconds=S/p['link'])


# from 代码/step_cost_mi250_v1.py
def breakeven_precision(recall, k, t_load, window_seconds):
    """Prefetch precision p* above which prefetching within window W pays off.

    p* = 1 / (1 + W / (recall * k * t_load)), where W is N decode steps ahead
    (N * step_seconds) or d layers ahead within a step (d * layer_seconds).
    """
    return 1/(1 + window_seconds/(recall*k*t_load))


# from 代码/prefetch12_final_replay.py (base) and 代码/prefetch12v4_run.py
def step_compute_ms(asize, active, hidden, width, layers, k):
    """Roofline compute time per batched decode step (ms) on one MI250X GCD.

    asize [steps, L] is the number of distinct experts touched per layer
    (each read once from HBM), active [steps] the number of live requests;
    FLOPs scale with active * L * k expert evaluations.
    """
    S = expert_bytes(hidden, width)
    return (S/MI250X_HBM*np.asarray(asize).sum(-1)
            + 6*hidden*width/MI250X_FLOPS*np.asarray(active)*layers*k)*1000


# from 代码/prefetch12_final_replay.py (evaluate)
def load_ms(expert_bytes_, profile):
    """Time to copy one expert over the profile's link, in ms."""
    return expert_bytes_/PROFILES[profile]['link']*1000
