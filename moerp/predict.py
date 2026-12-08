"""Load trained routing predictors and run them.

A released head is one folder with two files:

    config.json         architecture, feature recipe, source model, held-out scores
    model.safetensors   the weights (state_dict keys of the training code, float32)

Load one from a local folder or from the Hugging Face Hub:

    from moerp.predict import RoutingPredictor
    head = RoutingPredictor.from_pretrained('path/to/Qwen3-Instruct-2507/tf1-N2')
    head = RoutingPredictor.from_pretrained('DaizeDong/moe-routing-predictors', subfolder='Qwen3-Instruct-2507/tf1-N2')
    head = RoutingPredictor.from_pretrained('DaizeDong/moe-routing-predictors/Qwen3-Instruct-2507/tf1-N2')

Build its inputs from the frozen MoE model and predict:

    capture = FeatureCapture(lm)(token_ids, head)              # one forward pass
    inputs = head.inputs(capture, positions, prompt_length)    # positions are absolute token indices
    p = head.predict(inputs)                                    # [positions, L, E] probabilities

p[i, l, e] is the probability that expert e of MoE layer l is selected for the
token at positions[i] + N, where N is the head's horizon (config["horizon"]).

Head types (config["head_type"]) and the code each one is copied from:

    stream        predictors/stream_heads.py Predictor: MLP, TF1 and TF2 over full hidden states
    searched      predictors/arch_search.py Architecture: the selected N=1 search winner
    student       predictors/distill.py Student: linear, mlp8, mlp16, tf32, last32, last64
    linear_stack  predictors/linear_stack.py ridge probes, family mixes and meta stack,
                  stored as a small graph of numpy operations (see LinearStack)

The torch modules below repeat the training architectures line for line, so a
state_dict saved by the training scripts loads without renaming.

config.json fields:

    format             "moerp-head"
    format_version     1
    head_type          one of the four types above
    name               head name, e.g. "tf1", "arch", "mlp8", "stack_all"
    horizon            N served by this folder
    horizons           horizons present in the weights, in head order (default [1, 2, 4, 16])
    best               true for the frozen best head of the blog post at this model and N
    dims               {"H", "L", "E", "k"} and, for KV memory, {"K", "V"}
    moe_layers         decoder indices of the MoE layers, in router order
    hidden_layers      all decoder indices (searched heads with non-nl3 sources)
    architecture       type-specific settings (see each class)
    features           {"source_layers", "context", "top50", "memory"} or the student
                       and linear-stack input recipe
    source_model       {"short_name", "repo", "revision"}
    evaluation         held-out TEST-fork scores: {"kappa", "captured_share", "rho_matched",
                       "brier", "recall_1k", ...}; null until the exporter fills them

Requires torch and safetensors; from_pretrained on a Hub repo also needs
huggingface_hub. FeatureCapture needs a Hugging Face transformers model.
"""
import json
import math
from pathlib import Path

import numpy as np

NS = (1, 2, 4, 16)
STUDENT_SEED = 20261109
FORMAT = 'moerp-head'
FORMAT_VERSION = 1


try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError('moerp.predict needs torch and safetensors: pip install -e ".[predict]"') from e


# ---------------------------------------------------------------- architectures
# from predictors/stream_heads.py (Predictor)
class StreamHead(nn.Module):
    def __init__(self, H, sources, L, E, k, arch, width=256, context=32, horizons=NS):
        super().__init__()
        self.H, self.sources, self.L, self.E = H, sources, L, E
        self.k, self.arch, self.context = k, arch, context
        self.project = nn.Linear(sources*(H+1), width)
        self.position = nn.Parameter(torch.zeros(context, width)) if arch != 'mlp' else None
        if arch == 'mlp':
            self.body = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU())
        else:
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                width, 4, width*2, dropout=0., activation='gelu', batch_first=True,
                norm_first=True), num_layers=int(arch[-1]), enable_nested_tensor=False)
        self.heads = nn.ModuleList([nn.Linear(width, L*E) for _ in horizons])
        for head in self.heads:
            nn.init.normal_(head.weight, std=.005)
            nn.init.constant_(head.bias, float(np.log((k/E)/(1-k/E))))

    def forward(self, features, horizon=None):
        if self.arch == 'mlp':
            features = features[:, -1:]
        x = features.float().reshape(*features.shape[:-1], self.sources, self.H)
        rms = x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        x = torch.cat((x/rms, rms.log()), dim=-1).flatten(-2)
        if self.arch == 'mlp':
            h = self.body(self.project(x[:, -1]))
        else:
            h = self.project(x)+self.position[None, -x.shape[1]:]
            mask = torch.ones(h.shape[1], h.shape[1], device=h.device, dtype=torch.bool).triu(1)
            h = self.body(h, mask=mask)[:, -1]
        if horizon is not None:
            return self.heads[horizon](h).reshape(-1, self.L, self.E)
        return torch.stack([head(h).reshape(-1, self.L, self.E) for head in self.heads], dim=1)


# from predictors/arch_search.py (source_layers, selected_layers)
def source_layers(layers, mode):
    if mode == 'last':
        return []
    if mode in ('four', 'nl3'):
        selected = set(layers[len(layers)*j//4] for j in (1, 2, 3))
        if mode == 'nl3':
            selected.add(layers[-1])
        return sorted(selected)
    if mode == 'all':
        return list(layers)
    return list(layers[::int(mode[5:])])


def selected_layers(info, mode):
    domain = info['layers'] if mode == 'nl3' else info.get('hidden_layers', info['layers'])
    return source_layers(domain, mode)


# from predictors/arch_search.py (Architecture)
class SearchedHead(nn.Module):
    def __init__(self, spec, info):
        super().__init__()
        self.spec, self.info = spec, info
        self.scount = len(selected_layers(info, spec['source']))+1+int(spec['top50'])
        w = spec['width']; H = info['H']; L = info['L']; E = info['E']
        self.project = nn.Linear(self.scount*(H+1), w)
        self.position = nn.Parameter(torch.zeros(spec['context'], w)) if spec['depth'] else None
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, spec['heads'], w*2,
            dropout=0., activation='gelu', batch_first=True, norm_first=True),
            spec['depth'], enable_nested_tensor=False) if spec['depth'] else nn.Sequential(nn.GELU(), nn.Linear(w, w), nn.GELU())
        self.head = nn.Linear(w, L*E)
        nn.init.normal_(self.head.weight, std=.005)
        nn.init.constant_(self.head.bias, math.log((info['k']/E)/(1-info['k']/E)))
        self.memories = spec['memory'].split('+') if spec['memory'] != 'none' else []
        if self.memories:
            self.layer_query = nn.Parameter(torch.zeros(L, w)); nn.init.normal_(self.layer_query, std=.01)
            self.keys = nn.ModuleDict(); self.values = nn.ModuleDict(); self.norm = nn.LayerNorm(w)
            for name in self.memories:
                kd, vd = (E, E) if name == 'router' else (info['K'], info['V'])
                self.keys[name] = nn.Linear(kd, w); self.values[name] = nn.Linear(vd, w)
            self.memory_head = nn.Linear(w, E)
            nn.init.zeros_(self.memory_head.weight); nn.init.zeros_(self.memory_head.bias)

    def forward(self, x, memories=None):
        if self.spec['depth'] == 0:
            x = x[:, -1:]
        x = x.float().reshape(*x.shape[:-1], self.scount, self.info['H'])
        rms = x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        x = torch.cat((x/rms, rms.log()), -1).flatten(-2)
        if self.spec['depth']:
            z = self.project(x)+self.position[None, -x.shape[1]:]
            mask = torch.ones(z.shape[1], z.shape[1], device=z.device, dtype=torch.bool).triu(1)
            h = self.body(z, mask=mask)[:, -1]
        else:
            h = self.body(self.project(x[:, -1]))
        out = self.head(h).reshape(-1, self.info['L'], self.info['E'])
        if self.memories:
            query = h[:, None]+self.layer_query[None]
            accum = torch.zeros_like(query)
            for name in self.memories:
                key, value = memories[name]
                key, value = key.float(), value.float()
                if name == 'router':
                    key = key.softmax(-1); value = value.softmax(-1)
                kk, vv = self.keys[name](key), self.values[name](value)
                score = torch.einsum('blw,bclw->blc', query, kk)/math.sqrt(query.shape[-1])
                accum = accum+torch.einsum('blc,bclw->blw', score.softmax(-1), vv)
            out = out+self.memory_head(self.norm(query+accum))
        return out


# from predictors/distill.py (AmortStudent)
class AmortStudent(nn.Module):
    def __init__(self, cfg, arch):
        super().__init__()
        self.L, self.E, self.k = (cfg[n] for n in ('L', 'E', 'k'))
        self.arch = arch
        D = 3 if arch == 'linear' else 16
        if arch == 'mlp':
            self.w1 = nn.Parameter(torch.randn(self.L, self.E, 3, D)*.2)
            self.b1 = nn.Parameter(torch.zeros(self.L, self.E, D))
        self.w = nn.Parameter(torch.zeros(4, self.L, self.E, D))
        self.b = nn.Parameter(torch.full((4, self.L, self.E), float(np.log((self.k/self.E)/(1-self.k/self.E)))))

    def forward(self, x, horizon=None):
        x = x.float()
        if self.arch == 'mlp':
            x = F.gelu((x[..., None]*self.w1).sum(-2)+self.b1)
        if horizon is not None:
            return (x*self.w[horizon]).sum(-1)+self.b[horizon]
        return (x[:, None]*self.w).sum(-1)+self.b


# from predictors/distill.py (Student)
class StudentHead(nn.Module):
    def __init__(self, cfg, name):
        super().__init__()
        self.name = name
        self.cfg = cfg
        L, E, k = (cfg[n] for n in ('L', 'E', 'k'))
        self.L, self.E = L, E
        if name in ('linear', 'mlp16'):
            self.amort = AmortStudent(cfg, 'linear' if name == 'linear' else 'mlp')
        elif name == 'mlp8':
            self.amort = AmortStudent(cfg, 'mlp')
            self.amort.w1 = nn.Parameter(self.amort.w1.detach()[..., :8].clone())
            self.amort.b1 = nn.Parameter(self.amort.b1.detach()[..., :8].clone())
            self.amort.w = nn.Parameter(self.amort.w.detach()[..., :8].clone())
        elif name == 'tf32':
            self.project = nn.Linear(E*3, 32)
            self.layer = nn.Parameter(torch.zeros(L, 32))
            self.position = nn.Parameter(torch.zeros(8, 32))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.,
                activation='gelu', norm_first=True, batch_first=True), 1, enable_nested_tensor=False)
            self.heads = nn.ModuleList(nn.Linear(32, E) for _ in NS)
        else:
            D = int(name[4:])
            self.project = nn.Linear(D+1, 64)
            self.body = nn.Sequential(nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.heads = nn.ModuleList(nn.Linear(64, L*E) for _ in NS)
        if hasattr(self, 'heads'):
            for h in self.heads:
                nn.init.normal_(h.weight, std=.005)
                nn.init.constant_(h.bias, math.log((k/E)/(1-k/E)))

    def forward(self, x, z=None, horizon=None):
        if hasattr(self, 'amort'):
            return self.amort(x[:, -1], horizon)
        if self.name == 'tf32':
            B, C, L, E, D = x.shape
            h = self.project(x.float().permute(0, 2, 1, 3, 4).flatten(-2))
            h = h+self.layer[None, :, None]+self.position[None, None, -C:]
            h = h.reshape(B*L, C, 32)
            mask = torch.ones(C, C, dtype=torch.bool, device=x.device).triu(1)
            h = self.body(h, mask=mask)[:, -1].reshape(B, L, 32)
        else:
            D = int(self.name[4:])
            inp = torch.cat((z[:, :D], z[:, -1:]), -1).float()
            h = self.body(self.project(inp))
        if horizon is not None:
            return self.heads[horizon](h).reshape(-1, self.L, self.E)
        return torch.stack([v(h).reshape(-1, self.L, self.E) for v in self.heads], 1)


# from predictors/distill.py (history, projection_matrix)
def route_history(route, E):
    """Generated routes [T, L, k] -> [T, L, E, 3]: one-hot route and EMAs with alpha 2/9 and 2/33.

    Step t includes only the generated routes through t, never the prompt.
    """
    from scipy.signal import lfilter
    truth = np.zeros((*route.shape[:2], E), np.float32)
    np.put_along_axis(truth, route.astype(int), 1., -1)
    values = [truth]
    for alpha in (np.float32(2/9), np.float32(2/33)):
        values.append(lfilter(np.array([alpha], np.float32), np.array([1, -(1-alpha)], np.float32), truth, axis=0))
    return np.stack(values, axis=-1).astype(np.float16)


def projection_matrix(H):
    value = np.random.default_rng(STUDENT_SEED).choice([-1., 1.], size=(H, 64)).astype(np.float32)
    return torch.from_numpy(value/np.float32(np.sqrt(64)))


# ---------------------------------------------------------------- linear stack
class LinearStack:
    """The fitted linear stack of predictors/linear_stack.py as a graph of numpy operations.

    config["architecture"] = {
        "inputs": {name: {"per_layer": bool, "layer_axis": int}},  # layer_axis defaults to 1
        "graph": [{"name", "op", "inputs": [...], ...attributes}, ...],
        "output": "stack_all",
    }
    The same graph runs for every horizon and MoE layer; its parameters are the
    tensors "N{N}.layer{j}.{node}.{param}". An input reference "name" reads
    features[name] (sliced at layer j when per_layer); "name[i]" further takes
    index i along the axis after the batch axis. Operations, each returning [B, E]:

        ridge      clip(((concat(inputs) - mean) / std) @ weights + intercept, 0, 1)
        mix        clip(intercept + sum_i weights[i] * (input_i - intercept), 0, 1)
        linear     input @ matrix, clipped to [0, 1] when "clip" is true
        combine    sum_i coefficients[i] * input_i
        clip       clip(input, 0, 1)
        topk_mask  one-hot of the router's top-k (attributes k, router "softmax" or
                   "sigmoid", n_group, topk_group; optional parameter bias), as select()
    """

    def __init__(self, config, tensors):
        self.config = config
        self.arch = config['architecture']
        self.tensors = {k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()}
        self.L, self.E = config['dims']['L'], config['dims']['E']

    def _input(self, ref, features, j):
        name, index = ref, None
        if ref.endswith(']'):
            name, index = ref[:-1].split('[')
            index = int(index)
        spec = self.arch['inputs'][name]
        x = np.asarray(features[name], dtype=np.float64)
        if spec.get('per_layer', True):
            x = np.take(x, j, axis=spec.get('layer_axis', 1))
        if index is not None:
            x = x[:, index]
        return x

    def _param(self, N, j, node, param, default=None):
        value = self.tensors.get(f'N{N}.layer{j}.{node}.{param}')
        if value is None and default is None:
            raise KeyError(f'missing tensor N{N}.layer{j}.{node}.{param}')
        return default if value is None else value

    def _topk(self, raw, node, bias, k):
        if node.get('router', 'softmax') == 'softmax':
            choice = raw
        else:
            choice = 1/(1+np.exp(-raw))+bias
        ng, tg = node.get('n_group', 1), node.get('topk_group', 1)
        if ng > tg:
            groups = choice.reshape(*choice.shape[:-1], ng, -1)
            gs = np.sort(groups, axis=-1)[..., -2:].sum(-1)
            ix = np.argsort(-gs, axis=-1, kind='stable')[..., :tg]
            mask = np.zeros_like(gs, dtype=bool); np.put_along_axis(mask, ix, True, axis=-1)
            choice = np.where(np.repeat(mask, groups.shape[-1], axis=-1), choice, -1e6)
        top = np.argsort(-choice, axis=-1, kind='stable')[..., :k]
        out = np.zeros(raw.shape, np.float64)
        np.put_along_axis(out, top, 1., axis=-1)
        return out

    def layer(self, features, N, j):
        env = {}
        for node in self.arch['graph']:
            name, op = node['name'], node['op']
            args = [env[r] if r in env else self._input(r, features, j) for r in node.get('inputs', [])]
            p = lambda param, default=None: self._param(N, j, name, param, default)  # noqa: E731
            if op == 'ridge':
                X = np.concatenate(args, axis=-1)
                out = np.clip((X-p('mean'))/p('std')@p('weights')+p('intercept'), 0, 1)
            elif op == 'mix':
                b = p('intercept')
                out = np.broadcast_to(b, args[0].shape).copy()
                for c, a in zip(p('weights'), args):
                    out += c*(a-b)
                out = np.clip(out, 0, 1)
            elif op == 'linear':
                out = args[0]@p('matrix')
                if node.get('clip', False):
                    out = np.clip(out, 0, 1)
            elif op == 'combine':
                out = sum(c*a for c, a in zip(p('coefficients'), args))
            elif op == 'clip':
                out = np.clip(args[0], 0, 1)
            elif op == 'topk_mask':
                out = self._topk(args[0], node, p('bias', np.zeros(self.E)), node.get('k', self.config['dims']['k']))
            else:
                raise ValueError(f'unknown linear-stack op {op!r}')
            env[name] = out
        return env[self.arch['output']]

    def __call__(self, features, N):
        return np.stack([self.layer(features, N, j) for j in range(self.L)], axis=1).astype(np.float32)


# ---------------------------------------------------------------- feature capture
def find_moe_layers(model):
    """(decoder index, router module) for every MoE layer; as predictors/common.py."""
    out = []
    for i, layer in enumerate(model.model.layers):
        gate = getattr(layer.mlp, 'gate', None)
        if gate is not None and hasattr(gate, 'weight') and gate.weight.shape[0] in (64, 128, 256):
            out.append((i, gate))
    return out


def step_cache():
    """DynamicCache that also answers the pre-4.56 get_usable_length call; as predictors/common.py.

    The pinned Moonlight and Instella remote code still uses that API.
    """
    from transformers.cache_utils import DynamicCache

    class StepCache(DynamicCache):
        def get_usable_length(self, new_seq_length, layer_idx=0):
            return self.get_seq_length(layer_idx)
    return StepCache()


class FeatureCapture:
    """Hooks a frozen Hugging Face MoE model and records what the heads read, for every position.

    One full teacher-forced forward pass per sequence, with the hooks of
    predictors/stream_heads.py and predictors/arch_search.py:
      hidden[l]  input of post_attention_layernorm of decoder layer l (pre-MLP residual)
      final      last hidden state after the final norm
      expected   top-50 next-token probability-weighted input embedding (not renormalized)
      routes     selected experts [T, L, k] of every MoE layer
      router     raw router logits [T, L, E] (only when a head reads router memory)
      K, V       head-averaged keys and values [T, L, d] of the MoE decoder layers (KV memory)
    Values are stored in FP16 as in training. The training scripts ran the same
    forward in chunks of 256 tokens with a KV cache; results match up to kernel rounding.
    """

    def __init__(self, lm):
        self.lm = lm
        self.gates = find_moe_layers(lm)
        self.layers = [l for l, _ in self.gates]
        self.H = lm.config.hidden_size
        self.E = self.gates[0][1].weight.shape[0]
        self.k = lm.config.num_experts_per_tok
        self.want, self.want_router = set(), False
        self.hidden, self.routes, self.router = {}, {}, {}
        for l in range(len(lm.model.layers)):
            lm.model.layers[l].post_attention_layernorm.register_forward_pre_hook(self._hidden_hook(l))
        for j, (_, gate) in enumerate(self.gates):
            gate.register_forward_hook(self._route_hook(j))

    def _hidden_hook(self, layer):
        def hook(mod, args):
            if layer in self.want:
                self.hidden[layer] = args[0].reshape(-1, self.H).detach().half().cpu()
        return hook

    def _route_hook(self, j):
        def hook(mod, args, output):
            if isinstance(output, tuple):
                ids = output[0].reshape(-1, self.k)
            else:
                ids = output.reshape(-1, self.E).float().softmax(-1).topk(self.k, dim=-1).indices
            self.routes[j] = ids.detach().to(torch.int64).cpu()
            if self.want_router:
                x = args[0].reshape(-1, self.H)
                bias = getattr(mod, 'bias', None)
                if hasattr(mod, 'e_score_correction_bias'):
                    raw = F.linear(x.float(), mod.weight.float(), None if bias is None else bias.float())
                else:
                    raw = F.linear(x, mod.weight, bias)
                self.router[j] = raw.detach().half().cpu()
        return hook

    @staticmethod
    def _cache_pair(cache, layer):
        if hasattr(cache, 'layers'):
            obj = cache.layers[layer]
            return obj.keys, obj.values
        if hasattr(cache, 'key_cache'):
            return cache.key_cache[layer], cache.value_cache[layer]
        return cache[layer][0], cache[layer][1]

    def __call__(self, token_ids, head=None, hidden_layers=None, memory='none', chunk=256):
        if head is not None:
            hidden_layers, memory = head.hidden_layers(), head.memory()
        self.want = set(hidden_layers or [])
        self.want_router = 'router' in memory
        self.hidden.clear(); self.routes.clear(); self.router.clear()
        net = self.lm
        emb = net.model.embed_tokens.weight
        ids = torch.tensor([list(token_ids)], device=emb.device)
        with torch.inference_mode():
            res = net.model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=step_cache(), use_cache=True)
            final = res.last_hidden_state[0]
            expected = []
            for s in range(0, final.shape[0], chunk):
                h = final[s:s+chunk]
                top = net.lm_head(h.to(net.lm_head.weight.device)).float().softmax(-1).topk(50, dim=-1)
                expected.append((emb[top.indices.to(emb.device)].float()*top.values.to(emb.device)[..., None]).sum(1).half().cpu())
            out = dict(hidden=dict(self.hidden), final=final.detach().half().cpu(), expected=torch.cat(expected),
                       routes=torch.stack([self.routes[j] for j in range(len(self.layers))], 1).numpy(),
                       layers=list(self.layers), E=self.E, k=self.k, H=self.H)
            if self.want_router:
                out['router'] = torch.stack([self.router[j] for j in range(len(self.layers))], 1)
            if 'kv' in memory:
                kl, vl = [], []
                for layer in self.layers:
                    k, v = self._cache_pair(res.past_key_values, layer)
                    kl.append(k[0].float().mean(0).half().cpu()); vl.append(v[0].float().mean(0).half().cpu())
                out['K'], out['V'] = torch.stack(kl, 1), torch.stack(vl, 1)
        self.want, self.want_router = set(), False
        return out


# ---------------------------------------------------------------- loading
def _resolve(path_or_repo, subfolder=None, revision=None):
    path = Path(path_or_repo)
    if path.exists():
        folder = path/subfolder if subfolder else path
    else:
        parts = str(path_or_repo).strip('/').split('/')
        if len(parts) > 2:
            repo, sub = '/'.join(parts[:2]), '/'.join(parts[2:])
            subfolder = f'{sub}/{subfolder}' if subfolder else sub
        else:
            repo = str(path_or_repo)
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError(f'{path_or_repo!r} is not a local folder; loading from the Hub needs '
                              'pip install huggingface_hub') from e
        patterns = [f'{subfolder}/config.json', f'{subfolder}/model.safetensors'] if subfolder else ['config.json', 'model.safetensors']
        root = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))
        folder = root/subfolder if subfolder else root
    if not (folder/'config.json').exists() or not (folder/'model.safetensors').exists():
        raise FileNotFoundError(f'{folder} needs config.json and model.safetensors')
    return folder


def build(config):
    """The untrained torch module (or LinearStack shell) that config describes."""
    kind, d, a = config['head_type'], config['dims'], config.get('architecture', {})
    horizons = tuple(config.get('horizons', NS))
    if kind == 'stream':
        sources = len(config['features']['source_layers'])+2
        return StreamHead(d['H'], sources, d['L'], d['E'], d['k'], a['arch'],
                          width=a.get('width', 256), context=a.get('context', 32), horizons=horizons)
    if kind == 'searched':
        info = dict(d, layers=config['moe_layers'], hidden_layers=config.get('hidden_layers', config['moe_layers']))
        return SearchedHead(a['spec'], info)
    if kind == 'student':
        return StudentHead(dict(d), a['name'])
    if kind == 'linear_stack':
        return None
    raise ValueError(f'unknown head_type {kind!r}')


class RoutingPredictor:
    """A trained routing head: config plus weights, with input building and prediction."""

    def __init__(self, config, net=None, tensors=None, device='cpu'):
        if config.get('format') != FORMAT or config.get('format_version') != FORMAT_VERSION:
            raise ValueError(f'not a {FORMAT} v{FORMAT_VERSION} config')
        self.config = config
        self.kind = config['head_type']
        self.horizon = int(config['horizon'])
        self.horizons = tuple(config.get('horizons', NS))
        self.device = torch.device(device)
        self.net = net.to(self.device).eval() if net is not None else None
        self.tensors = tensors
        self.stack = LinearStack(config, tensors) if self.kind == 'linear_stack' else None
        self._projection = None

    @classmethod
    def from_pretrained(cls, path_or_repo, subfolder=None, revision=None, device='cpu'):
        """Load from a local folder, a Hub repo plus subfolder, or 'owner/repo/sub/folder'."""
        from safetensors.torch import load_file
        folder = _resolve(path_or_repo, subfolder, revision)
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        tensors = load_file(str(folder/'model.safetensors'))
        if config['head_type'] == 'linear_stack':
            return cls(config, tensors={k: v.numpy() for k, v in tensors.items()}, device=device)
        net = build(config)
        projection = tensors.pop('projection', None)
        net.load_state_dict({k: v.float() for k, v in tensors.items()})
        head = cls(config, net=net, device=device)
        if projection is not None:
            head._projection = projection.float()
        return head

    def save_pretrained(self, folder):
        save_pretrained(folder, self.config, self.net if self.net is not None else self.tensors,
                        projection=self._projection)

    # ---- what to capture
    def source_layers(self):
        """Decoder layers whose pre-MLP hidden state the head reads, in feature order."""
        if self.kind == 'stream':
            return list(self.config['features']['source_layers'])
        if self.kind == 'searched':
            return selected_layers(self.net.info, self.net.spec['source'])
        return []

    def hidden_layers(self):
        return self.source_layers()

    def memory(self):
        return self.net.spec['memory'] if self.kind == 'searched' else 'none'

    def projection(self):
        if self._projection is None:
            self._projection = projection_matrix(self.config['dims']['H'])
        return self._projection

    # ---- inputs
    def inputs(self, capture, positions, prompt_length=0):
        """Head inputs at absolute token positions from a FeatureCapture result.

        Students read only generated tokens: every position must be >= prompt_length.
        Linear stacks read the family inputs of predictors/linear_stack.py prepare,
        which FeatureCapture does not build; pass those to predict() directly.
        """
        positions = np.asarray(positions, dtype=np.int64)
        if self.kind in ('stream', 'searched'):
            if self.kind == 'stream':
                context, top50 = self.net.context if self.net.arch != 'mlp' else 1, True
            else:
                spec = self.net.spec
                context, top50 = (spec['context'] if spec['depth'] else 1), spec['top50']
            blocks = [capture['hidden'][l] for l in self.source_layers()]+[capture['final']]
            if top50:
                blocks.append(capture['expected'])
            table = torch.cat(blocks, -1)
            windows = torch.as_tensor(np.maximum(0, positions[:, None]+np.arange(1-context, 1)))
            out = dict(x=table[windows])
            memory = self.memory()
            if 'router' in memory:
                a = capture['router'][windows]; out.setdefault('memory', {})['router'] = (a, a)
            if 'kv' in memory:
                out.setdefault('memory', {})['kv'] = (capture['K'][windows], capture['V'][windows])
            return out
        if self.kind == 'student':
            rel = positions-prompt_length
            if (rel < 0).any():
                raise ValueError('student heads predict only at generated positions (>= prompt_length)')
            hist = route_history(capture['routes'][prompt_length:], self.config['dims']['E'])
            windows = np.maximum(0, rel[:, None]+np.arange(-7, 1))
            final = capture['final'][torch.as_tensor(positions)].float()
            rms = final.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            z = torch.cat(((final / rms) @ self.projection(), rms.log()), -1).half()
            return dict(x=torch.from_numpy(hist[windows]), z=z)
        raise ValueError('linear_stack inputs are the family arrays of predictors/linear_stack.py; pass them to predict()')

    # ---- prediction
    def logits(self, inputs, horizon=None):
        """Raw logits [B, L, E] for torch heads."""
        N = self.horizon if horizon is None else int(horizon)
        if N not in self.horizons and self.kind != 'searched':
            raise ValueError(f'horizon {N} not in {self.horizons}')
        if self.kind == 'searched' and N != self.horizon:
            raise ValueError(f'this searched head serves only N={self.horizon}')
        if not isinstance(inputs, dict):
            inputs = dict(x=inputs)
        to = lambda t: torch.as_tensor(t).to(self.device)  # noqa: E731
        x = to(inputs['x'])
        with torch.inference_mode():
            if self.kind == 'stream':
                return self.net(x, horizon=self.horizons.index(N))
            if self.kind == 'searched':
                memory = {k: (to(a), to(b)) for k, (a, b) in inputs.get('memory', {}).items()}
                return self.net(x, memory or None)
            z = inputs.get('z')
            return self.net(x, None if z is None else to(z), horizon=NS.index(N))

    def predict(self, inputs, horizon=None, batch_size=64):
        """Activation probabilities [B, L, E] at t+N for every input row (float32 numpy)."""
        N = self.horizon if horizon is None else int(horizon)
        if self.kind == 'linear_stack':
            return self.stack(inputs, N)
        if not isinstance(inputs, dict):
            inputs = dict(x=inputs)
        B = len(inputs['x'])
        out = []
        for s in range(0, B, batch_size):
            part = {k: (v[s:s+batch_size] if k != 'memory' else {m: (a[s:s+batch_size], b[s:s+batch_size]) for m, (a, b) in v.items()})
                    for k, v in inputs.items()}
            out.append(self.logits(part, N).sigmoid().float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.config['dims']['L'], self.config['dims']['E']), np.float32)

    def top_experts(self, inputs, budget=None, horizon=None):
        """Indices [B, L, budget] of the most likely experts (budget defaults to k)."""
        p = self.predict(inputs, horizon)
        budget = budget or self.config['dims']['k']
        return np.argsort(-p, axis=-1, kind='stable')[..., :budget]

    def __repr__(self):
        src = self.config.get('source_model', {}).get('short_name', '?')
        return f'RoutingPredictor({self.kind} {self.config.get("name")}, model={src}, N={self.horizon})'


def save_pretrained(folder, config, weights, projection=None):
    """Write config.json and model.safetensors. weights is a torch module, a state_dict or a dict of arrays."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(config, format=FORMAT, format_version=FORMAT_VERSION)
    if hasattr(weights, 'state_dict'):
        weights = weights.state_dict()
    tensors = {k: torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v).detach().float().contiguous().clone()
               for k, v in weights.items()}
    if projection is not None:
        tensors['projection'] = torch.as_tensor(projection).float().contiguous()
    save_file(tensors, str(folder/'model.safetensors'), metadata=dict(format=FORMAT, head_type=config['head_type']))
    (folder/'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return folder
