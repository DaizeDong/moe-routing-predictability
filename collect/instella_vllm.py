# from 代码/instella_vllm.py (unchanged apart from this line)
"""vLLM (0.10.1) implementation of Instella-MoE (DeepSeek-V3 MLA + gated attention + FarSkip residuals).

Matches modeling_instella_moe.py (HF, trust_remote_code) with farskip on for all layers,
attn_only_farskip = mlp_only_farskip = False:

  layer input is either a plain stream r (first layer, or after a dense layer) or a pair (r, r_nr)
  attention input : r      if plain, else r_nr   (r_nr = stream without the previous layer's routed output)
  MLP/MoE input   : r      (the stream *before* this layer's attention)
  res = r + attn(input_layernorm(attn_in))
  dense layer     : out = res + mlp(post_attention_layernorm(r))                (plain)
  MoE layer       : routed, shared = moe(post_attention_layernorm(r))
                    out = (res + routed + shared, res + shared)
  final           : norm(r)

Gated attention: o_proj(attn_out * sigmoid(gate_proj(x))), x = the normalized attention input.
Attention uses materialized K/V (vLLM MLA backends need kv_lora+rope = 576; Instella has 544).
Tensor parallel size 1 only (the 16B model fits one MI250X GCD).

Register before constructing LLM (and run with VLLM_ENABLE_V1_MULTIPROCESSING=0 so the
registration is visible to the engine core):
    from vllm import ModelRegistry
    ModelRegistry.register_model("InstellaMoEForCausalLM", "instella_vllm:InstellaMoEForCausalLM")
"""
from collections.abc import Iterable
from typing import Optional, Union

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.models import deepseek_v2 as dsv2
from vllm.sequence import IntermediateTensors


class GatedAttention(dsv2.DeepseekV2Attention):
    """Non-latent (materialized K/V) DeepSeek attention + sigmoid output gate.
    Instella's kv_lora_rank + qk_rope_head_dim = 544, which vLLM's MLA backends on gfx90a reject (576 only)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        prefix = kwargs.get("prefix", "")
        # named attn_gate (checkpoint: self_attn.gate_proj) so the MLP gate_proj->gate_up_proj
        # stacking rule in load_weights does not catch it
        self.attn_gate = ColumnParallelLinear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False,
                                              prefix=f"{prefix}.attn_gate")

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(hidden_states)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_a, _ = latent_cache.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        latent_cache = latent_cache.unsqueeze(1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_a))[0].view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_pe = latent_cache[:, :, self.kv_lora_rank:]
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
        q[..., self.qk_nope_head_dim:] = q_pe
        k = torch.empty_like(q)
        k[..., :self.qk_nope_head_dim] = k_nope
        k[..., self.qk_nope_head_dim:] = k_pe
        v = torch.nn.functional.pad(v, [0, self.qk_head_dim - self.v_head_dim], value=0).view(
            -1, self.num_local_heads * self.qk_head_dim)
        out = self.attn(q, k, v).view(-1, self.num_local_heads, self.qk_head_dim)[..., :self.v_head_dim].reshape(
            -1, self.num_local_heads * self.v_head_dim)
        out = out * torch.sigmoid(self.attn_gate(hidden_states)[0])
        return self.o_proj(out)[0]


class FarSkipLayer(dsv2.DeepseekV2DecoderLayer):  # subclass only to satisfy isinstance checks in the parent model
    def __init__(self, config, prefix: str, model_config, cache_config, quant_config, enable_eplb=False):
        nn.Module.__init__(self)
        layer_idx = int(prefix.split(".")[-1])
        self.layer_idx = layer_idx
        self.self_attn = GatedAttention(
            config=config, hidden_size=config.hidden_size, num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim, qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim, q_lora_rank=getattr(config, "q_lora_rank", None),
            kv_lora_rank=config.kv_lora_rank, rope_theta=getattr(config, "rope_theta", 10000),
            rope_scaling=getattr(config, "rope_scaling", None),
            max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
            cache_config=cache_config, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.is_moe = (config.n_routed_experts is not None and layer_idx >= config.first_k_dense_replace
                       and layer_idx % config.moe_layer_freq == 0)
        if self.is_moe:
            self.mlp = dsv2.DeepseekV2MoE(config=config, quant_config=quant_config, prefix=f"{prefix}.mlp",
                                          enable_eplb=enable_eplb)
        else:
            self.mlp = dsv2.DeepseekV2MLP(hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
                                          hidden_act=config.hidden_act, quant_config=quant_config,
                                          prefix=f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def moe_split(self, x):
        m = self.mlp
        shared = m.shared_experts(x)
        # fp32 router logits, as in the HF reference (DeepseekV3TopkRouter); top-k margins are tiny
        router_logits = torch.nn.functional.linear(x.float(), m.gate.weight.float())
        routed = m.experts(hidden_states=x, router_logits=router_logits) * m.routed_scaling_factor
        return routed, shared

    def forward(self, positions, r, r_nr):
        attn_in = r if r_nr is None else r_nr
        res = r + self.self_attn(positions, self.input_layernorm(attn_in))
        x = self.post_attention_layernorm(r)
        if not self.is_moe:
            return res + self.mlp(x), None
        routed, shared = self.moe_split(x)
        return res + routed + shared, res + shared


class InstellaMoEModel(nn.Module):  # plain module: the parent's @support_torch_compile wrapper is not wanted (eager only)
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vocab_size = config.vocab_size
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size,
                                                   quant_config=vllm_config.quant_config, prefix=f"{prefix}.embed_tokens")
        self.layers = nn.ModuleList([
            FarSkipLayer(config, f"{prefix}.layers.{i}", vllm_config.model_config, vllm_config.cache_config,
                         vllm_config.quant_config) for i in range(config.num_hidden_layers)])
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = None

    def get_input_embeddings(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        r = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        r_nr = None
        for layer in self.layers:
            r, r_nr = layer(positions, r, r_nr)
        return self.norm(r)


class InstellaMoEForCausalLM(dsv2.DeepseekV2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        orig = dsv2.DeepseekV2Model
        dsv2.DeepseekV2Model = InstellaMoEModel  # parent __init__ instantiates DeepseekV2Model(...)
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            dsv2.DeepseekV2Model = orig

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def rename(ws):
            for n, w in ws:
                yield n.replace("self_attn.gate_proj.", "self_attn.attn_gate."), w
        return super().load_weights(rename(weights))
