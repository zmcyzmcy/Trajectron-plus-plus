import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..risk_field_builder import RiskFieldBuilder
from .risk_gate import RiskGate


class RiskEmbeddingMLP(nn.Module):
    def __init__(self, output_dim):
        super(RiskEmbeddingMLP, self).__init__()
        hidden_dim = max(int(output_dim), 4)
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, risk_score):
        return self.net(risk_score.detach().unsqueeze(-1))


class RiskAwareGraphAttention(nn.Module):
    """
    Risk-biased attention for target-centric Trajectron++ neighbor lists.

    For every target batch element, softmax is computed over that target's
    incoming source neighbors. The risk bias always uses source risk.
    """

    def __init__(self,
                 target_state_dim,
                 neighbor_state_dim,
                 hidden_dim,
                 bias_max=2.0,
                 gamma_init=-5.0,
                 use_risk_field=False,
                 field_beta=1.0,
                 risk_field_bias_mode='raw',
                 risk_bias_clip=0.1,
                 use_learnable_risk_gate=False,
                 risk_gate_mode='feature_only',
                 risk_gate_hidden_dim=16,
                 risk_gate_dropout=0.1,
                 risk_gate_init_bias=-2.0,
                 risk_gate_type='sigmoid',
                 risk_gate_delta_scale=0.2,
                 risk_gate_zero_init=False,
                 risk_gate_input_dim=4,
                 risk_fusion_mode='post_softmax_gating',
                 risk_factor_max=2.0):
        super(RiskAwareGraphAttention, self).__init__()
        self.target_proj = nn.Linear(target_state_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(neighbor_state_dim, hidden_dim)
        self.gamma_raw = nn.Parameter(torch.tensor(float(gamma_init)))
        self.bias_max = float(bias_max)
        self.use_risk_field = bool(use_risk_field)
        self.field_beta = float(field_beta)
        self.risk_field_bias_mode = str(risk_field_bias_mode or 'raw').lower()
        self.risk_bias_clip = float(risk_bias_clip)
        self.use_learnable_risk_gate = bool(use_learnable_risk_gate) and not self.use_risk_field
        self.risk_gate_mode = str(risk_gate_mode or 'feature_only').lower()
        self.risk_gate_type = str(risk_gate_type or 'sigmoid').lower()
        self.risk_gate_input_dim = int(risk_gate_input_dim)
        self.risk_fusion_mode = str(risk_fusion_mode or 'post_softmax_gating').lower()
        self.risk_factor_max = float(risk_factor_max)
        if self.risk_fusion_mode not in ('logit_add', 'post_softmax_gating'):
            raise ValueError(f'Unsupported risk_fusion_mode: {risk_fusion_mode}')
        self.risk_gate = None
        if self.use_learnable_risk_gate:
            self.risk_gate = RiskGate(
                input_dim=self.risk_gate_input_dim,
                hidden_dim=risk_gate_hidden_dim,
                dropout=risk_gate_dropout,
                init_bias=risk_gate_init_bias,
                gate_type=self.risk_gate_type,
                delta_scale=risk_gate_delta_scale,
                zero_init=risk_gate_zero_init)
        self.risk_field_builder = RiskFieldBuilder(0.0, 0.0, 0.0)
        self.warmup_ratio = 1.0
        self.last_debug = None
        self._warned_missing_target_risk = False

    @staticmethod
    def _component_for_batch(source_risk_components, name, batch_idx, source_risk):
        if not isinstance(source_risk_components, dict):
            return None
        values = source_risk_components.get(name, None)
        if values is None or batch_idx >= len(values) or values[batch_idx] is None:
            return None
        value = values[batch_idx].to(source_risk.device)
        value = torch.nan_to_num(value.detach(), nan=0.0, posinf=1.0, neginf=0.0).reshape(-1)
        if value.numel() != source_risk.numel():
            return None
        return torch.clamp(value, 0.0, 1.0)

    def _build_gate_features(self, source_risk, source_risk_components, batch_idx):
        source_risk = torch.nan_to_num(source_risk, nan=0.0, posinf=1.0, neginf=0.0)
        source_risk = torch.clamp(source_risk, 0.0, 1.0)
        semantic = self._component_for_batch(source_risk_components, 'semantic_score', batch_idx, source_risk)
        dynamic = self._component_for_batch(source_risk_components, 'dynamic_score', batch_idx, source_risk)
        proximity = self._component_for_batch(source_risk_components, 'proximity_score', batch_idx, source_risk)
        fallback_used = semantic is None or dynamic is None or proximity is None
        if fallback_used:
            features = source_risk.unsqueeze(-1)
            if self.risk_gate_input_dim > 1:
                pad = source_risk.new_zeros((source_risk.shape[0], self.risk_gate_input_dim - 1))
                features = torch.cat([features, pad], dim=-1)
        else:
            features = torch.stack([source_risk, semantic, dynamic, proximity], dim=-1)
        if features.shape[-1] != self.risk_gate_input_dim:
            raise RuntimeError(
                '[Risk Gate Shape Error] gate feature dimension mismatch: '
                f'features.shape={tuple(features.shape)}, expected_dim={self.risk_gate_input_dim}')
        return features, fallback_used

    def set_warmup_ratio(self, ratio):
        self.warmup_ratio = float(max(0.0, min(1.0, ratio)))

    @staticmethod
    def _expand_edge_risk(base_logit, edge_risk):
        if edge_risk.shape == base_logit.shape:
            return edge_risk
        try:
            return torch.broadcast_to(edge_risk, base_logit.shape)
        except RuntimeError as exc:
            raise RuntimeError(
                '[Risk Field Shape Error] attention logits and edge risk are not '
                f'broadcast-compatible: logits.shape={tuple(base_logit.shape)}, '
                f'edge_risk.shape={tuple(edge_risk.shape)}'
            ) from exc

    def forward(self,
                target_history,
                neighbor_histories,
                source_risk_scores,
                target_risk_scores=None,
                source_risk_components=None):
        device = target_history.device
        batch_size, timesteps = target_history.shape[:2]
        neighbor_dim = self.neighbor_proj.in_features

        combined = target_history.new_zeros((batch_size, timesteps, neighbor_dim))
        debug_alpha = []
        debug_source_risk = []
        debug_risk_bias = []
        debug_base_logits = []
        debug_field_bias = []
        debug_legacy_bias = []
        debug_gated_bias = []
        debug_risk_gate = []
        debug_risk_gate_scale = []
        debug_risk_gate_delta = []
        debug_risk_gate_features = []
        debug_total_added_bias = []
        debug_risk_factor = []
        debug_edge_risk = []
        debug_batch_index = []
        gate_feature_dim = self.risk_gate_input_dim if self.use_learnable_risk_gate else None
        gate_feature_fallback_used = False

        gamma = F.softplus(self.gamma_raw)
        beta_eff = self.field_beta * self.warmup_ratio

        for batch_idx, neighbors in enumerate(neighbor_histories):
            if len(neighbors) == 0:
                continue
            if isinstance(neighbors, torch.Tensor):
                neighbor_tensor = neighbors.to(device)
            else:
                neighbor_tensor = torch.stack(neighbors, dim=0).to(device)

            if source_risk_scores[batch_idx] is None:
                source_risk = neighbor_tensor.new_zeros(neighbor_tensor.shape[0])
            else:
                source_risk = source_risk_scores[batch_idx].to(device).detach()

            q_i = self.target_proj(target_history[batch_idx, -1])
            k_j = self.neighbor_proj(neighbor_tensor[:, -1])
            base_logit = (q_i.unsqueeze(0) * k_j).sum(dim=-1) / math.sqrt(k_j.shape[-1])

            edge_risk = None
            if self.use_risk_field:
                source_risk = self.risk_field_builder.sanitize(source_risk)
                if isinstance(target_risk_scores, torch.Tensor) and batch_idx < target_risk_scores.shape[0]:
                    target_risk = target_risk_scores[batch_idx].to(device).detach()
                    edge_risk = self.risk_field_builder.build_edge_risk(
                        source_risk,
                        target_risk,
                        edge_proximity_risk=None)
                else:
                    if not self._warned_missing_target_risk:
                        print('[Risk Field Warning] target_node_risk is unavailable in the current '
                              'attention path; endpoint averaging is degraded and edge_risk uses '
                              'source_node_risk only.')
                        self._warned_missing_target_risk = True
                    edge_risk = source_risk
                edge_risk = self._expand_edge_risk(base_logit, edge_risk)
                if not torch.isfinite(edge_risk).all():
                    raise RuntimeError('[Risk Field Error] edge_risk contains NaN or inf after sanitization.')
                if self.risk_field_bias_mode == 'centered':
                    edge_risk_centered = edge_risk - torch.mean(edge_risk)
                    risk_bias = beta_eff * edge_risk_centered
                    risk_bias = torch.clamp(risk_bias,
                                            -self.risk_bias_clip,
                                            self.risk_bias_clip)
                else:
                    risk_bias = beta_eff * edge_risk
                field_bias = risk_bias
                legacy_bias = torch.zeros_like(risk_bias)
                gated_bias = torch.zeros_like(risk_bias)
                legacy_bias_applied = False
            else:
                legacy_bias = gamma * source_risk
                legacy_bias = torch.clamp(legacy_bias, 0.0, self.bias_max)
                legacy_bias = self.warmup_ratio * legacy_bias
                field_bias = torch.zeros_like(legacy_bias)
                legacy_bias_applied = True
                if self.use_learnable_risk_gate:
                    gate_features, fallback_used = self._build_gate_features(
                        source_risk,
                        source_risk_components,
                        batch_idx)
                    gate_feature_fallback_used = gate_feature_fallback_used or bool(fallback_used)
                    if self.risk_gate_type == 'residual_tanh':
                        scale, delta = self.risk_gate(gate_features)
                        try:
                            scale = torch.broadcast_to(scale, legacy_bias.shape)
                            delta = torch.broadcast_to(delta, legacy_bias.shape)
                        except RuntimeError as exc:
                            raise RuntimeError(
                                '[Risk Gate Shape Error] attention logits, residual scale, and source risk are not '
                                f'broadcast-compatible: logits.shape={tuple(base_logit.shape)}, '
                                f'scale.shape={tuple(scale.shape)}, delta.shape={tuple(delta.shape)}, '
                                f'source_neighbor_risk.shape={tuple(source_risk.shape)}'
                            ) from exc
                        risk_bias = scale * legacy_bias
                        debug_risk_gate.append(scale.detach())
                        debug_risk_gate_scale.append(scale.detach())
                        debug_risk_gate_delta.append(delta.detach())
                    else:
                        gate = self.risk_gate(gate_features)
                        try:
                            gate = torch.broadcast_to(gate, legacy_bias.shape)
                        except RuntimeError as exc:
                            raise RuntimeError(
                                '[Risk Gate Shape Error] attention logits, gate, and source risk are not '
                                f'broadcast-compatible: logits.shape={tuple(base_logit.shape)}, '
                                f'gate.shape={tuple(gate.shape)}, '
                                f'source_neighbor_risk.shape={tuple(source_risk.shape)}'
                            ) from exc
                        risk_bias = gate * legacy_bias
                        debug_risk_gate.append(gate.detach())
                    gated_bias = risk_bias
                    debug_risk_gate_features.append(gate_features.detach())
                else:
                    risk_bias = legacy_bias
                    gated_bias = torch.zeros_like(legacy_bias)

            if self.risk_fusion_mode == 'post_softmax_gating':
                base_alpha = F.softmax(base_logit, dim=0)
                risk_factor = torch.clamp(
                    1.0 + risk_bias,
                    min=1e-6,
                    max=self.risk_factor_max)
                alpha = base_alpha * risk_factor
                alpha = alpha / torch.clamp(alpha.sum(dim=0, keepdim=True), min=1e-12)
            else:
                risk_factor = torch.ones_like(risk_bias)
                alpha = F.softmax(base_logit + risk_bias, dim=0)
            combined[batch_idx] = torch.sum(alpha.view(-1, 1, 1) * neighbor_tensor, dim=0)

            debug_alpha.append(alpha.detach())
            debug_source_risk.append(source_risk.detach())
            debug_risk_bias.append(risk_bias.detach())
            debug_base_logits.append(base_logit.detach())
            debug_field_bias.append(field_bias.detach())
            debug_legacy_bias.append(legacy_bias.detach())
            debug_gated_bias.append(gated_bias.detach())
            debug_total_added_bias.append(risk_bias.detach())
            debug_risk_factor.append(risk_factor.detach())
            if edge_risk is not None:
                debug_edge_risk.append(edge_risk.detach())
            debug_batch_index.append(batch_idx)

        self.last_debug = {
            'attention_weights': debug_alpha,
            'source_risk_score': debug_source_risk,
            'risk_bias': debug_risk_bias,
            'base_logits': debug_base_logits,
            'field_bias': debug_field_bias,
            'legacy_bias': debug_legacy_bias,
            'gated_bias': debug_gated_bias,
            'risk_gate': debug_risk_gate,
            'risk_gate_scale': debug_risk_gate_scale,
            'risk_gate_delta': debug_risk_gate_delta,
            'risk_gate_features': debug_risk_gate_features,
            'total_added_bias': debug_total_added_bias,
            'risk_factor': debug_risk_factor,
            'edge_risk': debug_edge_risk,
            'batch_index': debug_batch_index,
            'gamma': float(gamma.detach().cpu().item()),
            'risk_attention_beta_eff': float(beta_eff) if self.use_risk_field else None,
            'use_risk_field': self.use_risk_field,
            'legacy_bias_applied': legacy_bias_applied if len(debug_batch_index) > 0 else None,
            'use_learnable_risk_gate': self.use_learnable_risk_gate,
            'risk_gate_type': self.risk_gate_type,
            'risk_gate_feature_dim': gate_feature_dim,
            'risk_gate_feature_fallback_used': bool(gate_feature_fallback_used),
            'risk_fusion_mode': self.risk_fusion_mode,
            'risk_factor_max': self.risk_factor_max,
        }
        return combined
