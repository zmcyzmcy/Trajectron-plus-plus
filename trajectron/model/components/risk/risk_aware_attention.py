import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
                 gamma_init=0.0):
        super(RiskAwareGraphAttention, self).__init__()
        self.target_proj = nn.Linear(target_state_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(neighbor_state_dim, hidden_dim)
        self.gamma_raw = nn.Parameter(torch.tensor(float(gamma_init)))
        self.bias_max = float(bias_max)
        self.warmup_ratio = 1.0
        self.last_debug = None

    def set_warmup_ratio(self, ratio):
        self.warmup_ratio = float(max(0.0, min(1.0, ratio)))

    def forward(self, target_history, neighbor_histories, source_risk_scores):
        device = target_history.device
        batch_size, timesteps = target_history.shape[:2]
        neighbor_dim = self.neighbor_proj.in_features

        combined = target_history.new_zeros((batch_size, timesteps, neighbor_dim))
        debug_alpha = []
        debug_source_risk = []
        debug_risk_bias = []
        debug_batch_index = []

        gamma = F.softplus(self.gamma_raw)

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

            risk_bias = gamma * source_risk
            risk_bias = torch.clamp(risk_bias, 0.0, self.bias_max)
            risk_bias = self.warmup_ratio * risk_bias

            alpha = F.softmax(base_logit + risk_bias, dim=0)
            combined[batch_idx] = torch.sum(alpha.view(-1, 1, 1) * neighbor_tensor, dim=0)

            debug_alpha.append(alpha.detach())
            debug_source_risk.append(source_risk.detach())
            debug_risk_bias.append(risk_bias.detach())
            debug_batch_index.append(batch_idx)

        self.last_debug = {
            'attention_weights': debug_alpha,
            'source_risk_score': debug_source_risk,
            'risk_bias': debug_risk_bias,
            'batch_index': debug_batch_index,
            'gamma': float(gamma.detach().cpu().item()),
        }
        return combined
