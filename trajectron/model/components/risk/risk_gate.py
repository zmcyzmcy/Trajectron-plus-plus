import torch
import torch.nn as nn


class RiskGate(nn.Module):
    def __init__(self,
                 input_dim,
                 hidden_dim=16,
                 dropout=0.1,
                 init_bias=-2.0,
                 gate_type='sigmoid',
                 delta_scale=0.2,
                 zero_init=False):
        super(RiskGate, self).__init__()
        self.gate_type = str(gate_type or 'sigmoid').lower()
        self.delta_scale = float(delta_scale)
        if self.gate_type not in ('sigmoid', 'residual_tanh'):
            raise ValueError(f'Unsupported risk_gate_type: {gate_type}')
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )
        final_linear = self.net[-1]
        if self.gate_type == 'residual_tanh' and bool(zero_init):
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)
        else:
            nn.init.constant_(final_linear.bias, float(init_bias))

    def forward(self, risk_features):
        risk_features = torch.nan_to_num(risk_features, nan=0.0, posinf=1.0, neginf=0.0)
        risk_features = torch.clamp(risk_features, 0.0, 1.0)
        raw = self.net(risk_features).squeeze(-1)
        if self.gate_type == 'sigmoid':
            return torch.sigmoid(raw)
        delta = self.delta_scale * torch.tanh(raw)
        scale = 1.0 + delta
        return scale, delta
