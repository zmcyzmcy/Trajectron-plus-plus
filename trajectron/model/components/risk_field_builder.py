import torch


class RiskFieldBuilder(object):
    """Build sanitized node and edge risks for the discrete risk field."""

    def __init__(self,
                 semantic_weight,
                 dynamic_weight,
                 proximity_weight,
                 edge_proximity_weight=None,
                 eps=1e-6,
                 component_normalization='none',
                 component_norm_stats_source='fixed_config',
                 semantic_norm_value=None,
                 dynamic_norm_value=None,
                 proximity_norm_value=None):
        self.semantic_weight = float(semantic_weight)
        self.dynamic_weight = float(dynamic_weight)
        self.proximity_weight = float(proximity_weight)
        self.edge_proximity_weight = (
            None if edge_proximity_weight is None else float(edge_proximity_weight)
        )
        self.eps = float(eps)
        self.component_normalization = str(component_normalization or 'none').lower()
        self.component_norm_stats_source = str(component_norm_stats_source or 'fixed_config')
        self.semantic_norm_value = self._safe_norm_value(semantic_norm_value)
        self.dynamic_norm_value = self._safe_norm_value(dynamic_norm_value)
        self.proximity_norm_value = self._safe_norm_value(proximity_norm_value)

    @staticmethod
    def _safe_norm_value(value):
        if value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if value > 0.0 else None

    @staticmethod
    def sanitize(x):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        return torch.clamp(x, 0.0, 1.0)

    def _normalize_component(self, x, norm_value):
        x = self.sanitize(x)
        if self.component_normalization in ('none', ''):
            return x
        if self.component_normalization not in ('p90', 'p95'):
            raise ValueError(
                'risk_component_normalization must be one of "none", "p90", or "p95"; '
                f'got {self.component_normalization!r}'
            )
        if self.component_norm_stats_source != 'fixed_config':
            raise ValueError(
                'risk_component_norm_stats_source currently supports only "fixed_config"; '
                f'got {self.component_norm_stats_source!r}'
            )
        denominator = self.eps + (1.0 if norm_value is None else float(norm_value))
        return self.sanitize(x / denominator)

    def normalize_components(self, semantic_risk, dynamic_risk, proximity_risk):
        return (
            self._normalize_component(semantic_risk, self.semantic_norm_value),
            self._normalize_component(dynamic_risk, self.dynamic_norm_value),
            self._normalize_component(proximity_risk, self.proximity_norm_value),
        )

    def build_node_risk_with_components(self, semantic_risk, dynamic_risk, proximity_risk):
        semantic_norm, dynamic_norm, proximity_norm = self.normalize_components(
            semantic_risk,
            dynamic_risk,
            proximity_risk)
        semantic_contribution = self.semantic_weight * semantic_norm
        dynamic_contribution = self.dynamic_weight * dynamic_norm
        proximity_contribution = self.proximity_weight * proximity_norm
        node_risk = self.sanitize(
            semantic_contribution + dynamic_contribution + proximity_contribution
        )
        return node_risk, {
            'semantic_risk_normalized': semantic_norm,
            'dynamic_risk_normalized': dynamic_norm,
            'proximity_risk_normalized': proximity_norm,
            'weighted_semantic_contribution': semantic_contribution,
            'weighted_dynamic_contribution': dynamic_contribution,
            'weighted_proximity_contribution': proximity_contribution,
        }

    def build_node_risk(self, semantic_risk, dynamic_risk, proximity_risk):
        node_risk, _ = self.build_node_risk_with_components(
            semantic_risk,
            dynamic_risk,
            proximity_risk)
        return node_risk

    def build_edge_risk(self, src_node_risk, dst_node_risk, edge_proximity_risk=None):
        src_node_risk = self.sanitize(src_node_risk)
        dst_node_risk = self.sanitize(dst_node_risk)
        edge_risk = 0.5 * (src_node_risk + dst_node_risk)
        if edge_proximity_risk is not None:
            edge_weight = 0.0 if self.edge_proximity_weight is None else self.edge_proximity_weight
            edge_risk = edge_risk + edge_weight * self.sanitize(edge_proximity_risk)
        return self.sanitize(edge_risk)
