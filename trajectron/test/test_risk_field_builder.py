import os
import sys

import torch

TRAJECTRON_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from model.components.risk_field_builder import RiskFieldBuilder


def test_sanitize_replaces_nonfinite_values_and_clamps():
    builder = RiskFieldBuilder(0.4, 0.4, 0.2)
    value = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.2, 1.2])

    result = builder.sanitize(value)

    assert torch.isfinite(result).all()
    assert torch.equal(result, torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0]))


def test_build_node_risk_uses_component_weights():
    builder = RiskFieldBuilder(0.4, 0.4, 0.2)

    result = builder.build_node_risk(
        torch.tensor([0.5, 1.0]),
        torch.tensor([0.25, 1.0]),
        torch.tensor([1.0, 1.0]))

    assert torch.allclose(result, torch.tensor([0.5, 1.0]))


def test_build_edge_risk_averages_endpoint_node_risks_without_edge_proximity():
    builder = RiskFieldBuilder(0.4, 0.4, 0.2, edge_proximity_weight=0.0)
    src = torch.tensor([0.2, 0.8], dtype=torch.float64)
    dst = torch.tensor(0.6, dtype=torch.float64)

    result = builder.build_edge_risk(src, dst, edge_proximity_risk=None)

    assert result.dtype == src.dtype
    assert result.device == src.device
    assert torch.allclose(result, torch.tensor([0.4, 0.7], dtype=torch.float64))


def test_component_normalization_divides_by_fixed_values_before_fusion():
    builder = RiskFieldBuilder(
        0.4,
        0.4,
        0.2,
        component_normalization='p95',
        component_norm_stats_source='fixed_config',
        semantic_norm_value=0.5,
        dynamic_norm_value=0.25,
        proximity_norm_value=2.0)

    result = builder.build_node_risk(
        torch.tensor([0.25]),
        torch.tensor([0.25]),
        torch.tensor([1.0]))

    assert torch.allclose(result, torch.tensor([0.7]), atol=1e-5)


def test_component_normalization_uses_safe_fallback_for_zero_norm_value():
    builder = RiskFieldBuilder(
        1.0,
        0.0,
        0.0,
        component_normalization='p95',
        semantic_norm_value=0.0)

    result = builder.build_node_risk(torch.tensor([0.5]), torch.tensor([0.0]), torch.tensor([0.0]))

    assert torch.isfinite(result).all()
    assert torch.allclose(result, torch.tensor([0.5]), atol=1e-5)
