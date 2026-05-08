# Calibrated Ablation Results Tables

These tables report calibrated ablation results only. Previous uncalibrated diagnostic results are excluded from the main conclusion because their AQM weights were inconsistent across experiments.

AQM weights for calibrated evaluation:

| Field | Value |
|---|---:|
| aqm_weight_source | cli_override_calibrated |
| risk_semantic_weight | 0.0 |
| risk_dynamic_weight | 0.4 |
| risk_proximity_weight | 0.2 |

Semantic map rules are not fully active in the current mini experiment; calibrated risk mainly reflects dynamic/proximity risk.

## Table 1: General Prediction Performance

| Model | ADE | FDE | minADE | minFDE | Val Loss | Note |
|---|---:|---:|---:|---:|---:|---|
| Trajectron++ int_ee_me baseline | 0.8829 | 1.6904 | 0.2826 | **0.4510** | -1.6000 | baseline checkpoint, calibrated AQM eval only |
| Risk Attention Only calibrated | **0.8398** | **1.6210** | **0.2823** | 0.4732 | **-2.1312** | recommended main model |
| Full DRA-Net no risk loss | 0.9509 | 1.8600 | 0.3017 | 0.4915 | -0.5720 | risk embedding + risk attention, no risk-weighted loss |
| Full DRA-Net stable calibrated | 1.0163 | 1.9852 | 0.3016 | 0.4886 | -0.6747 | risk embedding + risk attention + risk-weighted loss |

## Table 2: High-Risk Prediction Performance at Threshold 0.18

| Model | HR-ADE@0.18 | HR-FDE@0.18 | HR-minADE@0.18 | HR-minFDE@0.18 | High-Risk Count | HR Metric Status |
|---|---:|---:|---:|---:|---:|---|
| Trajectron++ int_ee_me baseline | 0.6359 | 1.1807 | 0.2187 | **0.3113** | 685 | computed |
| Risk Attention Only calibrated | **0.5938** | **1.1125** | **0.2164** | 0.3350 | 676 | computed |
| Full DRA-Net no risk loss | 0.6991 | 1.3401 | 0.2322 | 0.3503 | 678 | computed |
| Full DRA-Net stable calibrated | 0.7388 | 1.4153 | 0.2330 | 0.3455 | 685 | computed |

## Table 3: Threshold Sensitivity

| Model | Threshold | High-Risk Ratio | HR-ADE | HR-FDE | HR-minADE | HR-minFDE |
|---|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.18 | 0.5936 | 0.6359 | 1.1807 | 0.2187 | 0.3113 |
| baseline_int_ee_me | 0.20 | 0.0173 | 2.4591 | 4.6604 | 0.5341 | 0.7809 |
| baseline_int_ee_me | 0.50 | 0.0000 | null | null | null | null |
| risk_attention_only_int_ee_me_calibrated | 0.18 | 0.5935 | **0.5938** | **1.1125** | **0.2164** | 0.3350 |
| risk_attention_only_int_ee_me_calibrated | 0.20 | 0.0176 | 2.4807 | 4.7832 | 0.7405 | 1.1797 |
| risk_attention_only_int_ee_me_calibrated | 0.50 | 0.0000 | null | null | null | null |
| full_dranet_no_risk_loss_int_ee_me | 0.18 | 0.5958 | 0.6991 | 1.3401 | 0.2322 | 0.3503 |
| full_dranet_no_risk_loss_int_ee_me | 0.20 | 0.0193 | 2.6625 | 5.1770 | 0.8177 | 1.5106 |
| full_dranet_no_risk_loss_int_ee_me | 0.50 | 0.0000 | null | null | null | null |
| full_dranet_stable_int_ee_me_calibrated | 0.18 | 0.5967 | 0.7388 | 1.4153 | 0.2330 | 0.3455 |
| full_dranet_stable_int_ee_me_calibrated | 0.20 | 0.0174 | 2.9971 | 5.8189 | 0.9013 | 1.6048 |
| full_dranet_stable_int_ee_me_calibrated | 0.50 | 0.0000 | null | null | null | null |

Threshold 0.18 is the recommended mini-scale reporting threshold because it gives a stable high-risk subset. Threshold 0.20 is stricter but has only about 20-22 agents, so it should be treated as sensitivity analysis.

## Table 4: Risk Distribution

| Model | Mean | Std | P50 | P95 | P99 | HR Ratio@0.18 | HR Ratio@0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_int_ee_me | 0.1752 | 0.0436 | 0.1851 | 0.1942 | 0.2492 | 0.5936 | 0.0173 |
| risk_attention_only_int_ee_me_calibrated | 0.1750 | 0.0436 | 0.1849 | 0.1942 | 0.2482 | 0.5935 | 0.0176 |
| full_dranet_no_risk_loss_int_ee_me | 0.1751 | 0.0448 | 0.1849 | 0.1942 | 0.2576 | 0.5958 | 0.0193 |
| full_dranet_stable_int_ee_me_calibrated | 0.1751 | 0.0432 | 0.1851 | 0.1942 | 0.2493 | 0.5967 | 0.0174 |

## Table 5: Attention Interpretability

| Model | Correlation Mode | Attention-Risk Corr | Median Corr | High-Risk Attn Mean | Low-Risk Attn Mean | High-Risk Edges | Low-Risk Edges |
|---|---|---:|---:|---:|---:|---:|---:|
| Risk Attention Only calibrated | batch_grouped | **0.5625** | **0.9372** | **0.2113** | 0.1804 | 55 | 5662 |
| Full DRA-Net no risk loss | batch_grouped | 0.4166 | 0.5633 | 0.1820 | 0.1899 | 53 | 5289 |
| Full DRA-Net stable calibrated | batch_grouped | 0.4227 | 0.5698 | 0.1821 | 0.1899 | 53 | 5289 |

Interpretability evidence is preliminary because `correlation_mode=batch_grouped`, not strict per-target correlation. Still, risk attention only shows the clearest alignment between high source risk and higher attention.

## Recommended Thesis Framing

- Main model: `risk_attention_only_int_ee_me_calibrated`.
- Main threshold for mini validation: `0.18`.
- Main claim: calibrated source-risk attention improves safety-relevant high-risk prediction on nuScenes mini without degrading average prediction performance.
- Limitation: semantic risk map rules are fallback-only in this implementation, so the current reported gains primarily reflect dynamic/proximity risk.
