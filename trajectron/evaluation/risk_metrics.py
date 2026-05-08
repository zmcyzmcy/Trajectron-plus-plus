import numpy as np


def compute_ade(predicted_trajs, gt_traj):
    error = np.linalg.norm(predicted_trajs - gt_traj, axis=-1)
    return np.mean(error, axis=-1)


def compute_fde(predicted_trajs, gt_traj):
    return np.linalg.norm(predicted_trajs[..., -1, :] - gt_traj[..., -1, :], axis=-1)


def compute_minade_minfde(predicted_trajs, gt_traj):
    ade = compute_ade(predicted_trajs, gt_traj)
    fde = compute_fde(predicted_trajs, gt_traj)
    return np.min(ade, axis=-1), np.min(fde, axis=-1)


def compute_high_risk_ade_fde(predicted_trajs, gt_traj, risk_score, threshold=0.5, best_of=True):
    """
    Computes HR-ADE / HR-FDE over agents whose AQM score exceeds threshold.

    Expected shapes:
    - predicted_trajs: [agents, samples, ph, 2] or [agents, ph, 2]
    - gt_traj: [agents, ph, 2]
    - risk_score: [agents]
    """
    predicted = np.asarray(predicted_trajs)
    gt = np.asarray(gt_traj)
    risk = np.asarray(risk_score)

    if predicted.ndim == 3:
        predicted = predicted[:, None]

    high_risk_mask = risk > threshold
    if not np.any(high_risk_mask):
        return np.nan, np.nan, high_risk_mask

    ade = compute_ade(predicted[high_risk_mask], gt[high_risk_mask, None])
    fde = compute_fde(predicted[high_risk_mask], gt[high_risk_mask, None])

    if best_of:
        ade = np.min(ade, axis=-1)
        fde = np.min(fde, axis=-1)

    return float(np.mean(ade)), float(np.mean(fde)), high_risk_mask
