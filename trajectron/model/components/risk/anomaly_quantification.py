import torch


class AnomalyQuantificationModule(object):
    """
    Rule-based risk scoring for target-centric Trajectron++ batches.

    The module intentionally does not inherit nn.Module because v1 has no trainable
    state and should not participate in backpropagation.
    """

    def __init__(self, hyperparams, node_type=None):
        self.hyperparams = hyperparams
        self.node_type = node_type
        self.last_debug = dict()

    @staticmethod
    def _node_type_name(node_type):
        return getattr(node_type, 'name', str(node_type))

    def _threshold(self, agent_type, vehicle_key, pedestrian_key, default):
        agent_name = self._node_type_name(agent_type).upper()
        key = vehicle_key if agent_name == 'VEHICLE' else pedestrian_key
        return float(self.hyperparams.get(key, default))

    def semantic_risk(self, histories, map_patches=None, agent_type=None):
        # TODO: Connect exact nuScenes drivable-area/lane/crosswalk semantics once
        # map channel meanings are passed through the preprocessing pipeline.
        return histories.new_zeros(histories.shape[0])

    def _empty_stats(self, name):
        return {
            f'{name}_min': None,
            f'{name}_max': None,
            f'{name}_mean': None,
            f'{name}_std': None,
            f'{name}_nonfinite_count': 0,
        }

    def _component_stats(self, name, score, nonfinite_count=0):
        stats = self._empty_stats(name)
        if not isinstance(score, torch.Tensor) or score.numel() == 0:
            stats[f'{name}_nonfinite_count'] = int(nonfinite_count)
            return stats
        finite_score = score.detach().float().reshape(-1)
        finite_score = finite_score[torch.isfinite(finite_score)]
        stats[f'{name}_nonfinite_count'] = int(nonfinite_count)
        if finite_score.numel() == 0:
            return stats
        stats[f'{name}_min'] = float(torch.min(finite_score).item())
        stats[f'{name}_max'] = float(torch.max(finite_score).item())
        stats[f'{name}_mean'] = float(torch.mean(finite_score).item())
        stats[f'{name}_std'] = float(torch.std(finite_score, unbiased=False).item())
        return stats

    def _sanitize_component(self, name, score, batch_size, device, dtype):
        if not isinstance(score, torch.Tensor):
            score = torch.zeros(batch_size, device=device, dtype=dtype)
        else:
            score = score.to(device=device, dtype=dtype).reshape(-1)
            if score.numel() != batch_size:
                padded = torch.zeros(batch_size, device=device, dtype=dtype)
                keep = min(batch_size, score.numel())
                if keep > 0:
                    padded[:keep] = score[:keep]
                score = padded

        nonfinite_mask = ~torch.isfinite(score)
        nonfinite_count = int(nonfinite_mask.sum().detach().cpu().item())
        if nonfinite_count > 0:
            print(f'[Risk Warning] {self._node_type_name(self.node_type)} {name} contains '
                  f'{nonfinite_count} non-finite values; replacing with safe defaults.')
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
        score = torch.clamp(score, 0.0, 1.0)
        return score, self._component_stats(name, score, nonfinite_count)

    def dynamic_risk(self, histories, agent_type=None):
        batch_size = histories.shape[0]
        histories = torch.nan_to_num(histories, nan=0.0, posinf=0.0, neginf=0.0)
        risk = histories.new_zeros(batch_size)

        if histories.shape[-1] >= 6:
            acc = histories[..., 4:6]
            acc_mag = torch.linalg.norm(acc, dim=-1).amax(dim=1)
            acc_threshold = self._threshold(agent_type,
                                            'vehicle_acc_threshold',
                                            'pedestrian_acc_threshold',
                                            4.0)
            acc_score = torch.relu(acc_mag - acc_threshold) / max(acc_threshold, 1e-6)
            risk = torch.maximum(risk, torch.clamp(acc_score, 0.0, 1.0))

            if histories.shape[1] > 1:
                jerk = acc[:, 1:] - acc[:, :-1]
                jerk_mag = torch.linalg.norm(jerk, dim=-1).amax(dim=1)
                jerk_threshold = self._threshold(agent_type,
                                                 'vehicle_jerk_threshold',
                                                 'pedestrian_jerk_threshold',
                                                 8.0)
                jerk_score = torch.relu(jerk_mag - jerk_threshold) / max(jerk_threshold, 1e-6)
                risk = torch.maximum(risk, torch.clamp(jerk_score, 0.0, 1.0))

        if histories.shape[-1] >= 8 and self._node_type_name(agent_type).upper() == 'VEHICLE':
            yaw_rate = histories[..., 7].abs().amax(dim=1)
            yaw_threshold = float(self.hyperparams.get('vehicle_yaw_rate_threshold', 0.7))
            yaw_score = torch.relu(yaw_rate - yaw_threshold) / max(yaw_threshold, 1e-6)
            risk = torch.maximum(risk, torch.clamp(yaw_score, 0.0, 1.0))

        return risk

    def proximity_risk(self, histories, neighbor_histories=None):
        risk = histories.new_zeros(histories.shape[0])
        if neighbor_histories is None:
            return risk

        sigma = float(self.hyperparams.get('proximity_sigma', 2.0))
        sigma = max(sigma, 1e-6)

        for batch_idx, neighbors in enumerate(neighbor_histories):
            if len(neighbors) == 0:
                continue
            if isinstance(neighbors, torch.Tensor):
                neighbor_tensor = torch.nan_to_num(neighbors.to(histories.device),
                                                   nan=0.0,
                                                   posinf=0.0,
                                                   neginf=0.0)
                if neighbor_tensor.numel() == 0 or neighbor_tensor.shape[-1] < 2:
                    continue
                rel_pos = neighbor_tensor[:, -1, :2]
            else:
                rel_pos_list = [
                    torch.nan_to_num(neighbor[-1, :2],
                                     nan=0.0,
                                     posinf=0.0,
                                     neginf=0.0)
                    for neighbor in neighbors
                    if neighbor.shape[-1] >= 2
                ]
                if len(rel_pos_list) == 0:
                    continue
                rel_pos = torch.stack(rel_pos_list, dim=0).to(histories.device)
            min_distance = torch.linalg.norm(rel_pos, dim=-1).amin()
            risk[batch_idx] = torch.exp(-min_distance / sigma)

        return torch.clamp(risk, 0.0, 1.0)

    def __call__(self, histories, agent_type=None, map_patches=None, neighbor_histories=None):
        with torch.no_grad():
            agent_type = self.node_type if agent_type is None else agent_type
            histories = histories.detach()
            batch_size = histories.shape[0]
            device = histories.device
            dtype = histories.dtype

            semantic_score, semantic_debug = self._sanitize_component(
                'semantic_score',
                self.semantic_risk(histories, map_patches, agent_type),
                batch_size,
                device,
                dtype)
            dynamic_score, dynamic_debug = self._sanitize_component(
                'dynamic_score',
                self.dynamic_risk(histories, agent_type),
                batch_size,
                device,
                dtype)
            proximity_score, proximity_debug = self._sanitize_component(
                'proximity_score',
                self.proximity_risk(histories, neighbor_histories),
                batch_size,
                device,
                dtype)

            risk = (float(self.hyperparams.get('risk_semantic_weight', 0.0)) * semantic_score
                    + float(self.hyperparams.get('risk_dynamic_weight', 1.0)) * dynamic_score
                    + float(self.hyperparams.get('risk_proximity_weight', 1.0)) * proximity_score)
            risk, risk_debug = self._sanitize_component('risk_score',
                                                        risk,
                                                        batch_size,
                                                        device,
                                                        dtype)
            semantic_enabled = bool(float(self.hyperparams.get('risk_semantic_weight', 0.0)) > 0.0)
            self.last_debug = dict()
            self.last_debug.update(semantic_debug)
            self.last_debug.update(dynamic_debug)
            self.last_debug.update(proximity_debug)
            self.last_debug.update(risk_debug)
            self.last_debug.update({
                'semantic_risk_enabled': semantic_enabled,
                'semantic_risk_fallback_ratio': 1.0 if semantic_enabled else 0.0,
                'semantic_score': semantic_score.detach(),
                'dynamic_score': dynamic_score.detach(),
                'proximity_score': proximity_score.detach(),
                'risk_score': risk.detach(),
            })
            return risk.detach()

    def score_neighbor_list(self, neighbor_histories, agent_type=None, device=None):
        scores = []
        for neighbors in neighbor_histories:
            if len(neighbors) == 0:
                scores.append(None)
                continue
            if isinstance(neighbors, torch.Tensor):
                neighbor_tensor = neighbors
            else:
                neighbor_tensor = torch.stack(neighbors, dim=0)
            if device is not None:
                neighbor_tensor = neighbor_tensor.to(device)
            scores.append(self(neighbor_tensor, agent_type=agent_type))
        return scores
