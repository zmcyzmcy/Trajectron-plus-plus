import torch
import numpy as np
import os
import csv
from ..risk_field_builder import RiskFieldBuilder


_NUSCENES_MAP_CACHE = dict()


def _patch_nuscenes_matplotlib_style():
    try:
        import matplotlib.style as mpl_style
        original_use = mpl_style.use

        def use_compat(style):
            if style == 'seaborn-whitegrid':
                return original_use('seaborn-v0_8-whitegrid')
            return original_use(style)

        mpl_style.use = use_compat
        return True
    except Exception:
        return False


def _get_nuscenes_map(dataroot, map_name):
    if not dataroot or not map_name:
        return None, 'missing_dataroot_or_map_name'
    root = os.path.abspath(dataroot)
    if not os.path.exists(os.path.join(root, 'maps')):
        mini_candidate = os.path.join(root, 'v1.0-mini')
        if os.path.exists(os.path.join(mini_candidate, 'maps')):
            root = mini_candidate
    key = (root, str(map_name))
    if key in _NUSCENES_MAP_CACHE:
        return _NUSCENES_MAP_CACHE[key], None
    try:
        _patch_nuscenes_matplotlib_style()
        from nuscenes.map_expansion.map_api import NuScenesMap
        nusc_map = NuScenesMap(dataroot=key[0], map_name=key[1])
        _NUSCENES_MAP_CACHE[key] = nusc_map
        return nusc_map, None
    except Exception as exc:
        return None, str(exc)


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
        self._calibrated_score_lookup = None
        self._calibrated_score_query_count = 0
        self._calibrated_score_hit_count = 0
        self._calibrated_score_miss_count = 0
        self.use_risk_field = bool(self.hyperparams.get('use_risk_field', False))
        self.risk_field_builder = RiskFieldBuilder(
            self.hyperparams.get('risk_semantic_weight', 0.0),
            self.hyperparams.get('risk_dynamic_weight', 1.0),
            self.hyperparams.get('risk_proximity_weight', 1.0),
            self.hyperparams.get('risk_edge_proximity_weight', None),
            component_normalization=self.hyperparams.get('risk_component_normalization', 'none'),
            component_norm_stats_source=self.hyperparams.get('risk_component_norm_stats_source',
                                                             'fixed_config'),
            semantic_norm_value=self.hyperparams.get('risk_semantic_norm_value', None),
            dynamic_norm_value=self.hyperparams.get('risk_dynamic_norm_value', None),
            proximity_norm_value=self.hyperparams.get('risk_proximity_norm_value', None))

    @staticmethod
    def _repo_path(path):
        if path is None or os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir, path))

    @staticmethod
    def _calibrated_key(scene_id, node_id, node_type, timestep):
        try:
            timestep = int(timestep)
        except (TypeError, ValueError):
            timestep = str(timestep)
        return str(scene_id), str(node_id), str(node_type), str(timestep)

    def _load_calibrated_score_lookup(self):
        if self._calibrated_score_lookup is not None:
            return self._calibrated_score_lookup
        lookup = {}
        paths = self.hyperparams.get('semantic_calibrated_score_paths', None)
        if paths is None:
            single_path = self.hyperparams.get('semantic_calibrated_score_path', None)
            paths = {'default': single_path} if single_path else {}
        if isinstance(paths, str):
            paths = {'default': paths}
        if not isinstance(paths, dict):
            paths = {}
        for split, path in paths.items():
            resolved = self._repo_path(path)
            if not resolved or not os.path.exists(resolved):
                continue
            with open(resolved, newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    value = row.get('semantic_score_calibrated', '')
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    key = self._calibrated_key(row.get('scene_id'),
                                               row.get('node_id'),
                                               row.get('node_type'),
                                               row.get('timestep'))
                    lookup[key] = float(max(0.0, min(1.0, value)))
        self._calibrated_score_lookup = lookup
        return lookup

    def _calibrated_semantic_score(self, raw_score, semantic_context):
        if str(self.hyperparams.get('semantic_score_variant', 'raw')).lower() != 'calibrated':
            return raw_score, {
                'calibrated_score_total_queries': 0,
                'calibrated_score_hits': 0,
                'calibrated_score_misses': 0,
                'calibrated_score_hit_rate': None,
                'fallback_to_raw_count': 0,
            }
        if not isinstance(semantic_context, dict):
            return raw_score, {
                'calibrated_score_total_queries': int(self._calibrated_score_query_count),
                'calibrated_score_hits': int(self._calibrated_score_hit_count),
                'calibrated_score_misses': int(self._calibrated_score_miss_count),
                'calibrated_score_hit_rate': (
                    float(self._calibrated_score_hit_count / max(self._calibrated_score_query_count, 1))
                    if self._calibrated_score_query_count > 0 else None
                ),
                'fallback_to_raw_count': int(self._calibrated_score_miss_count),
            }
        lookup = self._load_calibrated_score_lookup()
        calibrated = []
        batch_size = int(raw_score.numel())
        query_count = 0
        hit_count = 0
        miss_count = 0
        for batch_idx in range(batch_size):
            scene_id = self._list_value(semantic_context, 'scene_id', batch_idx, None)
            node_id = self._list_value(semantic_context, 'node_id', batch_idx, None)
            node_type = self._list_value(semantic_context, 'node_type', batch_idx, self._node_type_name(self.node_type))
            timestep = self._list_value(semantic_context, 'timestep', batch_idx, None)
            if scene_id is None or node_id is None or node_type is None or timestep is None:
                calibrated.append(float(raw_score[batch_idx].detach().cpu().item()))
                continue
            key = self._calibrated_key(scene_id, node_id, node_type, timestep)
            query_count += 1
            if key in lookup:
                hit_count += 1
                calibrated.append(lookup[key])
            else:
                miss_count += 1
                calibrated.append(float(raw_score[batch_idx].detach().cpu().item()))
        self._calibrated_score_query_count += query_count
        self._calibrated_score_hit_count += hit_count
        self._calibrated_score_miss_count += miss_count
        calibrated_score = raw_score.new_tensor(calibrated, dtype=raw_score.dtype, device=raw_score.device)
        blend_alpha = float(self.hyperparams.get('semantic_calibrated_blend_alpha', 1.0))
        blend_alpha = max(0.0, min(1.0, blend_alpha))
        calibrated_score = blend_alpha * calibrated_score + (1.0 - blend_alpha) * raw_score
        total = self._calibrated_score_query_count
        hits = self._calibrated_score_hit_count
        misses = self._calibrated_score_miss_count
        return calibrated_score, {
            'calibrated_score_total_queries': int(total),
            'calibrated_score_hits': int(hits),
            'calibrated_score_misses': int(misses),
            'calibrated_score_hit_rate': float(hits / max(total, 1)),
            'fallback_to_raw_count': int(misses),
        }

    @staticmethod
    def _node_type_name(node_type):
        return getattr(node_type, 'name', str(node_type))

    def _threshold(self, agent_type, vehicle_key, pedestrian_key, default):
        agent_name = self._node_type_name(agent_type).upper()
        key = vehicle_key if agent_name == 'VEHICLE' else pedestrian_key
        return float(self.hyperparams.get(key, default))

    @staticmethod
    def _list_value(context, key, index, default=None):
        if not isinstance(context, dict):
            return default
        value = context.get(key, default)
        if isinstance(value, (list, tuple)):
            return value[index] if index < len(value) else default
        return value

    @staticmethod
    def _apply_homography(points, homography, formula):
        if points.size == 0 or homography is None:
            return np.empty((0, 2), dtype=float)
        h = np.asarray(homography, dtype=float)
        if formula in ('inv_homography', 'inverse', 'inv'):
            h = np.linalg.inv(h)
        points_h = np.concatenate([points[:, :2], np.ones((points.shape[0], 1), dtype=float)], axis=1)
        mapped = (h @ points_h.T).T
        return mapped[:, :2]

    def _semantic_fallback(self, histories, reason, extra=None):
        stats = {
            'semantic_rule_active': False,
            'semantic_rule_source': self.hyperparams.get('semantic_rule_source',
                                                         self.hyperparams.get('semantic_map_rule', 'raster_v1')),
            'semantic_fallback_reason': reason,
            'semantic_score_nonzero_ratio': 0.0,
            'vehicle_drivable_checked_count': 0,
            'vehicle_outside_drivable_count': 0,
            'vehicle_outside_drivable_ratio': 0.0,
            'points_inside_map_bounds': 0,
            'points_outside_map_bounds': 0,
            'selected_xy_to_pixel_formula': self.hyperparams.get('semantic_xy_to_pixel_formula', None),
            'semantic_score_all_zero_reason': 'rule_inactive_or_fallback',
        }
        if extra:
            stats.update(extra)
        return histories.new_zeros(histories.shape[0]), stats

    def _polygon_cached_drivable_risk(self, histories, agent_type=None, semantic_context=None):
        agent_name = self._node_type_name(agent_type).upper()
        if agent_name != 'VEHICLE':
            return self._semantic_fallback(
                histories,
                'pedestrian_polygon_rule_not_implemented',
                {
                    'semantic_rule_source': 'polygon_drivable_area_v2_cached',
                    'record_on_point_training_calls': 0,
                })
        if semantic_context is None:
            return self._semantic_fallback(
                histories,
                'missing_semantic_context',
                {
                    'semantic_rule_source': 'polygon_drivable_area_v2_cached',
                    'record_on_point_training_calls': 0,
                })

        batch_size = histories.shape[0]
        scores = []
        checked_points = 0
        outside_points = 0
        used_agents = 0
        missing_agents = 0
        fallback_reasons = dict()

        for batch_idx in range(batch_size):
            cached = self._list_value(semantic_context, 'polygon_cached_history', batch_idx, None)
            if not isinstance(cached, dict):
                scores.append(0.0)
                missing_agents += 1
                fallback_reasons['missing_polygon_cached_score'] = fallback_reasons.get('missing_polygon_cached_score', 0) + 1
                continue
            if cached.get('length_matches_node_timesteps', True) is False:
                scores.append(0.0)
                missing_agents += 1
                fallback_reasons['cached_length_mismatch'] = fallback_reasons.get('cached_length_mismatch', 0) + 1
                continue
            valid = cached.get('valid', None)
            outside = cached.get('outside_drivable', None)
            if valid is None or outside is None:
                scores.append(0.0)
                missing_agents += 1
                reason = cached.get('fallback_reason', 'missing_polygon_cached_score') or 'missing_polygon_cached_score'
                fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
                continue
            valid = np.asarray(valid, dtype=bool)
            outside = np.asarray(outside, dtype=bool)
            if valid.shape[0] != outside.shape[0]:
                scores.append(0.0)
                missing_agents += 1
                fallback_reasons['cached_shape_mismatch'] = fallback_reasons.get('cached_shape_mismatch', 0) + 1
                continue
            valid_count = int(np.sum(valid))
            if valid_count <= 0:
                scores.append(0.0)
                missing_agents += 1
                fallback_reasons['no_valid_vehicle_history_points'] = fallback_reasons.get('no_valid_vehicle_history_points', 0) + 1
                continue
            outside_count = int(np.sum(outside & valid))
            checked_points += valid_count
            outside_points += outside_count
            used_agents += 1
            scores.append(float(outside_count / max(valid_count, 1)))

        score = histories.new_tensor(scores, dtype=histories.dtype, device=histories.device)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        active = checked_points > 0
        nonzero_ratio = float((score > 0).float().mean().detach().cpu().item()) if score.numel() else 0.0
        all_zero_reason = None
        if score.numel() == 0 or bool(torch.all(score == 0).item()):
            if checked_points == 0:
                all_zero_reason = 'no_vehicle_points_checked'
            else:
                all_zero_reason = 'all_checked_vehicle_points_inside_drivable_area'
        semantic_debug = {
            'semantic_rule_active': active,
            'semantic_rule_source': 'polygon_drivable_area_v2_cached',
            'semantic_fallback_reason': None if active and missing_agents == 0 else 'partial_or_full_polygon_cached_fallback',
            'semantic_score_nonzero_ratio': nonzero_ratio,
            'semantic_score_all_zero_reason': all_zero_reason,
            'semantic_fallback_agent_count': int(missing_agents),
            'polygon_cached_score_used_count': int(used_agents),
            'missing_polygon_cached_score_count': int(missing_agents),
            'record_on_point_training_calls': 0,
            'polygon_vehicle_checked_count': int(checked_points),
            'polygon_vehicle_outside_count': int(outside_points),
            'polygon_vehicle_outside_ratio': float(outside_points / max(checked_points, 1)),
            'polygon_semantic_score_mean': float(score.mean().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_max': float(score.max().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_nonzero_ratio': nonzero_ratio,
            'polygon_semantic_fallback_ratio': float(missing_agents / max(batch_size, 1)),
            'polygon_semantic_fallback_reason': None if len(fallback_reasons) == 0 else fallback_reasons,
            'vehicle_drivable_checked_count': int(checked_points),
            'vehicle_outside_drivable_count': int(outside_points),
            'vehicle_outside_drivable_ratio': float(outside_points / max(checked_points, 1)),
        }
        return score, semantic_debug

    def _polygon_cached_vehicle_pedestrian_risk(self, histories, agent_type=None, semantic_context=None):
        agent_name = self._node_type_name(agent_type).upper()
        rule_source = 'polygon_vehicle_pedestrian_v1_cached'
        if semantic_context is None:
            return self._semantic_fallback(
                histories,
                'missing_semantic_context',
                {
                    'semantic_rule_source': rule_source,
                    'record_on_point_training_calls': 0,
                })

        batch_size = histories.shape[0]
        scores = []
        checked_points = 0
        invalid_or_outside_points = 0
        ped_unknown_points = 0
        ped_vehicle_area_points = 0
        used_agents = 0
        vehicle_used_agents = 0
        pedestrian_used_agents = 0
        missing_agents = 0
        fallback_reasons = dict()

        def bump(reason):
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1

        for batch_idx in range(batch_size):
            cached = self._list_value(semantic_context, 'polygon_cached_history', batch_idx, None)
            if not isinstance(cached, dict):
                scores.append(0.0)
                missing_agents += 1
                bump('missing_polygon_cached_score')
                continue
            if cached.get('length_matches_node_timesteps', True) is False:
                scores.append(0.0)
                missing_agents += 1
                bump('cached_length_mismatch')
                continue

            valid = cached.get('valid', None)
            if agent_name == 'VEHICLE':
                risk_flag = cached.get('vehicle_outside_drivable', cached.get('outside_drivable', None))
                missing_flag_reason = 'missing_vehicle_polygon_cached_flags'
            elif agent_name == 'PEDESTRIAN':
                risk_flag = cached.get('ped_invalid', None)
                missing_flag_reason = 'missing_pedestrian_polygon_cached_flags'
            else:
                scores.append(0.0)
                missing_agents += 1
                bump('unsupported_node_type')
                continue

            if valid is None or risk_flag is None:
                scores.append(0.0)
                missing_agents += 1
                reason = cached.get('fallback_reason', missing_flag_reason) or missing_flag_reason
                bump(reason)
                continue

            valid = np.asarray(valid, dtype=bool)
            risk_flag = np.asarray(risk_flag, dtype=bool)
            if valid.shape[0] != risk_flag.shape[0]:
                scores.append(0.0)
                missing_agents += 1
                bump('cached_shape_mismatch')
                continue

            valid_count = int(np.sum(valid))
            if valid_count <= 0:
                scores.append(0.0)
                missing_agents += 1
                reason = (
                    'no_valid_vehicle_history_points'
                    if agent_name == 'VEHICLE'
                    else 'no_valid_pedestrian_history_points'
                )
                bump(reason)
                continue

            risk_count = int(np.sum(risk_flag & valid))
            checked_points += valid_count
            invalid_or_outside_points += risk_count
            used_agents += 1
            scores.append(float(risk_count / max(valid_count, 1)))

            if agent_name == 'VEHICLE':
                vehicle_used_agents += 1
            elif agent_name == 'PEDESTRIAN':
                pedestrian_used_agents += 1
                unknown = cached.get('ped_unknown_area', None)
                vehicle_area = cached.get('ped_on_vehicle_area', None)
                if unknown is not None:
                    unknown = np.asarray(unknown, dtype=bool)
                    if unknown.shape[0] == valid.shape[0]:
                        ped_unknown_points += int(np.sum(unknown & valid))
                if vehicle_area is not None:
                    vehicle_area = np.asarray(vehicle_area, dtype=bool)
                    if vehicle_area.shape[0] == valid.shape[0]:
                        ped_vehicle_area_points += int(np.sum(vehicle_area & valid))

        score = histories.new_tensor(scores, dtype=histories.dtype, device=histories.device)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        active = checked_points > 0
        nonzero_ratio = float((score > 0).float().mean().detach().cpu().item()) if score.numel() else 0.0
        all_zero_reason = None
        if score.numel() == 0 or bool(torch.all(score == 0).item()):
            if checked_points == 0:
                all_zero_reason = 'rule_fallback_no_cached_points'
            elif agent_name == 'PEDESTRIAN':
                all_zero_reason = 'rule_active_but_no_invalid_pedestrian_points'
            else:
                all_zero_reason = 'rule_active_but_no_vehicle_points_outside_drivable_area'

        pedestrian_score_mean = None
        pedestrian_score_max = None
        pedestrian_score_nonzero_ratio = 0.0
        pedestrian_invalid_ratio = 0.0
        pedestrian_unknown_area_ratio = 0.0
        if agent_name == 'PEDESTRIAN':
            pedestrian_score_mean = float(score.mean().detach().cpu().item()) if score.numel() else None
            pedestrian_score_max = float(score.max().detach().cpu().item()) if score.numel() else None
            pedestrian_score_nonzero_ratio = nonzero_ratio
            pedestrian_invalid_ratio = float(invalid_or_outside_points / max(checked_points, 1))
            pedestrian_unknown_area_ratio = float(ped_unknown_points / max(checked_points, 1))

        semantic_debug = {
            'semantic_rule_active': active,
            'semantic_rule_source': rule_source,
            'semantic_fallback_reason': None if active and missing_agents == 0 else 'partial_or_full_polygon_cached_fallback',
            'semantic_score_nonzero_ratio': nonzero_ratio,
            'semantic_score_all_zero_reason': all_zero_reason,
            'semantic_fallback_agent_count': int(missing_agents),
            'polygon_cached_score_used_count': int(used_agents),
            'vehicle_cached_score_used_count': int(vehicle_used_agents),
            'pedestrian_cached_score_used_count': int(pedestrian_used_agents),
            'missing_polygon_cached_score_count': int(missing_agents),
            'record_on_point_training_calls': 0,
            'polygon_vehicle_checked_count': int(checked_points if agent_name == 'VEHICLE' else 0),
            'polygon_vehicle_outside_count': int(invalid_or_outside_points if agent_name == 'VEHICLE' else 0),
            'polygon_vehicle_outside_ratio': (
                float(invalid_or_outside_points / max(checked_points, 1))
                if agent_name == 'VEHICLE' else 0.0
            ),
            'polygon_semantic_score_mean': float(score.mean().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_max': float(score.max().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_nonzero_ratio': nonzero_ratio,
            'polygon_semantic_fallback_ratio': float(missing_agents / max(batch_size, 1)),
            'polygon_semantic_fallback_reason': None if len(fallback_reasons) == 0 else fallback_reasons,
            'vehicle_drivable_checked_count': int(checked_points if agent_name == 'VEHICLE' else 0),
            'vehicle_outside_drivable_count': int(invalid_or_outside_points if agent_name == 'VEHICLE' else 0),
            'vehicle_outside_drivable_ratio': (
                float(invalid_or_outside_points / max(checked_points, 1))
                if agent_name == 'VEHICLE' else 0.0
            ),
            'pedestrian_checked_count': int(checked_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_invalid_count': int(invalid_or_outside_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_invalid_ratio': pedestrian_invalid_ratio,
            'pedestrian_unknown_area_count': int(ped_unknown_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_unknown_area_ratio': pedestrian_unknown_area_ratio,
            'pedestrian_on_vehicle_area_count': int(ped_vehicle_area_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_semantic_score_mean': pedestrian_score_mean,
            'pedestrian_semantic_score_max': pedestrian_score_max,
            'pedestrian_semantic_score_nonzero_ratio': pedestrian_score_nonzero_ratio,
        }
        return score, semantic_debug

    def _polygon_cached_vehicle_pedestrian_lane_risk(self, histories, agent_type=None, semantic_context=None):
        agent_name = self._node_type_name(agent_type).upper()
        rule_source = 'polygon_vehicle_pedestrian_lane_v1_cached'
        if semantic_context is None:
            return self._semantic_fallback(
                histories,
                'missing_semantic_context',
                {
                    'semantic_rule_source': rule_source,
                    'record_on_point_training_calls': 0,
                })

        batch_size = histories.shape[0]
        scores = []
        checked_points = 0
        invalid_or_outside_points = 0
        lane_aux_valid_points = 0
        lane_aux_points = 0
        lane_aux_scores = []
        ped_old_invalid_points = 0
        ped_buffered_invalid_points = 0
        ped_buffer_recovered_points = 0
        ped_unknown_points = 0
        ped_vehicle_area_points = 0
        used_agents = 0
        vehicle_used_agents = 0
        pedestrian_used_agents = 0
        missing_agents = 0
        fallback_reasons = dict()

        def bump(reason):
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1

        for batch_idx in range(batch_size):
            cached = self._list_value(semantic_context, 'polygon_cached_history', batch_idx, None)
            if not isinstance(cached, dict):
                scores.append(0.0)
                missing_agents += 1
                bump('missing_polygon_cached_score')
                continue
            if cached.get('length_matches_node_timesteps', True) is False:
                scores.append(0.0)
                missing_agents += 1
                bump('cached_length_mismatch')
                continue

            valid = cached.get('valid', None)
            if valid is None:
                scores.append(0.0)
                missing_agents += 1
                bump(cached.get('fallback_reason', 'missing_valid_cached_flags') or 'missing_valid_cached_flags')
                continue
            valid = np.asarray(valid, dtype=bool)
            valid_count = int(np.sum(valid))
            if valid_count <= 0:
                scores.append(0.0)
                missing_agents += 1
                bump('no_valid_history_points')
                continue

            if agent_name == 'VEHICLE':
                outside = cached.get('vehicle_outside_drivable', cached.get('outside_drivable', None))
                if outside is None:
                    scores.append(0.0)
                    missing_agents += 1
                    bump(cached.get('fallback_reason', 'missing_vehicle_polygon_cached_flags')
                         or 'missing_vehicle_polygon_cached_flags')
                    continue
                outside = np.asarray(outside, dtype=bool)
                if outside.shape[0] != valid.shape[0]:
                    scores.append(0.0)
                    missing_agents += 1
                    bump('cached_shape_mismatch')
                    continue
                outside_count = int(np.sum(outside & valid))
                lane_valid = cached.get('vehicle_lane_aux_valid', None)
                off_lane_aux = cached.get('vehicle_off_lane_aux', None)
                lane_score = 0.0
                lane_valid_count = 0
                lane_aux_count = 0
                if lane_valid is not None and off_lane_aux is not None:
                    lane_valid = np.asarray(lane_valid, dtype=bool)
                    off_lane_aux = np.asarray(off_lane_aux, dtype=bool)
                    if lane_valid.shape[0] == valid.shape[0] and off_lane_aux.shape[0] == valid.shape[0]:
                        lane_valid_count = int(np.sum(lane_valid & valid))
                        lane_aux_count = int(np.sum(off_lane_aux & valid))
                        lane_score = float(lane_aux_count / max(lane_valid_count, 1))
                    else:
                        bump('cached_lane_aux_shape_mismatch')

                base_score = float(outside_count / max(valid_count, 1))
                use_lane_aux = bool(cached.get(
                    'use_lane_aux_in_score',
                    self.hyperparams.get('use_lane_aux_in_score', True)))
                lane_weight = float(cached.get(
                    'risk_lane_aux_weight',
                    self.hyperparams.get('risk_lane_aux_weight', 0.05)) or 0.0)
                semantic_score = base_score + lane_weight * lane_score if use_lane_aux else base_score
                scores.append(float(max(0.0, min(1.0, semantic_score))))
                checked_points += valid_count
                invalid_or_outside_points += outside_count
                lane_aux_valid_points += lane_valid_count
                lane_aux_points += lane_aux_count
                lane_aux_scores.append(float(max(0.0, min(1.0, lane_score))))
                used_agents += 1
                vehicle_used_agents += 1
            elif agent_name == 'PEDESTRIAN':
                invalid_buffered = cached.get('ped_invalid_buffered', None)
                invalid_old = cached.get('ped_invalid', None)
                if invalid_buffered is None:
                    scores.append(0.0)
                    missing_agents += 1
                    bump(cached.get('fallback_reason', 'missing_pedestrian_buffered_cached_flags')
                         or 'missing_pedestrian_buffered_cached_flags')
                    continue
                invalid_buffered = np.asarray(invalid_buffered, dtype=bool)
                if invalid_buffered.shape[0] != valid.shape[0]:
                    scores.append(0.0)
                    missing_agents += 1
                    bump('cached_shape_mismatch')
                    continue
                if invalid_old is None:
                    invalid_old = invalid_buffered
                invalid_old = np.asarray(invalid_old, dtype=bool)
                if invalid_old.shape[0] != valid.shape[0]:
                    invalid_old = invalid_buffered

                buffered_count = int(np.sum(invalid_buffered & valid))
                old_count = int(np.sum(invalid_old & valid))
                recovered_count = int(np.sum(invalid_old & ~invalid_buffered & valid))
                scores.append(float(buffered_count / max(valid_count, 1)))
                checked_points += valid_count
                invalid_or_outside_points += buffered_count
                ped_old_invalid_points += old_count
                ped_buffered_invalid_points += buffered_count
                ped_buffer_recovered_points += recovered_count
                used_agents += 1
                pedestrian_used_agents += 1

                unknown = cached.get('ped_unknown_area', None)
                vehicle_area = cached.get('ped_on_vehicle_area', None)
                if unknown is not None:
                    unknown = np.asarray(unknown, dtype=bool)
                    if unknown.shape[0] == valid.shape[0]:
                        ped_unknown_points += int(np.sum(unknown & valid))
                if vehicle_area is not None:
                    vehicle_area = np.asarray(vehicle_area, dtype=bool)
                    if vehicle_area.shape[0] == valid.shape[0]:
                        ped_vehicle_area_points += int(np.sum(vehicle_area & valid))
            else:
                scores.append(0.0)
                missing_agents += 1
                bump('unsupported_node_type')

        score = histories.new_tensor(scores, dtype=histories.dtype, device=histories.device)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        active = checked_points > 0
        nonzero_ratio = float((score > 0).float().mean().detach().cpu().item()) if score.numel() else 0.0
        lane_arr = np.asarray(lane_aux_scores, dtype=float)
        lane_aux_score_mean = float(np.mean(lane_arr)) if lane_arr.size else 0.0
        lane_aux_score_nonzero_ratio = float(np.mean(lane_arr > 0)) if lane_arr.size else 0.0
        all_zero_reason = None
        if score.numel() == 0 or bool(torch.all(score == 0).item()):
            if checked_points == 0:
                all_zero_reason = 'rule_fallback_no_cached_points'
            elif agent_name == 'PEDESTRIAN':
                all_zero_reason = 'rule_active_but_no_buffered_invalid_pedestrian_points'
            else:
                all_zero_reason = 'rule_active_but_no_vehicle_semantic_points'

        pedestrian_score_mean = None
        pedestrian_score_max = None
        pedestrian_score_nonzero_ratio = 0.0
        pedestrian_invalid_ratio = 0.0
        pedestrian_unknown_area_ratio = 0.0
        pedestrian_buffer_recovered_ratio = 0.0
        if agent_name == 'PEDESTRIAN':
            pedestrian_score_mean = float(score.mean().detach().cpu().item()) if score.numel() else None
            pedestrian_score_max = float(score.max().detach().cpu().item()) if score.numel() else None
            pedestrian_score_nonzero_ratio = nonzero_ratio
            pedestrian_invalid_ratio = float(ped_buffered_invalid_points / max(checked_points, 1))
            pedestrian_unknown_area_ratio = float(ped_unknown_points / max(checked_points, 1))
            pedestrian_buffer_recovered_ratio = float(ped_buffer_recovered_points / max(ped_old_invalid_points, 1))

        semantic_debug = {
            'semantic_rule_active': active,
            'semantic_rule_source': rule_source,
            'semantic_fallback_reason': None if active and missing_agents == 0 else 'partial_or_full_polygon_cached_fallback',
            'semantic_score_nonzero_ratio': nonzero_ratio,
            'semantic_score_all_zero_reason': all_zero_reason,
            'semantic_fallback_agent_count': int(missing_agents),
            'polygon_cached_score_used_count': int(used_agents),
            'vehicle_cached_score_used_count': int(vehicle_used_agents),
            'pedestrian_cached_score_used_count': int(pedestrian_used_agents),
            'missing_polygon_cached_score_count': int(missing_agents),
            'record_on_point_training_calls': 0,
            'polygon_vehicle_checked_count': int(checked_points if agent_name == 'VEHICLE' else 0),
            'polygon_vehicle_outside_count': int(invalid_or_outside_points if agent_name == 'VEHICLE' else 0),
            'polygon_vehicle_outside_ratio': (
                float(invalid_or_outside_points / max(checked_points, 1))
                if agent_name == 'VEHICLE' else 0.0
            ),
            'polygon_semantic_score_mean': float(score.mean().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_max': float(score.max().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_nonzero_ratio': nonzero_ratio,
            'polygon_semantic_fallback_ratio': float(missing_agents / max(batch_size, 1)),
            'polygon_semantic_fallback_reason': None if len(fallback_reasons) == 0 else fallback_reasons,
            'vehicle_drivable_checked_count': int(checked_points if agent_name == 'VEHICLE' else 0),
            'vehicle_outside_drivable_count': int(invalid_or_outside_points if agent_name == 'VEHICLE' else 0),
            'vehicle_outside_drivable_ratio': (
                float(invalid_or_outside_points / max(checked_points, 1))
                if agent_name == 'VEHICLE' else 0.0
            ),
            'vehicle_lane_aux_valid_count': int(lane_aux_valid_points if agent_name == 'VEHICLE' else 0),
            'vehicle_off_lane_aux_count': int(lane_aux_points if agent_name == 'VEHICLE' else 0),
            'vehicle_off_lane_aux_ratio': (
                float(lane_aux_points / max(lane_aux_valid_points, 1))
                if agent_name == 'VEHICLE' else 0.0
            ),
            'lane_aux_score_mean': lane_aux_score_mean if agent_name == 'VEHICLE' else 0.0,
            'lane_aux_score_nonzero_ratio': lane_aux_score_nonzero_ratio if agent_name == 'VEHICLE' else 0.0,
            'pedestrian_checked_count': int(checked_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_invalid_count': int(ped_buffered_invalid_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_invalid_ratio': pedestrian_invalid_ratio,
            'pedestrian_unknown_area_count': int(ped_unknown_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_unknown_area_ratio': pedestrian_unknown_area_ratio,
            'pedestrian_on_vehicle_area_count': int(ped_vehicle_area_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_semantic_score_mean': pedestrian_score_mean,
            'pedestrian_semantic_score_max': pedestrian_score_max,
            'pedestrian_semantic_score_nonzero_ratio': pedestrian_score_nonzero_ratio,
            'pedestrian_buffer_recovered_points': int(ped_buffer_recovered_points if agent_name == 'PEDESTRIAN' else 0),
            'pedestrian_buffer_recovered_ratio': pedestrian_buffer_recovered_ratio,
        }
        return score, semantic_debug

    def _polygon_drivable_risk(self, histories, agent_type=None, semantic_context=None):
        agent_name = self._node_type_name(agent_type).upper()
        if agent_name != 'VEHICLE':
            return self._semantic_fallback(histories, 'pedestrian_polygon_rule_not_implemented',
                                           {'semantic_rule_source': 'polygon_drivable_area_v2'})
        if semantic_context is None:
            return self._semantic_fallback(histories, 'missing_semantic_context',
                                           {'semantic_rule_source': 'polygon_drivable_area_v2'})

        histories_np = histories.detach().cpu().float().numpy()
        dataroot = self.hyperparams.get('semantic_nuscenes_dataroot',
                                        self.hyperparams.get('nuscenes_dataroot', 'experiments/nuScenes'))
        scores = []
        checked_points = 0
        outside_points = 0
        fallback_agents = 0
        fallback_reasons = dict()

        for batch_idx in range(histories_np.shape[0]):
            map_name = self._list_value(semantic_context, 'map_name', batch_idx, None)
            global_history = self._list_value(semantic_context, 'global_history', batch_idx, None)
            if global_history is None:
                scores.append(0.0)
                fallback_agents += 1
                fallback_reasons['missing_global_history'] = fallback_reasons.get('missing_global_history', 0) + 1
                continue
            xy = np.asarray(global_history, dtype=float)[:, :2]
            finite_mask = np.isfinite(xy).all(axis=1)
            xy = xy[finite_mask]
            if xy.shape[0] == 0:
                scores.append(0.0)
                fallback_agents += 1
                fallback_reasons['empty_global_history'] = fallback_reasons.get('empty_global_history', 0) + 1
                continue

            nusc_map, error = _get_nuscenes_map(dataroot, map_name)
            if nusc_map is None:
                scores.append(0.0)
                fallback_agents += 1
                reason = 'map_api_unavailable'
                fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
                continue

            point_checked = 0
            point_outside = 0
            try:
                for x, y in xy:
                    token = nusc_map.record_on_point(float(x), float(y), 'drivable_area')
                    inside = bool(token)
                    point_checked += 1
                    point_outside += int(not inside)
            except Exception:
                scores.append(0.0)
                fallback_agents += 1
                fallback_reasons['record_on_point_failed'] = fallback_reasons.get('record_on_point_failed', 0) + 1
                continue

            checked_points += point_checked
            outside_points += point_outside
            scores.append(float(point_outside / max(point_checked, 1)))

        score = histories.new_tensor(scores, dtype=histories.dtype, device=histories.device)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        active = checked_points > 0
        nonzero_ratio = float((score > 0).float().mean().detach().cpu().item()) if score.numel() else 0.0
        all_zero_reason = None
        if score.numel() == 0 or bool(torch.all(score == 0).item()):
            if checked_points == 0:
                all_zero_reason = 'no_vehicle_points_checked'
            else:
                all_zero_reason = 'all_checked_vehicle_points_inside_drivable_area'
        semantic_debug = {
            'semantic_rule_active': active,
            'semantic_rule_source': 'polygon_drivable_area_v2',
            'semantic_fallback_reason': None if active and fallback_agents == 0 else 'partial_or_full_polygon_semantic_fallback',
            'semantic_score_nonzero_ratio': nonzero_ratio,
            'semantic_score_all_zero_reason': all_zero_reason,
            'semantic_fallback_agent_count': int(fallback_agents),
            'polygon_vehicle_checked_count': int(checked_points),
            'polygon_vehicle_outside_count': int(outside_points),
            'polygon_vehicle_outside_ratio': float(outside_points / max(checked_points, 1)),
            'polygon_semantic_score_mean': float(score.mean().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_max': float(score.max().detach().cpu().item()) if score.numel() else None,
            'polygon_semantic_score_nonzero_ratio': nonzero_ratio,
            'polygon_semantic_fallback_ratio': float(fallback_agents / max(histories_np.shape[0], 1)),
            'polygon_semantic_fallback_reason': None if len(fallback_reasons) == 0 else fallback_reasons,
            'vehicle_drivable_checked_count': int(checked_points),
            'vehicle_outside_drivable_count': int(outside_points),
            'vehicle_outside_drivable_ratio': float(outside_points / max(checked_points, 1)),
        }
        return score, semantic_debug

    def semantic_risk(self, histories, map_patches=None, agent_type=None, semantic_context=None):
        semantic_rule_source = self.hyperparams.get('semantic_rule_source', None)
        if semantic_rule_source == 'polygon_vehicle_pedestrian_lane_v1_cached':
            return self._polygon_cached_vehicle_pedestrian_lane_risk(histories, agent_type=agent_type, semantic_context=semantic_context)
        if semantic_rule_source == 'polygon_vehicle_pedestrian_v1_cached':
            return self._polygon_cached_vehicle_pedestrian_risk(histories, agent_type=agent_type, semantic_context=semantic_context)
        if semantic_rule_source == 'polygon_drivable_area_v2_cached':
            return self._polygon_cached_drivable_risk(histories, agent_type=agent_type, semantic_context=semantic_context)
        if semantic_rule_source == 'polygon_drivable_area_v2':
            return self._polygon_drivable_risk(histories, agent_type=agent_type, semantic_context=semantic_context)

        agent_name = self._node_type_name(agent_type).upper()
        if agent_name != 'VEHICLE':
            return self._semantic_fallback(histories, 'pedestrian_semantic_rule_not_implemented')

        if semantic_context is None:
            return self._semantic_fallback(histories, 'missing_semantic_context')

        formula = self.hyperparams.get('semantic_xy_to_pixel_formula', None)
        if formula not in ('homography', 'forward_homography', 'H', 'inv_homography', 'inverse', 'inv'):
            return self._semantic_fallback(histories, 'unknown_xy_to_pixel_formula')

        channel = self.hyperparams.get('semantic_vehicle_drivable_channel', None)
        if channel is None:
            return self._semantic_fallback(histories, 'unknown_drivable_channel')
        channel = int(channel)

        histories_np = histories.detach().cpu().float().numpy()
        scores = []
        checked_points = 0
        outside_points = 0
        inside_bounds_count = 0
        outside_bounds_count = 0
        fallback_agents = 0

        for batch_idx in range(histories_np.shape[0]):
            scene_map = self._list_value(semantic_context, 'scene_map', batch_idx, None)
            if scene_map is None or not hasattr(scene_map, 'data') or not hasattr(scene_map, 'homography'):
                scores.append(0.0)
                fallback_agents += 1
                continue
            data = np.asarray(scene_map.data)
            if data.ndim != 3 or channel < 0 or channel >= data.shape[0]:
                scores.append(0.0)
                fallback_agents += 1
                continue

            xy = histories_np[batch_idx, :, :2]
            finite_mask = np.isfinite(xy).all(axis=1)
            xy = xy[finite_mask]
            if xy.shape[0] == 0:
                scores.append(0.0)
                fallback_agents += 1
                continue

            try:
                pixels = self._apply_homography(xy, scene_map.homography, formula)
            except Exception:
                scores.append(0.0)
                fallback_agents += 1
                continue

            px = np.rint(pixels[:, 0]).astype(int)
            py = np.rint(pixels[:, 1]).astype(int)
            inside_bounds = (px >= 0) & (py >= 0) & (px < data.shape[1]) & (py < data.shape[2])
            inside_bounds_count += int(np.sum(inside_bounds))
            outside_bounds_count += int(np.sum(~inside_bounds))
            if not np.any(inside_bounds):
                scores.append(0.0)
                fallback_agents += 1
                continue

            checked_points += int(np.sum(inside_bounds))
            drivable = data[channel, px[inside_bounds], py[inside_bounds]] > 0
            outside = ~drivable
            outside_count = int(np.sum(outside))
            outside_points += outside_count
            scores.append(float(outside_count / max(int(np.sum(inside_bounds)), 1)))

        score = histories.new_tensor(scores, dtype=histories.dtype, device=histories.device)
        score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        active = checked_points > 0
        nonzero_ratio = float((score > 0).float().mean().detach().cpu().item()) if score.numel() else 0.0
        all_zero_reason = None
        if score.numel() == 0 or bool(torch.all(score == 0).item()):
            all_zero_reason = (
                'all_checked_vehicle_points_inside_drivable_area'
                if active and fallback_agents < histories.shape[0]
                else 'rule_inactive_or_fallback'
            )
            if checked_points == 0:
                all_zero_reason = 'no_vehicle_points_checked'
        semantic_debug = {
            'semantic_rule_active': active,
            'semantic_fallback_reason': None if active and fallback_agents == 0 else 'partial_or_full_semantic_fallback',
            'semantic_score_nonzero_ratio': nonzero_ratio,
            'vehicle_drivable_checked_count': int(checked_points),
            'vehicle_outside_drivable_count': int(outside_points),
            'vehicle_outside_drivable_ratio': float(outside_points / max(checked_points, 1)),
            'points_inside_map_bounds': int(inside_bounds_count),
            'points_outside_map_bounds': int(outside_bounds_count),
            'selected_xy_to_pixel_formula': formula,
            'semantic_score_all_zero_reason': all_zero_reason,
            'semantic_fallback_agent_count': int(fallback_agents),
        }
        return score, semantic_debug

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

    def __call__(self, histories, agent_type=None, map_patches=None, neighbor_histories=None, semantic_context=None):
        with torch.no_grad():
            agent_type = self.node_type if agent_type is None else agent_type
            histories = histories.detach()
            batch_size = histories.shape[0]
            device = histories.device
            dtype = histories.dtype

            semantic_raw = self.semantic_risk(histories, map_patches, agent_type, semantic_context)
            semantic_extra_debug = dict()
            if isinstance(semantic_raw, tuple):
                semantic_raw, semantic_extra_debug = semantic_raw
            semantic_score, semantic_debug = self._sanitize_component(
                'semantic_score',
                semantic_raw,
                batch_size,
                device,
                dtype)
            semantic_score, calibrated_debug = self._calibrated_semantic_score(semantic_score, semantic_context)
            semantic_score, semantic_debug = self._sanitize_component(
                'semantic_score',
                semantic_score,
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

            risk_field_score = None
            risk_field_component_debug = {}
            if self.use_risk_field:
                risk_field_score, risk_field_component_debug = (
                    self.risk_field_builder.build_node_risk_with_components(
                        semantic_score,
                        dynamic_score,
                        proximity_score)
                )
                risk = risk_field_score
            else:
                risk = (float(self.hyperparams.get('risk_semantic_weight', 0.0)) * semantic_score
                        + float(self.hyperparams.get('risk_dynamic_weight', 1.0)) * dynamic_score
                        + float(self.hyperparams.get('risk_proximity_weight', 1.0)) * proximity_score)
            risk, risk_debug = self._sanitize_component('risk_score',
                                                        risk,
                                                        batch_size,
                                                        device,
                                                        dtype)
            semantic_enabled = bool(float(self.hyperparams.get('risk_semantic_weight', 0.0)) > 0.0)
            semantic_active = bool(semantic_extra_debug.get('semantic_rule_active', False))
            semantic_fallback_ratio = semantic_extra_debug.get('polygon_semantic_fallback_ratio', None)
            if semantic_fallback_ratio is None:
                semantic_fallback_ratio = 0.0 if semantic_active else (1.0 if semantic_enabled else 0.0)
            self.last_debug = dict()
            self.last_debug.update(semantic_debug)
            self.last_debug.update(semantic_extra_debug)
            self.last_debug.update(calibrated_debug)
            self.last_debug.update(dynamic_debug)
            self.last_debug.update(proximity_debug)
            self.last_debug.update(risk_debug)
            self.last_debug.update(risk_field_component_debug)
            self.last_debug.update({
                'semantic_risk_enabled': semantic_enabled,
                'semantic_risk_fallback_ratio': semantic_fallback_ratio,
                'semantic_score': semantic_score.detach(),
                'dynamic_score': dynamic_score.detach(),
                'proximity_score': proximity_score.detach(),
                'risk_field_score': risk.detach() if self.use_risk_field else None,
                'risk_score': risk.detach(),
            })
            return risk.detach()

    def _neighbor_context_to_batch(self, neighbor_contexts):
        if not isinstance(neighbor_contexts, list):
            return None
        return {
            'scene_map': [item.get('scene_map', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'node_id': [item.get('node_id', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'timestep': [item.get('timestep', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'node_type': [item.get('node_type', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'map_name': [item.get('map_name', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'global_history': [item.get('global_history', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'local_history': [item.get('local_history', None) if isinstance(item, dict) else None for item in neighbor_contexts],
            'polygon_cached_history': [
                item.get('polygon_cached_history', None) if isinstance(item, dict) else None
                for item in neighbor_contexts
            ],
        }

    def score_neighbor_list(self,
                            neighbor_histories,
                            agent_type=None,
                            device=None,
                            semantic_context=None,
                            return_components=False):
        scores = []
        components = {
            'semantic_score': [],
            'dynamic_score': [],
            'proximity_score': [],
        }
        for batch_idx, neighbors in enumerate(neighbor_histories):
            if len(neighbors) == 0:
                scores.append(None)
                for values in components.values():
                    values.append(None)
                continue
            neighbor_contexts = None
            if isinstance(semantic_context, list) and batch_idx < len(semantic_context):
                neighbor_contexts = semantic_context[batch_idx]

            raw_histories = []
            if isinstance(neighbor_contexts, list) and len(neighbor_contexts) == len(neighbors):
                for item in neighbor_contexts:
                    if isinstance(item, dict) and item.get('history', None) is not None:
                        raw_histories.append(torch.as_tensor(item['history'], dtype=torch.float))
            if raw_histories and len(raw_histories) == len(neighbors):
                neighbor_tensor = torch.stack(raw_histories, dim=0)
                neighbor_semantic_context = self._neighbor_context_to_batch(neighbor_contexts)
            else:
                neighbor_tensor = neighbors if isinstance(neighbors, torch.Tensor) else torch.stack(neighbors, dim=0)
                neighbor_semantic_context = None
            if device is not None:
                neighbor_tensor = neighbor_tensor.to(device)
            scores.append(self(neighbor_tensor, agent_type=agent_type, semantic_context=neighbor_semantic_context))
            if return_components:
                debug = getattr(self, 'last_debug', {}) or {}
                for name, values in components.items():
                    value = debug.get(name, None)
                    values.append(value.detach() if isinstance(value, torch.Tensor) else None)
        if return_components:
            return scores, components
        return scores
