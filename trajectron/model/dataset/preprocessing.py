import torch
import numpy as np
import collections.abc
from torch.utils.data._utils.collate import default_collate
import dill
container_abcs = collections.abc


def restore(data):
    """
    In case we dilled some structures to share between multiple process this function will restore them.
    If the data input are not bytes we assume it was not dilled in the first place

    :param data: Possibly dilled data structure
    :return: Un-dilled data structure
    """
    if type(data) is bytes:
        return dill.loads(data)
    return data


def collate(batch):
    if len(batch) == 0:
        return batch
    elem = batch[0]
    if elem is None:
        return None
    elif isinstance(elem, container_abcs.Sequence):
        if len(elem) == 4: # We assume those are the maps, map points, headings and patch_size
            scene_map, scene_pts, heading_angle, patch_size = zip(*batch)
            if heading_angle[0] is None:
                heading_angle = None
            else:
                heading_angle = torch.Tensor(heading_angle)
            map = scene_map[0].get_cropped_maps_from_scene_map_batch(scene_map,
                                                                     scene_pts=torch.Tensor(scene_pts),
                                                                     patch_size=patch_size[0],
                                                                     rotation=heading_angle)
            return map
        transposed = zip(*batch)
        return [collate(samples) for samples in transposed]
    elif isinstance(elem, container_abcs.Mapping):
        # We have to dill the neighbors structures. Otherwise each tensor is put into
        # shared memory separately -> slow, file pointer overhead
        # we only do this in multiprocessing
        neighbor_dict = {key: [d[key] for d in batch] for key in elem}
        return dill.dumps(neighbor_dict) if torch.utils.data.get_worker_info() else neighbor_dict
    return default_collate(batch)


def get_relative_robot_traj(env, state, node_traj, robot_traj, node_type, robot_type):
    # TODO: We will have to make this more generic if robot_type != node_type
    # Make Robot State relative to node
    _, std = env.get_standardize_params(state[robot_type], node_type=robot_type)
    std[0:2] = env.attention_radius[(node_type, robot_type)]
    robot_traj_st = env.standardize(robot_traj,
                                    state[robot_type],
                                    node_type=robot_type,
                                    mean=node_traj,
                                    std=std)
    robot_traj_st_t = torch.tensor(robot_traj_st, dtype=torch.float)

    return robot_traj_st_t


def _scene_attr(scene, name, default=None):
    if hasattr(scene, name):
        return getattr(scene, name)
    non_aug_scene = getattr(scene, 'non_aug_scene', None)
    if non_aug_scene is not None and hasattr(non_aug_scene, name):
        return getattr(non_aug_scene, name)
    return default


def _node_attr(node, name, default=None):
    if hasattr(node, name):
        return getattr(node, name)
    non_aug_node = getattr(node, 'non_aug_node', None)
    if non_aug_node is not None and hasattr(non_aug_node, name):
        return getattr(non_aug_node, name)
    return default


def _node_get_optional(node, timestep_range, state, padding=np.nan):
    try:
        return node.get(timestep_range, state, padding=padding)
    except Exception:
        non_aug_node = getattr(node, 'non_aug_node', None)
        if non_aug_node is not None:
            try:
                return non_aug_node.get(timestep_range, state, padding=padding)
            except Exception:
                return None
    return None


def _node_cached_polygon_optional(node, timestep_range):
    cached = _node_attr(node, 'semantic_polygon_cached', None)
    if not isinstance(cached, dict):
        return None
    cached_history = _node_attr(node, 'semantic_polygon_cached_history', None)
    if not isinstance(cached_history, dict):
        cached_history = cached
    try:
        tr, paddingl, paddingu = node.scene_ts_to_node_ts(timestep_range)
    except Exception:
        return None
    length = int(timestep_range[1] - timestep_range[0] + 1)
    result = {
        'semantic_rule_source': cached.get('semantic_rule_source', 'polygon_drivable_area_v2_cached'),
        'node_type': cached.get('node_type', str(getattr(node, 'type', None))),
        'map_name': cached.get('map_name', None),
        'layer': cached.get('layer', 'drivable_area'),
        'fallback_reason': cached.get('fallback_reason', None),
        'semantic_score': cached.get('semantic_score', 0.0),
        'base_semantic_score': cached.get('base_semantic_score', cached.get('semantic_score', 0.0)),
        'lane_aux_score': cached.get('lane_aux_score', 0.0),
        'pedestrian_old_rule_score': cached.get('pedestrian_old_rule_score', cached.get('semantic_score', 0.0)),
        'inside_drivable_count': cached.get('inside_drivable_count',
                                            cached.get('vehicle_inside_drivable_count', 0)),
        'outside_drivable_count': cached.get('outside_drivable_count',
                                             cached.get('vehicle_outside_drivable_count', 0)),
        'vehicle_inside_drivable_count': cached.get('vehicle_inside_drivable_count',
                                                    cached.get('inside_drivable_count', 0)),
        'vehicle_outside_drivable_count': cached.get('vehicle_outside_drivable_count',
                                                     cached.get('outside_drivable_count', 0)),
        'vehicle_on_lane_count': cached.get('vehicle_on_lane_count', 0),
        'vehicle_on_lane_connector_count': cached.get('vehicle_on_lane_connector_count', 0),
        'vehicle_off_lane_aux_count': cached.get('vehicle_off_lane_aux_count', 0),
        'vehicle_lane_aux_valid_count': cached.get('vehicle_lane_aux_valid_count', 0),
        'valid_checked_count': cached.get('valid_checked_count', 0),
        'ped_on_walkway_count': cached.get('ped_on_walkway_count', 0),
        'ped_on_crosswalk_count': cached.get('ped_on_crosswalk_count', 0),
        'ped_on_ped_area_count': cached.get('ped_on_ped_area_count', 0),
        'ped_on_ped_area_buffered_count': cached.get('ped_on_ped_area_buffered_count', 0),
        'ped_near_ped_area_buffer_count': cached.get('ped_near_ped_area_buffer_count', 0),
        'ped_on_road_segment_count': cached.get('ped_on_road_segment_count', 0),
        'ped_on_lane_count': cached.get('ped_on_lane_count', 0),
        'ped_on_drivable_area_count': cached.get('ped_on_drivable_area_count', 0),
        'ped_on_vehicle_area_count': cached.get('ped_on_vehicle_area_count', 0),
        'ped_invalid_count': cached.get('ped_invalid_count', 0),
        'ped_invalid_buffered_count': cached.get('ped_invalid_buffered_count', 0),
        'ped_buffer_recovered_count': cached.get('ped_buffer_recovered_count', 0),
        'ped_unknown_area_count': cached.get('ped_unknown_area_count', 0),
        'pedestrian_semantic_buffer_m': cached.get('pedestrian_semantic_buffer_m', 0.0),
        'vehicle_lane_aux_min_speed_mps': cached.get('vehicle_lane_aux_min_speed_mps', None),
        'risk_lane_aux_weight': cached.get('risk_lane_aux_weight', None),
        'use_lane_aux_in_score': cached.get('use_lane_aux_in_score', None),
        'speed_available': cached.get('speed_available', None),
        'speed_unavailable': cached.get('speed_unavailable', None),
        'length_matches_node_timesteps': cached.get('length_matches_node_timesteps', None),
    }
    flag_specs = (
        ('valid', False, ('valid',)),
        ('inside_drivable', False, ('inside_drivable', 'vehicle_inside_drivable')),
        ('outside_drivable', False, ('outside_drivable', 'vehicle_outside_drivable')),
        ('vehicle_inside_drivable', False, ('vehicle_inside_drivable', 'inside_drivable')),
        ('vehicle_outside_drivable', False, ('vehicle_outside_drivable', 'outside_drivable')),
        ('vehicle_on_lane', False, ('vehicle_on_lane',)),
        ('vehicle_on_lane_connector', False, ('vehicle_on_lane_connector',)),
        ('vehicle_off_lane_aux', False, ('vehicle_off_lane_aux',)),
        ('vehicle_lane_aux_valid', False, ('vehicle_lane_aux_valid',)),
        ('ped_on_walkway', False, ('ped_on_walkway',)),
        ('ped_on_crosswalk', False, ('ped_on_crosswalk',)),
        ('ped_on_ped_area', False, ('ped_on_ped_area',)),
        ('ped_on_ped_area_buffered', False, ('ped_on_ped_area_buffered',)),
        ('ped_near_ped_area_buffer', False, ('ped_near_ped_area_buffer',)),
        ('ped_on_road_segment', False, ('ped_on_road_segment',)),
        ('ped_on_lane', False, ('ped_on_lane',)),
        ('ped_on_drivable_area', False, ('ped_on_drivable_area',)),
        ('ped_on_vehicle_area', False, ('ped_on_vehicle_area',)),
        ('ped_invalid', False, ('ped_invalid',)),
        ('ped_invalid_buffered', False, ('ped_invalid_buffered',)),
        ('ped_unknown_area', False, ('ped_unknown_area',)),
    )
    for key, fill_value, source_keys in flag_specs:
        value = None
        for source_key in source_keys:
            if source_key in cached_history:
                value = cached_history.get(source_key, None)
                break
        if value is None:
            result[key] = None
            continue
        arr = np.asarray(value, dtype=bool)
        if arr.shape[0] != node.timesteps:
            result[key] = None
            result['fallback_reason'] = 'cached_length_mismatch'
            result['length_matches_node_timesteps'] = False
            continue
        padded = np.full((length,), fill_value=fill_value, dtype=bool)
        padded[paddingl:length - paddingu] = arr[tr[0]:tr[1] + 1]
        result[key] = padded
    return result


def get_node_timestep_data(env, scene, t, node, state, pred_state,
                           edge_types, max_ht, max_ft, hyperparams,
                           scene_graph=None):
    """
    Pre-processes the data for a single batch element: node state over time for a specific time in a specific scene
    as well as the neighbour data for it.

    :param env: Environment
    :param scene: Scene
    :param t: Timestep in scene
    :param node: Node
    :param state: Specification of the node state
    :param pred_state: Specification of the prediction state
    :param edge_types: List of all Edge Types for which neighbours are pre-processed
    :param max_ht: Maximum history timesteps
    :param max_ft: Maximum future timesteps (prediction horizon)
    :param hyperparams: Model hyperparameters
    :param scene_graph: If scene graph was already computed for this scene and time you can pass it here
    :return: Batch Element
    """

    # Node
    timestep_range_x = np.array([t - max_ht, t])
    timestep_range_y = np.array([t + 1, t + max_ft])

    x = node.get(timestep_range_x, state[node.type])
    y = node.get(timestep_range_y, pred_state[node.type])
    first_history_index = (max_ht - node.history_points_at(t)).clip(0)

    _, std = env.get_standardize_params(state[node.type], node.type)
    std[0:2] = env.attention_radius[(node.type, node.type)]
    rel_state = np.zeros_like(x[0])
    rel_state[0:2] = np.array(x)[-1, 0:2]
    x_st = env.standardize(x, state[node.type], node.type, mean=rel_state, std=std)
    if list(pred_state[node.type].keys())[0] == 'position':  # If we predict position we do it relative to current pos
        y_st = env.standardize(y, pred_state[node.type], node.type, mean=rel_state[0:2])
    else:
        y_st = env.standardize(y, pred_state[node.type], node.type)

    x_t = torch.tensor(x, dtype=torch.float)
    y_t = torch.tensor(y, dtype=torch.float)
    x_st_t = torch.tensor(x_st, dtype=torch.float)
    y_st_t = torch.tensor(y_st, dtype=torch.float)

    semantic_context = {
        'scene_id': scene.name,
        'node_id': node.id,
        'timestep': int(t),
        'node_type': str(node.type),
        'scene_map': scene.map.get(node.type) if scene.map is not None and node.type in scene.map else None,
        'map_name': _scene_attr(scene, 'map_name', _node_attr(node, 'map_name', None)),
        'location': _scene_attr(scene, 'location', None),
        'scene_token': _scene_attr(scene, 'scene_token', _node_attr(node, 'scene_token', None)),
        'global_reconstruction_method': _scene_attr(scene, 'global_reconstruction_method',
                                                    _node_attr(node, 'global_reconstruction_method', None)),
        'global_history': _node_get_optional(node, timestep_range_x, {'global_position': ['x', 'y']}),
        'local_history': x[:, :2],
        'polygon_cached_history': _node_cached_polygon_optional(node, timestep_range_x),
    }

    # Neighbors
    neighbors_data_st = None
    neighbors_edge_value = None
    neighbor_semantic_context = dict()
    if hyperparams['edge_encoding']:
        # Scene Graph
        scene_graph = scene.get_scene_graph(t,
                                            env.attention_radius,
                                            hyperparams['edge_addition_filter'],
                                            hyperparams['edge_removal_filter']) if scene_graph is None else scene_graph

        neighbors_data_st = dict()
        neighbors_edge_value = dict()
        for edge_type in edge_types:
            neighbors_data_st[edge_type] = list()
            neighbor_semantic_context[edge_type] = list()
            # We get all nodes which are connected to the current node for the current timestep
            connected_nodes = scene_graph.get_neighbors(node, edge_type[1])

            if hyperparams['dynamic_edges'] == 'yes':
                # We get the edge masks for the current node at the current timestep
                edge_masks = torch.tensor(scene_graph.get_edge_scaling(node), dtype=torch.float)
                neighbors_edge_value[edge_type] = edge_masks

            for connected_node in connected_nodes:
                neighbor_state_np = connected_node.get(np.array([t - max_ht, t]),
                                                       state[connected_node.type],
                                                       padding=0.0)
                neighbor_semantic_context[edge_type].append({
                    'scene_id': scene.name,
                    'node_id': connected_node.id,
                    'timestep': int(t),
                    'node_type': str(connected_node.type),
                    'map_name': _scene_attr(scene, 'map_name', _node_attr(connected_node, 'map_name', None)),
                    'location': _scene_attr(scene, 'location', None),
                    'scene_token': _scene_attr(scene, 'scene_token', _node_attr(connected_node, 'scene_token', None)),
                    'global_reconstruction_method': _scene_attr(scene, 'global_reconstruction_method',
                                                                _node_attr(connected_node, 'global_reconstruction_method', None)),
                    'scene_map': scene.map.get(connected_node.type)
                    if scene.map is not None and connected_node.type in scene.map else None,
                    'history': neighbor_state_np,
                    'global_history': _node_get_optional(connected_node,
                                                         np.array([t - max_ht, t]),
                                                         {'global_position': ['x', 'y']}),
                    'local_history': neighbor_state_np[:, :2],
                    'polygon_cached_history': _node_cached_polygon_optional(connected_node,
                                                                            np.array([t - max_ht, t])),
                })

                # Make State relative to node where neighbor and node have same state
                _, std = env.get_standardize_params(state[connected_node.type], node_type=connected_node.type)
                std[0:2] = env.attention_radius[edge_type]
                equal_dims = np.min((neighbor_state_np.shape[-1], x.shape[-1]))
                rel_state = np.zeros_like(neighbor_state_np)
                rel_state[:, ..., :equal_dims] = x[-1, ..., :equal_dims]
                neighbor_state_np_st = env.standardize(neighbor_state_np,
                                                       state[connected_node.type],
                                                       node_type=connected_node.type,
                                                       mean=rel_state,
                                                       std=std)

                neighbor_state = torch.tensor(neighbor_state_np_st, dtype=torch.float)
                neighbors_data_st[edge_type].append(neighbor_state)
    semantic_context['neighbor_context'] = neighbor_semantic_context

    # Robot
    robot_traj_st_t = None
    if hyperparams['incl_robot_node']:
        timestep_range_r = np.array([t, t + max_ft])
        if scene.non_aug_scene is not None:
            robot = scene.get_node_by_id(scene.non_aug_scene.robot.id)
        else:
            robot = scene.robot
        robot_type = robot.type
        robot_traj = robot.get(timestep_range_r, state[robot_type], padding=0.0)
        node_state = np.zeros_like(robot_traj[0])
        node_state[:x.shape[1]] = x[-1]
        robot_traj_st_t = get_relative_robot_traj(env, state, node_state, robot_traj, node.type, robot_type)

    # Map
    map_tuple = None
    if hyperparams['use_map_encoding']:
        if node.type in hyperparams['map_encoder']:
            if node.non_aug_node is not None:
                x = node.non_aug_node.get(np.array([t]), state[node.type])
            me_hyp = hyperparams['map_encoder'][node.type]
            if 'heading_state_index' in me_hyp:
                heading_state_index = me_hyp['heading_state_index']
                # We have to rotate the map in the opposit direction of the agent to match them
                if type(heading_state_index) is list:  # infer from velocity or heading vector
                    heading_angle = -np.arctan2(x[-1, heading_state_index[1]],
                                                x[-1, heading_state_index[0]]) * 180 / np.pi
                else:
                    heading_angle = -x[-1, heading_state_index] * 180 / np.pi
            else:
                heading_angle = None

            scene_map = scene.map[node.type]
            map_point = x[-1, :2]


            patch_size = hyperparams['map_encoder'][node.type]['patch_size']
            map_tuple = (scene_map, map_point, heading_angle, patch_size)

    return (first_history_index, x_t, y_t, x_st_t, y_st_t, neighbors_data_st,
            neighbors_edge_value, robot_traj_st_t, map_tuple, semantic_context)


def get_timesteps_data(env, scene, t, node_type, state, pred_state,
                       edge_types, min_ht, max_ht, min_ft, max_ft, hyperparams):
    """
    Puts together the inputs for ALL nodes in a given scene and timestep in it.

    :param env: Environment
    :param scene: Scene
    :param t: Timestep in scene
    :param node_type: Node Type of nodes for which the data shall be pre-processed
    :param state: Specification of the node state
    :param pred_state: Specification of the prediction state
    :param edge_types: List of all Edge Types for which neighbors are pre-processed
    :param max_ht: Maximum history timesteps
    :param max_ft: Maximum future timesteps (prediction horizon)
    :param hyperparams: Model hyperparameters
    :return:
    """
    nodes_per_ts = scene.present_nodes(t,
                                       type=node_type,
                                       min_history_timesteps=min_ht,
                                       min_future_timesteps=max_ft,
                                       return_robot=not hyperparams['incl_robot_node'])
    batch = list()
    nodes = list()
    out_timesteps = list()
    for timestep in nodes_per_ts.keys():
            scene_graph = scene.get_scene_graph(timestep,
                                                env.attention_radius,
                                                hyperparams['edge_addition_filter'],
                                                hyperparams['edge_removal_filter'])
            present_nodes = nodes_per_ts[timestep]
            for node in present_nodes:
                nodes.append(node)
                out_timesteps.append(timestep)
                batch.append(get_node_timestep_data(env, scene, timestep, node, state, pred_state,
                                                    edge_types, max_ht, max_ft, hyperparams,
                                                    scene_graph=scene_graph))
    if len(out_timesteps) == 0:
        return None
    return collate(batch), nodes, out_timesteps
