import os
import torch
import torch.nn as nn


def get_model_device(model):
    return next(model.parameters()).device


class ModelRegistrar(nn.Module):
    def __init__(self, model_dir, device):
        super(ModelRegistrar, self).__init__()
        self.model_dict = nn.ModuleDict()
        self.model_dir = model_dir
        self.device = device

    def forward(self):
        raise NotImplementedError('Although ModelRegistrar is a nn.Module, it is only to store parameters.')

    def get_model(self, name, model_if_absent=None):
        # 4 cases: name in self.model_dict and model_if_absent is None         (OK)
        #          name in self.model_dict and model_if_absent is not None     (OK)
        #          name not in self.model_dict and model_if_absent is not None (OK)
        #          name not in self.model_dict and model_if_absent is None     (NOT OK)

        if name in self.model_dict:
            return self.model_dict[name]

        elif model_if_absent is not None:
            self.model_dict[name] = model_if_absent.to(self.device)
            return self.model_dict[name]

        else:
            raise ValueError(f'{name} was never initialized in this Registrar!')

    def get_name_match(self, name):
        ret_model_list = nn.ModuleList()
        for key in self.model_dict.keys():
            if name in key:
                ret_model_list.append(self.model_dict[key])
        return ret_model_list

    def get_all_but_name_match(self, name):
        ret_model_list = nn.ModuleList()
        for key in self.model_dict.keys():
            if name not in key:
                ret_model_list.append(self.model_dict[key])
        return ret_model_list

    def print_model_names(self):
        print(self.model_dict.keys())

    def save_models(self, curr_iter):
        # Create the model directiory if it's not present.
        save_path = os.path.join(self.model_dir,
                                 'model_registrar-%d.pt' % curr_iter)

        torch.save(self.model_dict, save_path)

    def save_models_to_path(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self.model_dict, save_path)

    def load_models(self, iter_num):
        self.model_dict.clear()
        
        save_path = os.path.join(self.model_dir,
                                 'model_registrar-%d.pt' % iter_num)

        print('')
        print('Loading from ' + save_path)
        self.model_dict = torch.load(save_path, map_location=self.device, weights_only=False)
        print('Loaded!')
        print('')

    def load_models_from_path(self, checkpoint_path, strict=False):
        print('')
        print('Loading from ' + checkpoint_path)
        loaded = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        if isinstance(loaded, nn.Module):
            loaded_state = loaded.state_dict()
        elif isinstance(loaded, dict) and 'model_dict' in loaded:
            model_dict = loaded['model_dict']
            loaded_state = model_dict.state_dict() if isinstance(model_dict, nn.Module) else model_dict
        elif isinstance(loaded, dict) and 'state_dict' in loaded:
            loaded_state = loaded['state_dict']
        elif isinstance(loaded, dict):
            loaded_state = loaded
        else:
            raise TypeError(f'Unsupported checkpoint type: {type(loaded)}')

        current_state = self.model_dict.state_dict()
        matched_state = dict()
        missing_keys = []
        shape_mismatch_keys = []
        for key, value in current_state.items():
            if key not in loaded_state:
                missing_keys.append(key)
                continue
            loaded_value = loaded_state[key]
            if tuple(loaded_value.shape) != tuple(value.shape):
                shape_mismatch_keys.append((key, tuple(loaded_value.shape), tuple(value.shape)))
                continue
            matched_state[key] = loaded_value

        unexpected_keys = sorted(set(loaded_state.keys()) - set(current_state.keys()))
        current_state.update(matched_state)
        load_result = self.model_dict.load_state_dict(current_state, strict=True)

        expected_risk_missing = [key for key in missing_keys
                                 if 'risk_' in key or '/risk' in key or 'risk_attention' in key]
        non_risk_missing = [key for key in missing_keys if key not in expected_risk_missing]

        print(f'Loaded {len(matched_state)} tensors with strict={strict}.')
        print(f'Missing keys: {len(missing_keys)} total, {len(expected_risk_missing)} expected risk-module keys.')
        if non_risk_missing:
            print('Non-risk missing keys:')
            for key in non_risk_missing[:50]:
                print('  ' + key)
            if len(non_risk_missing) > 50:
                print(f'  ... {len(non_risk_missing) - 50} more')
        if unexpected_keys:
            print('Unexpected keys:')
            for key in unexpected_keys[:50]:
                print('  ' + key)
            if len(unexpected_keys) > 50:
                print(f'  ... {len(unexpected_keys) - 50} more')
        if shape_mismatch_keys:
            print('Shape mismatch keys:')
            for key, loaded_shape, current_shape in shape_mismatch_keys[:50]:
                print(f'  {key}: checkpoint {loaded_shape}, current {current_shape}')
            if len(shape_mismatch_keys) > 50:
                print(f'  ... {len(shape_mismatch_keys) - 50} more')
        print('Loaded!')
        print('')
        return {
            'missing_keys': missing_keys,
            'expected_risk_missing_keys': expected_risk_missing,
            'unexpected_keys': unexpected_keys,
            'shape_mismatch_keys': shape_mismatch_keys,
            'load_result': load_result,
        }

    def to(self, device):
        for name, model in self.model_dict.items():
            if get_model_device(model) != device:
                model.to(device)
