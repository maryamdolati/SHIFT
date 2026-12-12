import importlib.util
from pathlib import Path

import numpy as np
import torch


def test_native_short_support_filter_and_opaque_labels(tmp_path):
    spec = importlib.util.spec_from_file_location('export_irregular', Path(__file__).parents[1]/'scripts/export_irregular.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def collate(items):
        _, n, h = items[0]
        return {'observed_tp': torch.arange(n)[None], 'tp_to_predict': torch.arange(n,n+h)[None],
                'observed_data': torch.ones(1,n,2), 'observed_mask': torch.ones(1,n,2),
                'data_to_predict': torch.ones(1,h,2), 'mask_predicted_data': torch.ones(1,h,2)}
    path = tmp_path/'private.npz'
    counts = module.pack(path,[('secret1',2,1),('secret2',1,2),('secret3',2,2)],collate,['opaque1','opaque2','opaque3'])
    assert counts == {'eligible':1,'skipped_short_support':2}
    with np.load(path,allow_pickle=False) as data:
        assert data['record_ids'].tolist() == ['opaque3']
        assert data['x_offsets'].tolist() == [0,2]
        assert data['y_offsets'].tolist() == [0,2]
