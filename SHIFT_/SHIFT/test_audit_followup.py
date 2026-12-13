import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest
from shift_krno.data import load_m4, load_irregular


def test_quarterly_default_and_reject_short_history(tmp_path):
    pd.DataFrame([['Q1']+list(range(30)), ['Q2']+list(range(16))+[np.nan]*14]).to_csv(tmp_path/'Quarterly-train.csv',index=False)
    pd.DataFrame([['Q1']+list(range(8)), ['Q2']+list(range(8))]).to_csv(tmp_path/'Quarterly-test.csv',index=False)
    b=load_m4(tmp_path,'Quarterly')
    assert b.metadata['lookback']==14 and b.metadata['min_train_history']==16
    assert b.metadata['included']==2 and b.metadata['excluded']==0
    with pytest.raises(ValueError,match='shortest official history=16'):
        load_m4(tmp_path,'Quarterly',64)


def test_quarterly_profile_requires_selection():
    c=json.loads((Path(__file__).parents[1]/'protocol_registry.json').read_text())['m4/Quarterly']
    assert 'lookback' not in c['shift_profile'] and 'lookback' in c['required_original_settings']


def write_mujoco(root, bad_mask=False, bad_length=False):
    p=root/'mujoco';p.mkdir(exist_ok=True)
    hashes={}
    for i,split in enumerate(('train','val','test')):
        h=9 if bad_length and split=='test' else 10
        x=np.ones((1,50,14),np.float32); y=np.ones((1,h,14),np.float32)
        ym=np.ones_like(y)
        if bad_mask and split=='test':ym[0,0,0]=0
        f=p/f'{split}.npz';np.savez(f,x=x,mask=np.ones_like(x),t=np.arange(50)[None],q=np.arange(50,50+h)[None],y=y,ymask=ym,record_ids=[str(i)])
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    (p/'manifest.json').write_text(json.dumps(dict(source_repository='fixture',source_commit='fixture',source_split_hashes=hashes,preprocessing_description='fixture',protocol='stable_neural_sde_krno',seed=0,missing_rate=0.,missingness_source='fixture',preprocessing_source_sha256='fixture',representation='observed_values_masks_timestamps')))


def test_mujoco_native_target_contract(tmp_path):
    write_mujoco(tmp_path)
    assert len(load_irregular(tmp_path,'mujoco',0,0.).test)==1
    write_mujoco(tmp_path,bad_mask=True)
    with pytest.raises(ValueError,match='scores all future targets'):
        load_irregular(tmp_path,'mujoco',0,0.)
    write_mujoco(tmp_path,bad_length=True)
    with pytest.raises(ValueError,match='10,14'):
        load_irregular(tmp_path,'mujoco',0,0.)
