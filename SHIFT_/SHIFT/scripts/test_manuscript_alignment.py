import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from shift_krno import losses
from shift_krno.uncertainty_audit import ProbabilisticAudit
from shift_krno.run import training_source_hash


@pytest.mark.parametrize('name,weight', [('mimic',.01),('activity',.001),('m4/Quarterly',.001),('m4/Weekly',.001),('m4/Daily',.001),('trajectory',.01),('shallow',.01)])
def test_manuscript_variance_head_receives_gradient(name,weight,monkeypatch):
    y=torch.ones(2,3,2)
    mu=torch.zeros(2,2,3,2)
    variance=torch.full_like(mu,2.,requires_grad=True)
    out=SimpleNamespace(mean=mu.mean(0),component_mean=mu,component_variance=variance)
    monkeypatch.setattr(losses,'shallow_field_losses',lambda p,y: torch.ones(3))
    loss=losses.manuscript_objective(out,y,torch.ones_like(y),name,lookback=4,physical_pred=out.mean,physical_target=y)
    grad=torch.autograd.grad(loss,variance)[0]
    expected=torch.autograd.grad(weight*losses.component_nll(out,y),variance)[0]
    torch.testing.assert_close(grad,expected)
    assert grad.abs().sum()>0


@pytest.mark.parametrize('levels',[(.5,.8,.95),(.5,.6,.7,.8,.9,.95)])
def test_calibration_levels_and_gap(levels):
    audit=ProbabilisticAudit(levels)
    out=SimpleNamespace(component_mean=torch.zeros(2,1,2,1),component_variance=torch.ones(2,1,2,1))
    audit.update(out,torch.zeros(1,2,1))
    r=audit.result()
    assert r['calibration_level_count']==len(levels)
    assert set(r['coverage_levels'])=={str(int(q*100)) for q in levels}
    assert r['coverage_gap95']==pytest.approx(.05)
    assert r['calibration_error']==pytest.approx(sum(1-q for q in levels)/len(levels))


def test_manuscript_registry_mc_and_weekly_window():
    r=json.loads((Path(__file__).parents[1]/'protocol_registry.json').read_text())
    expected={'mimic':(8,64),'ushcn':(8,64),'activity':(4,32),'mujoco':(6,32),'m4/Quarterly':(1,16),'m4/Weekly':(2,8),'m4/Daily':(2,16),'crypto':(4,64),'trajectory':(2,8),'shallow':(1,8)}
    for name,budget in expected.items():
        p=r[name]['shift_profile']
        assert (p['train_samples'],p['eval_samples'])==budget
    assert r['m4/Weekly']['lookback']==r['m4/Weekly']['shift_profile']['lookback']==60
    assert len(training_source_hash())==64


def test_likelihood_gap_with_unequal_observation_counts():
    torch.manual_seed(7)
    y=torch.randn(2,3,1)
    means=torch.randn(4,2,3,1)
    variance=torch.rand_like(means)+.3
    mask=torch.tensor([[[1.],[0.],[0.]],[[1.],[1.],[1.]]])
    out=SimpleNamespace(component_mean=means,component_variance=variance)
    logp,counts=losses._joint_component_logprob(out,y,mask)
    responsibilities=logp.log_softmax(0)
    gap=losses.component_nll(out,y,mask)-losses.mixture_nll(out,y,mask)
    kl=(-torch.log(torch.tensor(4.))-responsibilities.mean(0))/counts
    torch.testing.assert_close(gap,kl.mean())
    assert gap>=0
