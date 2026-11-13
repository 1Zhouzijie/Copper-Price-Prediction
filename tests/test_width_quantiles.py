import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from copper_prediction.width_quantiles import (TAUS,pinball,pinball_tensor,constant_multipliers,
    make_folds,OrderedQuantiles,fit_quantiles,seed_all)
from copper_prediction.model import CopperIntervalPredictor,CopperIntervalPredictorConfig


def test_pinball_gradient_weights_underestimation():
    q=torch.ones((1,3),requires_grad=True)
    pinball_tensor(torch.tensor([2.]),q).backward()
    np.testing.assert_allclose(q.grad.numpy()[0],-TAUS/3,atol=1e-7)
    q=torch.full((1,3),3.,requires_grad=True)
    pinball_tensor(torch.tensor([2.]),q).backward()
    np.testing.assert_allclose(q.grad.numpy()[0],(1-TAUS)/3,atol=1e-7)


def test_constant_multiplier_minimizes_original_unit_loss():
    y=np.array([1.,1.2,3.,10.,2.]);s=np.array([1.,.2,2.,4.,3.])
    k=constant_multipliers(y,s)
    opt=pinball(y,s[:,None]*k).sum(0)
    for candidate in np.linspace(.1,7,200):
        assert np.all(pinball(y,np.full((5,3),candidate)*s[:,None]).sum(0)>=opt-1e-10)


def test_ratio_loss_requires_scale_weights():
    y=np.array([.3,1.,2.]);s=np.array([.5,2.,3.]);k=np.array([.8,1.2,2.])
    np.testing.assert_allclose(pinball(y,s[:,None]*k),s[:,None]*pinball(y/s,np.broadcast_to(k,(3,3))))


def test_ordered_predictions_and_equal_capacity():
    seed_all(42);a=OrderedQuantiles()
    seed_all(42);b=OrderedQuantiles()
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())==403
    x=torch.randn(10,21);s=torch.linspace(.1,2,10)
    q=a(x);r=b(x,s)
    assert torch.all(q>0) and torch.all(torch.diff(q,dim=1)>0)
    torch.testing.assert_close(r,q*s[:,None])


def test_time_boundaries_and_disjoint_evaluations():
    folds=make_folds(2749)
    assert len(folds)==6
    evaluated=[]
    for f in folds:
        stages=list(f.values())
        for earlier,later in zip(stages[:-1],stages[1:]):
            assert earlier[-1]+1<later[0]
        evaluated.extend(f['E'].tolist())
    assert len(set(evaluated))==1200 and evaluated==list(range(1549,2749))


def test_evaluation_targets_cannot_change_tail_training():
    rng=np.random.default_rng(7);x=rng.normal(size=(60,21));y=rng.uniform(.1,2,60);s=rng.uniform(.2,1.5,60)
    changed=y.copy();changed[50:]=1e6
    for conditional in [False,True]:
        p,a,_=fit_quantiles(x,y,s,np.arange(35),np.arange(36,49),42,conditional,'cpu',epochs=2)
        q,b,_=fit_quantiles(x,changed,s,np.arange(35),np.arange(36,49),42,conditional,'cpu',epochs=2)
        np.testing.assert_array_equal(p,q)
        assert a['epoch']==b['epoch']


def test_actual_width_branch_receives_training_gradient():
    seed_all(5)
    model=CopperIntervalPredictor(CopperIntervalPredictorConfig(model_variant='cnn_only',
        cnn_normalization='none',width_specialist=True,width_specialist_channels=(5,)))
    _,aux=model(torch.randn(8,10,20),return_aux=True)
    loss=((aux['global_half_range']-.03)**2).mean()
    loss.backward()
    assert model.width_specialist.regressor[-1].weight.grad.abs().sum()>0
    assert model.head[-1].weight.grad is None


def test_endpoint_identity_and_center_guard():
    ec=np.array([-2.,-.5,1.,3.]);er=np.array([.1,3.,-1.5,.5])
    np.testing.assert_allclose((abs(ec-er)+abs(ec+er))/2,np.maximum(abs(ec),abs(er)))
