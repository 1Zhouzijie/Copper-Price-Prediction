import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
from copper_prediction.width_calibration_freshness import mature_window,multiplier,forecast,TAUS


def sample():
    origins=np.arange(400);targets=origins+1
    rng=np.random.default_rng(12)
    return rng.uniform(.1,2,400),rng.uniform(.2,1.5,400),origins,targets


def test_maturity_strict_and_window_size():
    idx=mature_window(np.arange(400)+1,350)
    assert len(idx)==252 and idx[-1]==348 and idx[0]==97
    with pytest.raises(ValueError):mature_window(np.arange(10),5)


def test_future_labels_do_not_change_prediction():
    y,s,o,t=sample();ei=np.arange(300,330);old=np.arange(20,272)
    changed=y.copy();changed[309:]*=100
    for rule in ('F','R','U'):
        p,k,_=forecast(y,s,o,t,ei,old,rule)
        q,j,_=forecast(changed,s,o,t,ei,old,rule)
        np.testing.assert_array_equal(p[:11],q[:11])
        np.testing.assert_array_equal(k[:11],j[:11])


def test_refreshed_and_online_equal_initially():
    y,s,o,t=sample();e=np.arange(300,330);old=np.arange(20,272)
    r,kr,wr=forecast(y,s,o,t,e,old,'R')
    u,ku,wu=forecast(y,s,o,t,e,old,'U')
    np.testing.assert_array_equal(r[0],u[0]);np.testing.assert_array_equal(wr[0],wu[0])
    np.testing.assert_array_equal(kr,np.tile(kr[0],(30,1)))
    assert wu[-1,1]-wu[0,1]==29


def test_multiplier_optimality_and_order():
    y,s,_,_=sample();idx=np.arange(252);k=multiplier(y,s,idx)
    assert np.all(np.diff(k)>=0)
    def loss(k):
        error=y[idx,None]-s[idx,None]*k
        return np.maximum(error*TAUS,error*(TAUS-1)).sum(0)
    optimum=loss(k)
    for v in np.linspace(.05,8,200):assert np.all(loss(np.full(3,v))>=optimum-1e-10)


def test_constant_scale_is_empirical_quantile():
    y,_,_,_=sample();idx=np.arange(252)
    expected=np.sort(y[idx])[np.ceil(TAUS*252).astype(int)-1]
    np.testing.assert_array_equal(multiplier(y,np.ones_like(y),idx),expected)
