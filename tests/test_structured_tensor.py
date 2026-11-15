import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from structured_tensor import Objective, TensorConfig, mobility_laplacian, fit, predict, prepare
from rolling_tensor_backtest import make_backtest_window


def test_gradient_and_dense_loss():
    rng = np.random.default_rng(5)
    y, lag = rng.random((3,3,15)), rng.random((3,3,15))
    x = rng.normal(size=(15,4))
    for seasonal in [False,True]:
        cfg = TensorConfig(rank=2,seasonal=seasonal,weight_power=0.5)
        obj = Objective(y,x,lag,cfg,mobility_laplacian(y))
        z = rng.uniform(0.1,0.8,obj.size)
        assert check_grad(lambda z:obj(z)[0],lambda z:obj(z)[1],z) < 1e-5
        a,b,c,beta = obj.unpack(z)
        pred = np.einsum('ir,jr,tr->ijt',a,b,x@c)+beta*lag
        plain = TensorConfig(rank=2,seasonal=seasonal,weight_power=0.5,spatial=0,temporal=0,ridge=0)
        loss = Objective(y,x,lag,plain,mobility_laplacian(y))(z)[0]
        assert np.isclose(loss,0.5*np.mean(obj.weights[:,:,None]*(pred-y)**2))


def test_optimizer_descent_and_nonnegative_predictions():
    rng = np.random.default_rng(1)
    y = rng.poisson(5,size=(3,3,60)).astype(float)
    dates = pd.date_range('2022-01-01',periods=60)
    model = fit(y,dates,np.zeros_like(y),TensorConfig(rank=2,iterations=50))
    assert max(np.diff(model['objective_history'])) <= 1e-8
    pred,_ = predict(model,pd.date_range('2022-04-01',periods=28),np.zeros((3,3,28)))
    assert np.isfinite(pred).all() and (pred>=0).all()


def test_target_outcomes_cannot_change_inputs():
    dates = pd.date_range('2021-01-01','2025-02-28')
    daily = pd.DataFrame(dict(date=dates,pickup=0,dropoff=0,trips=10.))
    window = make_backtest_window('2025-02',365)
    before = prepare(daily,window,1,True)
    daily.loc[daily.date>=window.cutoff,'trips'] = 1e12
    after = prepare(daily,window,1,True)
    for i in [0,2,4]:
        np.testing.assert_array_equal(before[i],after[i])


def test_graph_laplacian():
    y = np.random.default_rng(4).random((5,5,20))
    l = mobility_laplacian(y,2)
    np.testing.assert_allclose(l,l.T,atol=1e-12)
    np.testing.assert_allclose(l.sum(axis=1),0,atol=1e-12)
    assert np.linalg.eigvalsh(l).min()>-1e-10


def test_annual_prior_gradient():
    rng = np.random.default_rng(9)
    y,lag = rng.random((3,3,20)),np.zeros((3,3,20))
    x,xf = rng.random((20,4)),rng.random((5,4))
    prior = rng.random((3,3,5))
    cfg = TensorConfig(rank=2,annual_prior=.3,calendar_ridge=1)
    obj = Objective(y,x,lag,cfg,mobility_laplacian(y),xf,prior)
    z = rng.random(obj.size)
    assert check_grad(lambda z:obj(z)[0],lambda z:obj(z)[1],z)<1e-5
