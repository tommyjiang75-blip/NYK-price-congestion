"""Calendar CP regression with an optional jointly fitted annual-lag covariate.

All inputs to fit and predict are pre-cutoff counts or known calendar features.
Optimization uses exact sufficient statistics and analytic gradients. No factor
renormalization is applied inside the optimizer. Output clipping is explicit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from rolling_tensor_backtest import calendar_design, dense_actual


@dataclass(frozen=True)
class TensorConfig:
    rank: int = 12
    spatial: float = 0.001
    temporal: float = 0.001
    ridge: float = 0.0001
    weight_power: float = 0.0
    seasonal: bool = False
    iterations: int = 500
    seed: int = 101
    graph_neighbors: int = 0
    annual_prior: float = 0.0
    calendar_ridge: float = 0.0
    nonnegative_spatial: bool = True
    balanced_initialization: bool = False

    @property
    def name(self):
        return (f'calendar_cp_r{self.rank}_s{self.spatial:g}_t{self.temporal:g}'
                f'_w{self.weight_power:g}_lag{int(self.seasonal)}_k{self.graph_neighbors}'
                f'_a{self.annual_prior:g}_it{self.iterations}'
                f'_cr{self.calendar_ridge:g}_nn{int(self.nonnegative_spatial)}'
                f'_bi{int(self.balanced_initialization)}')


def design(dates, reference):
    # Drop the first weekday indicator, retaining the intercept.
    x = calendar_design(dates, reference)
    return np.delete(x, 1, axis=1)


def mobility_laplacian(y, neighbors=0):
    a = y.sum(axis=2)
    a = np.log1p(a + a.T)
    np.fill_diagonal(a, 0)
    if neighbors:
        keep = np.zeros_like(a, dtype=bool)
        indices = np.argsort(a, axis=1)[:, -min(neighbors, len(a)-1):]
        np.put_along_axis(keep, indices, True, axis=1)
        a *= keep | keep.T
    degree = a.sum(axis=1)
    inv = 1 / np.sqrt(np.maximum(degree, 1e-12))
    a = a * inv[:, None] * inv[None, :]
    l = np.diag(a.sum(axis=1)) - a
    # Mean degree one gives the weight a common scale across resolutions.
    return l / max(np.trace(l) / len(l), 1e-12)


class Objective:
    """Exact mean weighted squared loss, factor ridge, and graph penalties."""
    def __init__(self, y, x, lag, config, laplacian, future_x=None, future_prior=None):
        self.n, _, self.t = y.shape
        self.p = x.shape[1]
        self.r = config.rank
        self.cfg = config
        self.l = laplacian
        self.g = x.T @ x / self.t
        calendar_penalty = np.eye(self.p)
        calendar_penalty[0,0] = 0.0
        self.g += config.calendar_ridge*calendar_penalty/self.t
        self.k = np.einsum('tp,ijt->pij', x, y, optimize=True) / self.t
        self.ks = np.einsum('tp,ijt->pij', x, lag, optimize=True) / self.t
        means = y.mean(axis=2)
        self.weights = np.maximum(means, 0.01) ** (-config.weight_power)
        self.weights /= self.weights.mean()
        self.yy = np.sum(self.weights[:, :, None] * y * y) / y.size
        self.ss = np.sum(self.weights[:, :, None] * lag * lag) / y.size
        self.sy = np.sum(self.weights[:, :, None] * lag * y) / y.size
        if config.annual_prior:
            if future_x is None or future_prior is None:
                raise ValueError('annual prior requires available lagged target observations')
            f = future_prior.shape[2]
            alpha = config.annual_prior
            self.g += alpha*(future_x.T@future_x)/f
            self.k += alpha*np.einsum('tp,ijt->pij',future_x,future_prior,optimize=True)/f
            self.yy += alpha*np.sum(self.weights[:,:,None]*future_prior**2)/future_prior.size
        dx = x[7:] - x[:-7]
        self.d = dx.T @ dx / max(len(dx), 1)
        self.size = self.r * (2*self.n + self.p) + int(config.seasonal)

    def unpack(self, z):
        n, r, p = self.n, self.r, self.p
        a = z[:n*r].reshape(n, r)
        b = z[n*r:2*n*r].reshape(n, r)
        c = z[2*n*r:2*n*r+p*r].reshape(p, r)
        beta = z[-1] if self.cfg.seasonal else 0.0
        return a, b, c, beta

    def __call__(self, z):
        a, b, c, beta = self.unpack(z)
        n, r, p = self.n, self.r, self.p
        coef = np.einsum('ir,jr,pr->pij', a, b, c, optimize=True)
        gc = np.einsum('pq,qij->pij', self.g, coef, optimize=True)
        cross = self.k - beta*self.ks
        w = self.weights / n**2
        loss = 0.5 * (np.sum(w*(coef*gc - 2*coef*cross))
                      + self.yy - 2*beta*self.sy + beta**2*self.ss)
        grad = w*(gc-cross)
        da = np.einsum('pij,jr,pr->ir', grad, b, c, optimize=True)
        db = np.einsum('pij,ir,pr->jr', grad, a, c, optimize=True)
        dc = np.einsum('pij,ir,jr->pr', grad, a, b, optimize=True)
        ridge = self.cfg.ridge
        la, lb = self.l @ a, self.l @ b
        d_c = self.d @ c
        loss += 0.5*ridge*((a*a).sum()/(n*r)+(b*b).sum()/(n*r)+(c*c).sum()/(p*r))
        loss += 0.5*self.cfg.spatial*((a*la).sum()+(b*lb).sum())/(n*r)
        loss += 0.5*self.cfg.temporal*(c*d_c).sum()/r
        da += (ridge*a+self.cfg.spatial*la)/(n*r)
        db += (ridge*b+self.cfg.spatial*lb)/(n*r)
        dc += ridge*c/(p*r)+self.cfg.temporal*d_c/r
        gradient = np.concatenate([da.ravel(), db.ravel(), dc.ravel()])
        if self.cfg.seasonal:
            dbeta = beta*self.ss-self.sy+np.sum(w*coef*self.ks)
            gradient = np.append(gradient, dbeta)
        return float(loss), gradient


def fit(y, dates, lag, config, future_dates=None, future_prior=None):
    started = time.perf_counter()
    scale = max(float(y.mean()), 1.0)
    yn, sn = y / scale, lag / scale
    x = design(dates, dates.min())
    laplacian = mobility_laplacian(y, config.graph_neighbors)
    future_x = None if future_dates is None else design(future_dates,dates.min())
    objective = Objective(yn, x, sn, config, laplacian, future_x,
                          None if future_prior is None else future_prior/scale)
    n, r = y.shape[0], config.rank
    rng = np.random.default_rng(config.seed)
    a = rng.uniform(0.1, 1.0, (n, r))
    b = rng.uniform(0.1, 1.0, (n, r))
    mean = yn.mean(axis=2)
    for _ in range(100):
        a *= (mean @ b) / np.maximum(a @ (b.T @ b), 1e-12)
        b *= (mean.T @ a) / np.maximum(b @ (a.T @ a), 1e-12)
    # Initialization only: fixed scale before the objective is optimized.
    a /= np.maximum(np.linalg.norm(a, axis=0), 1e-8)
    b /= np.maximum(np.linalg.norm(b, axis=0), 1e-8)
    beta = 0.3 if config.seasonal else 0.0
    basis = np.einsum('ir,jr->ijr', a, b).reshape(n*n, r)
    cross = np.einsum('tp,ijt->pij', x, yn-beta*sn, optimize=True).reshape(x.shape[1], -1)
    c = np.linalg.solve(x.T@x+np.eye(x.shape[1]), cross) @ basis
    c = np.linalg.solve(basis.T@basis+1e-5*np.eye(r), c.T).T
    if config.balanced_initialization:
        norms = np.maximum(np.vstack([np.linalg.norm(a,axis=0),np.linalg.norm(b,axis=0),
                                      np.linalg.norm(c,axis=0)]),1e-12)
        common = np.prod(norms,axis=0)**(1/3)
        a *= common/norms[0]
        b *= common/norms[1]
        c *= common/norms[2]
    z = np.concatenate([a.ravel(), b.ravel(), c.ravel()])
    spatial_bound = (0.0,None) if config.nonnegative_spatial else (None,None)
    bounds = [spatial_bound]*(2*n*r)+[(None, None)]*c.size
    if config.seasonal:
        z = np.append(z, beta)
        bounds += [(0.0, 1.0)]
    history = [objective(z)[0]]
    result = minimize(objective, z, method='L-BFGS-B', jac=True, bounds=bounds,
                      callback=lambda z: history.append(objective(z)[0]),
                      options={'maxiter': config.iterations, 'ftol': 1e-10,
                               'gtol': 1e-6, 'maxls': 30, 'maxcor': 15})
    a, b, c, beta = objective.unpack(result.x)
    return {'a': a, 'b': b, 'c': c, 'beta': float(beta), 'scale': scale,
            'reference': dates.min(), 'config': asdict(config),
            'fit_seconds': time.perf_counter()-started, 'iterations': result.nit,
            'success': bool(result.success), 'message': str(result.message),
            'objective_history': history, 'parameters': objective.size,
            'gradient_inf': float(np.abs(result.jac).max())}


def predict(model, dates, lag):
    h = design(dates, model['reference']) @ model['c']
    correction = np.einsum('ir,jr,tr->ijt', model['a'], model['b'], h, optimize=True)
    raw = model['scale']*correction+model['beta']*lag
    return np.maximum(raw, 0.0), float(np.mean(raw < 0))


def prepare(daily, window, n, seasonal, annual_prior=False):
    # This wrapper refuses to read post-cutoff outcomes for any fitting input.
    history = daily[daily.date < window.cutoff]
    y, dates = dense_actual(history, window.training_start, window.cutoff, n)
    target = pd.date_range(window.target_start, periods=28)
    train_lag = np.zeros_like(y)
    future_lag = np.zeros((n, n, len(target)))
    if seasonal or annual_prior:
        if seasonal and dates.min()-pd.Timedelta(days=364) < history.date.min():
            raise ValueError('annual-lag training history is incomplete')
        if target.max()-pd.Timedelta(days=364) >= window.cutoff:
            raise ValueError('annual-lag forecast would use unavailable outcomes')
        recent = history[history.date >= window.cutoff-pd.Timedelta(days=28)].trips.sum()
        prior = history[(history.date >= window.cutoff-pd.Timedelta(days=392)) &
                        (history.date < window.cutoff-pd.Timedelta(days=364))].trips.sum()
        rho = recent / max(prior, 1)
        if seasonal:
            train_lag, _ = dense_actual(history, dates.min()-pd.Timedelta(days=364),
                                        window.cutoff-pd.Timedelta(days=364), n)
        future_lag, _ = dense_actual(history, target.min()-pd.Timedelta(days=364),
                                     target.max()-pd.Timedelta(days=363), n)
        train_lag *= rho
        future_lag *= rho
    return y, dates, train_lag, target, future_lag
