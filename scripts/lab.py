"""Deterministic CPU demonstrations of projection, alpha blending and gradients."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def project_cov(mean, cov, focal=800.):
    x, y, z = mean
    if z <= 0:
        raise ValueError('Mean must be in front of the camera')
    j = np.array([[focal/z, 0, -focal*x/z**2], [0, focal/z, -focal*y/z**2]])
    return j @ cov @ j.T

def composite(colors, alphas, background):
    c, t = np.zeros(3), 1.
    weights = []
    for color, alpha in zip(colors, alphas):
        weights.append(t * alpha)
        c += t * alpha * np.asarray(color)
        t *= 1 - alpha
    return c + t * np.asarray(background), weights, t

def fit_center(steps=350):
    axis = np.linspace(-2, 2, 90)
    x, y = np.meshgrid(axis, axis)
    grid = np.stack([x, y], axis=-1)
    target_mu = np.array([.5, .3])
    mu = np.array([-.5, -.35])
    scale = .5
    def kernel(center):
        return np.exp(-np.sum((grid-center)**2, axis=-1)/(2*scale**2))
    target = kernel(target_mu)
    initial = kernel(mu)
    history = []
    for _ in range(steps):
        pred = kernel(mu)
        residual = pred-target
        history.append(float(np.mean(residual**2)))
        grad = 2*np.mean((residual*pred)[...,None]*(grid-mu)/scale**2, axis=(0,1))
        mu -= .8*grad
    return initial, target, kernel(mu), np.array(history), mu, target_mu

def run_checks():
    cov = np.diag([.02**2, .01**2, .03**2])
    screen = project_cov([0,0,2], cov)
    np.testing.assert_allclose(screen, np.diag([64,16]))
    np.testing.assert_allclose(project_cov([0,0,4], cov), screen/4)
    red, weights, residual = composite([[1,0,0],[0,0,1]],[.6,.5],[0,0,0])
    blue, _, _ = composite([[0,0,1],[1,0,0]],[.5,.6],[0,0,0])
    np.testing.assert_allclose(red, [.6,0,.2])
    np.testing.assert_allclose(blue, [.3,0,.5])
    np.testing.assert_allclose(sum(weights)+residual, 1.)
    white, _, _ = composite([[1,0,0],[0,0,1]],[.6,.5],[1,1,1])
    np.testing.assert_allclose(white, [.8,.2,.4])
    p, mu, s, h = .8, .2, .7, 1e-5
    f = lambda center: np.exp(-(p-center)**2/(2*s*s))
    analytic = f(mu)*(p-mu)/(s*s)
    numeric = (f(mu+h)-f(mu-h))/(2*h)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-8)
    _, _, _, history, fitted, target = fit_center()
    assert history[-1] < history[0]*1e-6
    np.testing.assert_allclose(fitted, target, atol=1e-4)
    result = {'screen_covariance':screen.tolist(),'red_front':red.tolist(),
              'blue_front':blue.tolist(),'gradient_absolute_error':float(abs(analytic-numeric)),
              'fit_initial_loss':float(history[0]),'fit_final_loss':float(history[-1]),
              'fitted_center':fitted.tolist(),'checks':'passed'}
    out = ROOT/'output'/'lab_results.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    run_checks()
