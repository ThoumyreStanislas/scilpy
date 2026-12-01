# -*- coding: utf-8 -*-
from dipy.core.gradients import gradient_table
import numpy as np
import pytest

from scilpy.reconst.freewater_beltrami import (BeltramiModel, Manifold,
                                               model_prediction)


def _get_phantom():
    rng = np.random.default_rng(1234)
    bvecs = rng.normal(size=(60, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1)[:, None]
    bvecs = np.vstack([np.zeros((5, 3)), bvecs])
    # b-values in ms/um^2
    bvals = np.r_[np.zeros(5), np.ones(30), 2 * np.ones(30)]
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)

    shape = (8, 8, 4)
    params = np.zeros(shape + (13,))
    params[..., :3] = [1.6, 0.4, 0.4]
    params[..., 3:12] = np.eye(3).ravel()
    tissue_fraction = np.full(shape, 0.7)
    tissue_fraction[4:] = 0.9
    params[..., 12] = tissue_fraction
    data = model_prediction(params, gtab, 1000., 3)
    return gtab, data, 1 - tissue_fraction


def test_model_prediction_pure_water():
    bvals = np.r_[0, np.ones(6)]
    bvecs = np.vstack([[0, 0, 0], np.eye(3), -np.eye(3)])
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
    params = np.zeros((1, 13))
    params[:, :3] = [1., 1., 1.]
    params[:, 3:12] = np.eye(3).ravel()
    params[:, 12] = 0  # Only free water
    S = model_prediction(params, gtab, 1., 3)
    assert np.allclose(S[0, 1:], np.exp(-3))
    assert np.allclose(S[0, 0], 1)


def test_backward_difference():
    a = np.arange(5, dtype=float)[:, None, None, None] ** 2
    a = np.tile(a, (1, 2, 2, 1))
    out = Manifold.backward_difference(a, 1., 0)
    assert np.allclose(out[1:, 0, 0, 0], [1, 3, 5, 7])
    assert np.allclose(out[0], 0)


@pytest.mark.parametrize('init_method', ['MD', 'S0', 'hybrid'])
def test_fit_no_noise(init_method):
    gtab, data, gt_fw = _get_phantom()
    model = BeltramiModel(gtab, init_method=init_method, Stissue=700,
                          Swater=1000, iterations=20, learning_rate=0.01)
    fit = model.fit(data)

    assert fit.model_params.shape == data.shape[:-1] + (13,)
    assert np.all(np.isfinite(fit.fw))
    assert np.all(fit.fw >= 0) and np.all(fit.fw <= 1)
    # The gradient descent should not increase the error on the free water
    err_init = np.mean(np.abs(fit.fw0 - gt_fw))
    err_final = np.mean(np.abs(fit.fw - gt_fw))
    assert err_final <= err_init + 1e-6


def test_fit_wrong_mask_shape():
    gtab, data, _ = _get_phantom()
    model = BeltramiModel(gtab)
    with pytest.raises(ValueError):
        model.fit(data, mask=np.ones((2, 2, 2)))


def test_unknown_init_method():
    gtab, _, _ = _get_phantom()
    with pytest.raises(ValueError):
        BeltramiModel(gtab, init_method='unknown')
