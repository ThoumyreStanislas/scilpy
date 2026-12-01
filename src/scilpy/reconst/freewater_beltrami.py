# -*- coding: utf-8 -*-
"""
Free-water DTI estimated with a Beltrami regularized gradient descent.

The code in this file is based on code written by Marc Golub in:
https://github.com/mvgolub/FW-DTI-Beltrami/

IMPORTANT: everything in this module works with b-values expressed in
ms/um^2 (e.g. b=1000 s/mm^2 -> 1) and diffusivities expressed in um^2/ms
(e.g. 3e-3 mm^2/s -> 3). Use `scale_bvals_for_beltrami` (or divide by 1000)
before building the gradient table.

References
----------

[1] Pasternak O, Maier-Hein K, Baumgartner C, Shenton ME, Rathi Y,
    Westin C-F. The Estimation of FreeWater Corrected Diffusion Tensors.
    In: Westin C-F, Vilanova A, Burgeth B, editors. Visualization and
    Processing of Tensors and Higher Order Descriptors for Multi-Valued
    Data. Mathematics and Visualization. Berlin, Heidelberg: 
    Springer; 2014. pp. 249–270. doi: 10.1007/978-3-642-54301-2_11.
[2] Ould Ismail AA, Parker D, Fernandez M, et al. Freewater EstimatoR
    using iNtErpolated iniTialization (FERNET): Toward Accurate Estimation
    of Free Water in Peritumoral Region Using Single-Shell Diffusion
    MRI Data.; 2019. doi: 10.1101/796615.
[3] Garyfallidis E, Brett M, Amirbekian B, et al. Dipy, a library for the
    analysis of diffusion MRI data. Front Neuroinform 2014;8:8 
    doi: 10.3389/fninf.2014.00008.
[4] Henriques RN, Rokem A, Garyfallidis E, St-Jean S, Peterson ET, Correia MM.
    [Re] Optimization of a free water elimination two-compartment model for 
    diffusion tensor imaging. Neuroscience; 2017. doi: 10.1101/108795.
[5] Golub M, Neto Henriques R, Gouveia Nunes R. Free-water DTI estimates
    from single b-value data might seem plausible but must be interpreted
    with care. Magn Reson Med. 2021;85(5):2537-2551.
[6] Pasternak O, Sochen N, Gur Y, Intrator N, Assaf Y. Free water
    elimination and mapping from diffusion MRI. Magn Reson Med.
    2009;62(3):717-730.
"""

# The code in this file is based on code written by Marc Golub
# in: https://github.com/mvgolub/FW-DTI-Beltrami/
#
# We provide the full license to the code below:
#
# Unless otherwise specified by LICENSE.txt files in individual
# directories, or within individual files or functions, all code is:

# Copyright (c) 2008-2023, Marc Golub
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:

#     * Redistributions of source code must retain the above copyright
#        notice, this list of conditions and the following disclaimer.

#     * Redistributions in binary form must reproduce the above
#        copyright notice, this list of conditions and the following
#        disclaimer in the documentation and/or other materials provided
#        with the distribution.

#     * Neither the name of Marc Golub nor the names of any
#        contributors may be used to endorse or promote products derived
#        from this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import inspect
import logging

from dipy.core.gradients import gradient_table
from dipy.core.onetime import auto_attr
from dipy.reconst.base import ReconstModel
from dipy.reconst.dki import _positive_evals
from dipy.reconst.dti import (TensorFit, design_matrix, lower_triangular,
                              eig_from_lo_tri, MIN_POSITIVE_SIGNAL,
                              ols_fit_tensor, fractional_anisotropy,
                              mean_diffusivity)
from dipy.reconst.vec_val_sum import vec_val_vect
import numpy as np

MAX_DIFFUSIVITY = 5
MIN_DIFFUSIVITY = 0.01


def model_prediction(model_params, gtab, S0, Diso):
    """
    Predict the signal of the free-water DTI model.

    Parameters
    ----------
    model_params: np.ndarray (..., 13)
        Eigenvalues (3), eigenvectors (9) and tissue fraction (1).
    gtab: GradientTable
        Gradient table (b-values in ms/um^2).
    S0: float or np.ndarray
        Non diffusion-weighted signal.
    Diso: float
        Diffusivity of free water, in um^2/ms.

    Returns
    -------
    S: np.ndarray (..., N)
        Predicted signal.
    """
    evals = model_params[..., :3]
    evecs = model_params[..., 3:12].reshape(model_params.shape[:-1] + (3, 3))
    fraction = model_params[..., 12][..., None]
    qform = vec_val_vect(evecs, evals)
    lower_tissue = lower_triangular(qform, b0=S0)
    lower_water = np.copy(lower_tissue)
    lower_water[..., 0] = Diso
    lower_water[..., 1] = 0
    lower_water[..., 2] = Diso
    lower_water[..., 3] = 0
    lower_water[..., 4] = 0
    lower_water[..., 5] = Diso
    H = design_matrix(gtab)
    Stissue = fraction * np.exp(np.einsum('...j,ij->...i', lower_tissue, H))
    Swater = (1 - fraction) * np.exp(np.einsum('...j,ij->...i',
                                               lower_water, H))
    mask = _positive_evals(evals[..., 0], evals[..., 1], evals[..., 2])
    return (Stissue + Swater) * mask[..., None]


class Manifold():
    """
    Tensor field seen as a manifold, on which the Beltrami flow and the data
    fidelity gradient are computed.
    """

    def __init__(self, design_matrix, model_params, attenuations, fmin, fmax,
                 Diso=3, beta=1, mask=None, zooms=None):

        # Manifold shape
        self.shape = model_params.shape[:-1]

        # Diffusion parameters
        evals = model_params[..., 0:3]
        evecs = model_params[..., 3:12].reshape(self.shape + (3, 3))
        lowtri = lower_triangular(vec_val_vect(evecs, evals), b0=None)

        # Scaled diffusion parameters
        self.X = np.copy(lowtri)
        self.X[..., [1, 3, 4]] *= np.sqrt(2)

        # Design matrix
        self.design_matrix = design_matrix

        # Scaled design matrix
        self.dH = np.copy(design_matrix)
        self.dH[..., [1, 3, 4]] *= np.sqrt(2)

        # Metric ratio
        self.beta = beta

        # Mask
        if mask is None:
            self.mask = np.ones(model_params.shape[:-1]).astype(bool)
        else:
            self.mask = mask.astype(bool)

        # Masks for derivatives,
        # to avoid unstable derivatives at the mask boundary
        nx, ny, nz = self.mask.shape
        shift_fx = np.append(np.arange(1, nx), nx - 1)
        shift_fy = np.append(np.arange(1, ny), ny - 1)
        shift_fz = np.append(np.arange(1, nz), nz - 1)
        shift_bx = np.append(0, np.arange(nx - 1))
        shift_by = np.append(0, np.arange(ny - 1))
        shift_bz = np.append(0, np.arange(nz - 1))
        self.mask_forward_x = self.mask[shift_fx, ...] * self.mask
        self.mask_forward_y = self.mask[:, shift_fy, :] * self.mask
        self.mask_forward_z = self.mask[..., shift_fz] * self.mask
        self.mask_backward_x = self.mask[shift_bx, ...] * self.mask
        self.mask_backward_y = self.mask[:, shift_by, :] * self.mask
        self.mask_backward_z = self.mask[..., shift_bz] * self.mask

        # Voxel resolution
        if zooms is None:
            self.zooms = np.array([1., 1., 1.])
        else:
            zooms = np.asarray(zooms, dtype=float)
            self.zooms = zooms / np.min(zooms)

        # flattened free water tensor components
        self.flat_Diso = np.zeros(self.flat_lowtri.shape)
        self.flat_Diso[..., [0, 2, 5]] = Diso

        # flattened attenuations
        self.flat_attenuations = attenuations[self.mask, :]

        # flattened tissue fraction
        self.flat_fraction = model_params[self.mask, 12][..., None]

        # flattened lower and upper limits for tisue fraction
        self.flat_fmin = fmin[self.mask][..., None]
        self.flat_fmax = fmax[self.mask][..., None]

        # Increment matrices
        self.flat_beltrami = np.zeros(self.flat_fraction.shape[:-1] + (6, ))
        self.flat_fidelity = np.zeros(self.flat_fraction.shape[:-1] + (6, ))
        self.flat_df = np.zeros(self.flat_fraction.shape)

        # cost
        self.flat_cost = np.zeros(self.flat_fraction.shape)
        self.flat_g = np.zeros(self.flat_fraction.shape)
        self.unstable_mask = np.zeros(self.flat_fraction.shape, dtype=bool)

    @staticmethod
    def forward_difference(array, d, axis):
        """ Forward finite difference, (a[i + 1] - a[i]) / d. """
        n = array.shape[axis]
        shift = np.append(np.arange(1, n), n - 1)
        if axis == 0:
            return (array[shift, ...] - array) / d
        elif axis == 1:
            return (array[:, shift, ...] - array) / d
        elif axis == 2:
            return (array[..., shift, :] - array) / d

    @staticmethod
    def backward_difference(array, d, axis):
        """ Backward finite difference, (a[i] - a[i - 1]) / d. """
        n = array.shape[axis]
        shift = np.append(0, np.arange(n - 1))
        if axis == 0:
            return (array - array[shift, ...]) / d
        elif axis == 1:
            return (array - array[:, shift, ...]) / d
        elif axis == 2:
            return (array - array[..., shift, :]) / d

    @property
    def flat_lowtri(self):
        out = np.copy(self.X[self.mask, :])
        out[..., [1, 3, 4]] *= 1 / np.sqrt(2)
        return out

    def compute_beltrami(self):
        """ Computes the Beltrami increment (regularization term). """
        # Computing derivatives
        dx, dy, dz = self.zooms
        X_dx = (Manifold.forward_difference(self.X, dx, 0)
                * self.mask_forward_x[..., None])
        X_dy = (Manifold.forward_difference(self.X, dy, 1)
                * self.mask_forward_y[..., None])
        X_dz = (Manifold.forward_difference(self.X, dz, 2)
                * self.mask_forward_z[..., None])

        # Computing the Manifold metric (Euclidean)
        g11 = np.sum(X_dx * X_dx, axis=-1) * self.beta + 1.
        g12 = np.sum(X_dx * X_dy, axis=-1) * self.beta
        g22 = np.sum(X_dy * X_dy, axis=-1) * self.beta + 1.
        g13 = np.sum(X_dx * X_dz, axis=-1) * self.beta
        g23 = np.sum(X_dy * X_dz, axis=-1) * self.beta
        g33 = np.sum(X_dz * X_dz, axis=-1) * self.beta + 1.

        # Computing inverse metric
        gdet = (g12 * g13 * g23 * 2 + g11 * g22 * g33
                - g22 * g13**2
                - g33 * g12**2
                - g11 * g23**2)

        # Unstable values
        unstable_g = np.logical_or(gdet <= 0, gdet >= 1000) * self.mask
        gdet[unstable_g] = 1
        g11[unstable_g] = 1
        g12[unstable_g] = 0
        g22[unstable_g] = 1
        g13[unstable_g] = 0
        g23[unstable_g] = 0
        g33[unstable_g] = 1

        # The inverse
        ginv11 = (g22 * g33 - g23**2) / gdet
        ginv22 = (g11 * g33 - g13**2) / gdet
        ginv33 = (g11 * g22 - g12**2) / gdet
        ginv12 = (g13 * g23 - g12 * g33) / gdet
        ginv13 = (g12 * g23 - g13 * g22) / gdet
        ginv23 = (g12 * g13 - g11 * g23) / gdet

        # Computing Beltrami increments
        # auxiliary matrices
        g = np.sqrt(gdet)[..., None]
        g11 = ginv11[..., None]
        g12 = ginv12[..., None]
        g22 = ginv22[..., None]
        g13 = ginv13[..., None]
        g23 = ginv23[..., None]
        g33 = ginv33[..., None]
        Ax = g11 * X_dx + g12 * X_dy + g13 * X_dz
        Ay = g12 * X_dx + g22 * X_dy + g23 * X_dz
        Az = g13 * X_dx + g23 * X_dy + g33 * X_dz

        beltrami = (Manifold.backward_difference(g * Ax, dx, 0)
                    * self.mask_backward_x[..., None])
        beltrami += (Manifold.backward_difference(g * Ay, dy, 1)
                     * self.mask_backward_y[..., None])
        beltrami += (Manifold.backward_difference(g * Az, dz, 2)
                     * self.mask_backward_z[..., None])
        beltrami *= 1 / g

        self.flat_beltrami[...] = beltrami[self.mask]

        # Save the unstable voxels masks
        self.unstable_mask = unstable_g[self.mask][..., None]

        # Save sqrt(det(g))
        self.flat_g[..., 0] = g[self.mask, 0]

    def _compute_attenuations(self):
        Awater = np.exp(np.einsum('...j,ij->...i', self.flat_Diso,
                                  self.design_matrix))
        Atissue = np.exp(np.einsum('...j,ij->...i', self.flat_lowtri,
                                   self.design_matrix))
        Cwater = (1 - self.flat_fraction) * Awater
        Ctissue = self.flat_fraction * Atissue
        return Awater, Atissue, Cwater, Ctissue

    def compute_fidelity(self):
        """ Computes the data fidelity increments (tensor and fraction). """
        Awater, Atissue, Cwater, Ctissue = self._compute_attenuations()
        Amodel = Ctissue + Cwater
        Adiff = Amodel - self.flat_attenuations
        np.einsum('...i,ij->...j', -1 * Adiff * Ctissue,
                  self.dH, out=self.flat_fidelity)
        np.sum(-1 * (Atissue - Awater) * Adiff, axis=-1,
               out=self.flat_df[..., 0])

    def compute_cost(self):
        """ Computes the (half) mean squared error of the model, per voxel."""
        _, _, Cwater, Ctissue = self._compute_attenuations()
        Amodel = Ctissue + Cwater
        k = Amodel.shape[-1]
        self.flat_cost[..., 0] = np.sum(
            (Amodel - self.flat_attenuations)**2, axis=-1) / k
        self.flat_cost *= 1 / 2

    @property
    def update_mask(self):
        # Only update stable voxels
        return ~self.unstable_mask

    def update(self, dt, alpha):
        """
        One gradient descent step.

        Parameters
        ----------
        dt: float
            Learning rate (time step).
        alpha: float
            Weight of the Beltrami regularization term.
        """
        self.compute_beltrami()
        self.compute_fidelity()

        # Only update stable voxels
        self.flat_beltrami *= self.update_mask
        self.flat_fidelity *= self.update_mask
        self.flat_df *= self.update_mask

        # Update parameters
        self.X[self.mask, :] += dt * (self.flat_fidelity +
                                      self.flat_beltrami * alpha)
        self.flat_fraction += dt * self.flat_df

        # constrain the tissue fraction to its lower and upper bounds
        np.clip(self.flat_fraction, self.flat_fmin, self.flat_fmax,
                out=self.flat_fraction)

        # update cost
        self.compute_cost()

    @auto_attr
    def parameters(self):
        dti_params = eig_from_lo_tri(self.flat_lowtri)
        out = np.zeros(self.shape + (13, ))
        out[self.mask, 0:12] = dti_params
        out[self.mask, 12] = self.flat_fraction[..., 0]
        return out


class BeltramiModel(ReconstModel):
    """
    Free-water DTI model fitted with a Beltrami regularized gradient descent
    [1, 2].

    Parameters
    ----------
    gtab: GradientTable
        Gradient table. B-values must be in ms/um^2 (b=1000 s/mm^2 -> 1).
    init_method: str or callable
        Method used to initialize the tissue fraction. One of the keys of
        `init_methods` ('S0', 'MD', 'hybrid', ...) or a function with the
        signature f(signal, gtab, **kwargs) -> (f0, fmin, fmax).
    **kwargs:
        Initialization options: Diso, Stissue, Swater, min_tissue_diff,
        max_tissue_diff, tissue_MD.
        Fit options: iterations, learning_rate, zooms, metric_ratio,
        reg_weight, Diso.
    """

    def __init__(self, gtab, init_method='MD', **kwargs):
        ReconstModel.__init__(self, gtab)
        if not callable(init_method):
            try:
                init_method = init_methods[init_method]
            except KeyError:
                raise ValueError(
                    '"{}" is not a known init method, the init method '
                    'should either be a function or one of: {}'
                    .format(init_method, list(init_methods.keys())))
        self.init_method = init_method
        self.kwargs = kwargs
        self.design_matrix = design_matrix(self.gtab)
        init_keys = ('Diso', 'Stissue', 'Swater', 'min_tissue_diff',
                     'max_tissue_diff', 'tissue_MD')
        self.init_kwargs = {k: kwargs[k] for k in init_keys if k in kwargs}
        fit_keys = ('iterations', 'learning_rate', 'zooms', 'metric_ratio',
                    'reg_weight', 'Diso')
        self.fit_kwargs = {k: kwargs[k] for k in fit_keys if k in kwargs}

    def predict(self, model_params, S0=1):
        Diso = self.init_kwargs.get('Diso', 3)
        return model_prediction(model_params, self.gtab, S0, Diso)

    def _init_method_kwargs(self):
        """ Only keep the init kwargs accepted by the init method. """
        params = inspect.signature(self.init_method).parameters
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return self.init_kwargs
        return {k: v for k, v in self.init_kwargs.items() if k in params}

    def fit(self, data, mask=None):
        """
        Fit the model.

        Parameters
        ----------
        data: np.ndarray (X, Y, Z, N)
            Diffusion data. Must be a 3D volume (Beltrami regularization
            uses spatial derivatives).
        mask: np.ndarray (X, Y, Z), optional
            Mask of the voxels to fit.

        Returns
        -------
        fit: BeltramiFit
        """
        if data.ndim != 4:
            raise ValueError("Data must be 4D (X, Y, Z, N) to compute the "
                             "Beltrami regularization.")

        if mask is not None:
            if mask.shape != data.shape[:-1]:
                raise ValueError("Mask is not the same shape as data.")
            mask = mask.astype(bool, copy=False)
        else:
            mask = np.ones(data.shape[:-1], dtype=bool)

        # Initializing tissue volume fraction
        data = np.maximum(data, MIN_POSITIVE_SIGNAL)
        masked_data = data[mask, :]
        f0 = np.zeros(data.shape[:-1])
        fmin = np.zeros(data.shape[:-1])
        fmax = np.ones(data.shape[:-1])
        f0[mask], fmin[mask], fmax[mask] = self.init_method(
            masked_data, self.gtab, **self._init_method_kwargs())
        np.clip(f0, fmin, fmax, out=f0)

        # Initializing tissue tensor
        init_params = np.zeros(data.shape[:-1] + (13, ))
        Diso = self.init_kwargs.get('Diso', 3)
        min_tissue_diff = self.init_kwargs.get('min_tissue_diff', 0.001)
        max_tissue_diff = self.init_kwargs.get('max_tissue_diff', 2.5)
        init_params[mask, 0:12] = tensor_init(masked_data, self.gtab,
                                              f0[mask],
                                              min_tissue_diff=min_tissue_diff,
                                              max_tissue_diff=max_tissue_diff,
                                              Diso=Diso)
        init_params[mask, 12] = f0[mask]

        # Voxels with implausible tissue MD are considered as pure water.
        md_tissue = np.mean(init_params[..., :3], axis=-1)
        init_params[md_tissue >= 1.5, :] = 0

        # Run gradient descent
        atten, gtab = get_attenuations(data, self.gtab)
        D = design_matrix(gtab)
        beltrami_params = gradient_descent(D, init_params,
                                           atten, fmin, fmax, mask,
                                           **self.fit_kwargs)

        fit = BeltramiFit(self, beltrami_params)

        # Add the initialization parameters to Class instance (for debugging)
        fit.initial_guess = init_params
        fit.finterval = np.stack((fmin, fmax), axis=-1)

        return fit


class BeltramiFit(TensorFit):
    """ Fit of the BeltramiModel. """

    def __init__(self, model, model_params):
        TensorFit.__init__(self, model, model_params, model_S0=None)

    @property
    def f(self):
        """ Tissue volume fraction. """
        return self.model_params[..., 12]

    @property
    def fw(self):
        """ Free water volume fraction. """
        return 1 - self.model_params[..., 12]

    @property
    def fwmin(self):
        return 1 - self.finterval[..., 1]

    @property
    def fwmax(self):
        return 1 - self.finterval[..., 0]

    @property
    def fw0(self):
        """ Free water volume fraction at initialization. """
        return 1 - self.initial_guess[..., 12]

    @property
    def fa0(self):
        return fractional_anisotropy(self.initial_guess[..., 0:3])

    @property
    def md0(self):
        return mean_diffusivity(self.initial_guess[..., 0:3])

    def predict(self, gtab, S0=1):
        Diso = self.model.fit_kwargs.get('Diso', 3)
        return model_prediction(self.model_params, gtab, S0, Diso)


def _ols_fit_tensor(design_matrix, data):
    """
    Wrapper around dipy's ols_fit_tensor. Recent versions of dipy return a
    tuple (params, extra).
    """
    out = ols_fit_tensor(design_matrix, data)
    if isinstance(out, tuple):
        out = out[0]
    return out


def get_attenuations(signal, gtab):
    """
    Normalizes the signal by the mean b0 and clips non realistic
    attenuations. A 'dummy' b0 (attenuation of 1) is added as first volume.

    Returns
    -------
    this_Ak: np.ndarray (..., K + 1)
        Attenuations, with a dummy b0 as first volume.
    this_gtab: GradientTable
        Gradient table matching this_Ak.
    """
    # Averaging S0 and getting normalized attenuations
    b0_inds = gtab.b0s_mask
    S0 = np.mean(signal[..., b0_inds], axis=-1)
    Sk = signal[..., ~b0_inds]
    Ak = Sk / S0[..., None]

    # Correcting non realistic attenuations
    bvals = gtab.bvals[~b0_inds]
    bvecs = gtab.bvecs[~b0_inds]
    Amin = np.exp(-bvals * MAX_DIFFUSIVITY)
    Amin = np.tile(Amin, Ak.shape[:-1] + (1, ))
    Amax = np.exp(-bvals * MIN_DIFFUSIVITY)
    Amax = np.tile(Amax, Ak.shape[:-1] + (1, ))
    np.clip(Ak, Amin, Amax, out=Ak)

    # Adding 'dummy' b0 zero data to attenuations and gtab
    bvals = np.insert(bvals, 0, 0)
    bvecs = np.insert(bvecs, 0, np.array([0, 0, 0]), axis=0)
    this_gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
    this_Ak = np.ones(Ak.shape[:-1] + (Ak.shape[-1] + 1, ))
    this_Ak[..., 1:] = Ak

    return this_Ak, this_gtab


def fraction_init_s0(signal, gtab, Diso=3, Stissue=None, Swater=None,
                     min_tissue_diff=0.001, max_tissue_diff=2.5):
    """
    Initializes the tissue fraction from the b0 signal intensity.

    Returns
    -------
    f0, fmin, fmax: np.ndarray
        Initial tissue fraction and its lower and upper bounds.
    """
    S0 = np.mean(signal[..., gtab.b0s_mask], axis=-1)
    if Stissue is None or Swater is None:
        Stissue = np.percentile(S0, 75)
        Swater = np.percentile(S0, 95)
        logging.info('Estimated Stissue = {}, Swater = {}'
                     .format(Stissue, Swater))

    # Normalized attenuations
    Ak, this_gtab = get_attenuations(signal, gtab)
    Ak = Ak[..., 1:]
    bvals = this_gtab.bvals[1:]  # non zero bvals
    Awater = np.exp(-bvals * Diso)
    Awater = np.tile(Awater, Ak.shape[:-1] + (1, ))

    # Min and Max attenuations expected in tissue
    Atissue_min = np.exp(-bvals * max_tissue_diff)
    Atissue_max = np.exp(-bvals * min_tissue_diff)

    # Initial volume fraction
    f0 = 1 - np.log(S0 / Stissue) / np.log(Swater / Stissue)

    # Min and Max volume fraction
    fmin = np.min(Ak - Awater, axis=-1) / np.max(Atissue_max - Awater,
                                                 axis=-1)
    fmax = np.max(Ak - Awater, axis=-1) / np.min(Atissue_min - Awater,
                                                 axis=-1)
    fmin[fmin <= 0] = 0.0001
    fmin[fmin >= 1] = 1 - 0.0001
    fmax[fmax <= 0] = 0.0001
    fmax[fmax >= 1] = 1 - 0.0001

    return f0, fmin, fmax


def fraction_init_md(signal, gtab, Diso=3, tissue_MD=0.6):
    """
    Initializes the tissue fraction from the mean diffusivity of a standard
    DTI fit on the highest shell.

    Returns
    -------
    f0, fmin, fmax: np.ndarray
        Initial tissue fraction and its lower and upper bounds.
    """
    bvals = gtab.bvals
    bvecs = gtab.bvecs
    b0s_mask = gtab.b0s_mask
    max_bval = np.max(bvals[~b0s_mask])

    selected = np.logical_or(b0s_mask, bvals == max_bval)
    mbvals = np.where(b0s_mask[selected], 0, bvals[selected])
    mbvecs = bvecs[selected, :]
    mgtab = gradient_table(mbvals, bvecs=mbvecs, b0_threshold=0)
    msignal = signal[..., selected]

    # Conventional DTI
    dti_params = _ols_fit_tensor(design_matrix(mgtab), msignal)
    eigvals = dti_params[..., 0:3]
    MD = np.mean(eigvals, axis=-1)  # mean diffusivity

    # Initial volume fraction
    Awater = np.exp(-max_bval * Diso)
    Atissue = np.exp(-max_bval * tissue_MD)
    f0 = (np.exp(-max_bval * MD) - Awater) / (Atissue - Awater)

    # Min and Max volume fractions
    fmin = np.ones(f0.shape) * 0.0001
    fmax = np.ones(f0.shape) * (1 - 0.0001)

    return f0, fmin, fmax


def fraction_init_hybrid(signal, gtab, Diso=3, Stissue=None, Swater=None,
                         min_tissue_diff=0.001, max_tissue_diff=2.5,
                         tissue_MD=0.6):
    """
    Initializes the tissue fraction from a combination of the S0 and MD
    initializations.

    Returns
    -------
    f0, fmin, fmax: np.ndarray
        Initial tissue fraction and its lower and upper bounds.
    """
    f_S0, fmin, fmax = fraction_init_s0(signal, gtab, Diso=Diso,
                                        Stissue=Stissue, Swater=Swater,
                                        min_tissue_diff=min_tissue_diff,
                                        max_tissue_diff=max_tissue_diff)
    f_MD, _, _ = fraction_init_md(signal, gtab, Diso=Diso,
                                  tissue_MD=tissue_MD)
    # hybrid initialization
    alpha = np.copy(f_S0)
    np.clip(alpha, 0.0001, 0.9999, out=alpha)
    np.clip(f_S0, fmin, fmax, out=f_S0)
    np.clip(f_MD, 0.0001, 0.9999, out=f_MD)
    f0 = (f_MD**alpha) * (f_S0**(1 - alpha))

    return f0, fmin, fmax


def tensor_init(signal, gtab, fraction, Diso=3, min_tissue_diff=0.001,
                max_tissue_diff=2.5):
    """
    Initializes the tissue tensor with a standard DTI fit on the free-water
    corrected signal.

    Note: min_tissue_diff and max_tissue_diff are currently unused (kept for
    compatibility with the original implementation).

    Returns
    -------
    dti_params: np.ndarray (..., 12)
        Eigenvalues and eigenvectors of the tissue tensor.
    """
    Ak, this_gtab = get_attenuations(signal, gtab)
    bvals = this_gtab.bvals

    # correcting the attenuations for free water
    f = fraction[..., None]
    Awater = np.exp(-bvals * Diso)
    Awater = np.tile(Awater, Ak.shape[:-1] + (1, ))
    Atissue = (Ak - (1 - f) * Awater) / f
    np.clip(Atissue, 0.0001, 0.9999, out=Atissue)

    # applying standard DTI to corrected signal
    dti_params = _ols_fit_tensor(design_matrix(this_gtab), Atissue)

    return dti_params


def gradient_descent(design_matrix, initial_guess, attenuations, fmin, fmax,
                     mask, iterations=100, learning_rate=0.01, metric_ratio=1,
                     reg_weight=1, Diso=3, zooms=None):
    """
    Beltrami regularized gradient descent. The regularization is turned off
    for the second half of the iterations.

    Returns
    -------
    params: np.ndarray (..., 13)
        Eigenvalues, eigenvectors and tissue fraction.
    """
    # cropping the non zero information from the data
    Ak = attenuations[..., 1:]
    H = design_matrix[1:, :-1]

    # Initializing manifold
    manifold = Manifold(H, initial_guess, Ak, fmin, fmax, Diso=Diso,
                        beta=metric_ratio, mask=mask, zooms=zooms)

    for i in range(iterations):
        # At half iterations, turn off the regularization term
        if i == iterations // 2:
            reg_weight = 0

        # Update the manifold
        manifold.update(learning_rate, reg_weight)
        logging.debug('Iteration {}/{}: mean cost = {}'.format(
            i + 1, iterations, np.mean(manifold.flat_cost)))

    # Return the estimated parameters
    return manifold.parameters


init_methods = {'S0': fraction_init_s0,
                's0': fraction_init_s0,
                'b0': fraction_init_s0,
                'md': fraction_init_md,
                'MD': fraction_init_md,
                'mean_diffusivity': fraction_init_md,
                'hybrid': fraction_init_hybrid,
                'interp': fraction_init_hybrid,
                'log_linear': fraction_init_hybrid}
