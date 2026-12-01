#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute Free Water maps [1] and free-water corrected DTI metrics using a
Beltrami regularized gradient descent [2, 3].
This script supports both single and multi-shell data.

The tissue fraction is first initialized (see --init_method), then the tissue
tensor and the tissue fraction are jointly optimized by gradient descent. A
Beltrami regularization (spatial smoothing of the tensor field) is applied
during the first half of the iterations.

By default, will output all available metrics, using default names. Specific
names can be specified using the metrics flags that are listed in the "Metrics
files flags" section. If --not_all is set, only the metrics specified
explicitly by the flags will be output.

Diffusivities (inputs and outputs) are in mm^2/s, like the other scilpy
scripts.

Notes:
    - The data must be a 3D volume (the regularization uses the spatial
      neighborhood of each voxel). Using a brain mask is strongly recommended.
    - Free water estimates from single-shell data are ill-posed and must be
      interpreted with care [3].

----------------------------------------------------------
References:
[1] Pasternak O, Sochen N, Gur Y, Intrator N, Assaf Y.
    Free water elimination and mapping from diffusion mri.
    Magn Reson Med. 62 (3) (2009) 717-730.
[2] Golub M, Neto Henriques R, Gouveia Nunes R. Free-water DTI estimates
    from single b-value data might seem plausible but must be interpreted
    with care. Magn Reson Med. 85 (5) (2021) 2537-2551.
[3] Code adapted from https://github.com/mvgolub/FW-DTI-Beltrami/
----------------------------------------------------------

"""

import argparse
import logging

from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.dti import (axial_diffusivity, fractional_anisotropy,
                              lower_triangular, mean_diffusivity,
                              radial_diffusivity)
import nibabel as nib
import numpy as np

from scilpy.gradients.bvec_bval_tools import (check_b0_threshold,
                                              identify_shells,
                                              is_normalized_bvecs,
                                              normalize_bvecs)
from scilpy.io.image import get_data_as_mask
from scilpy.io.tensor import (convert_tensor_from_dipy_format,
                              supported_tensor_formats,
                              tensor_format_description)
from scilpy.io.utils import (add_b0_thresh_arg, add_overwrite_arg,
                             add_skip_b0_check_arg, add_verbose_arg,
                             assert_headers_compatible, assert_inputs_exist,
                             assert_outputs_exist)
from scilpy.reconst.freewater_beltrami import BeltramiModel
from scilpy.version import version_string

# The Beltrami model works with b-values in ms/um^2 and diffusivities in
# um^2/ms. Scilpy uses s/mm^2 and mm^2/s.
UNIT_SCALING = 1000.


def _build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter,
                                epilog=version_string)

    p.add_argument('in_dwi',
                   help='DWI file.')
    p.add_argument('in_bval',
                   help='b-values filename, in FSL format (.bval).')
    p.add_argument('in_bvec',
                   help='b-vectors filename, in FSL format (.bvec).')

    p.add_argument('--mask',
                   help='Brain mask filename. Strongly recommended.')
    p.add_argument('--b_thr', type=int, default=40,
                   help='Limit value to consider that a b-value is on an '
                        'existing shell. Above this limit, the b-value is '
                        'placed on a new shell. [%(default)s]')
    p.add_argument('--not_all', action='store_true',
                   help='If set, will only save the metrics explicitly '
                        'specified using the other metrics flags.')

    g = p.add_argument_group(title='Metrics files flags')
    g.add_argument('--fw', metavar='file', default='',
                   help='Output filename for the free water fraction.')
    g.add_argument('--fa', metavar='file', default='',
                   help='Output filename for the free-water corrected '
                        'fractional anisotropy.')
    g.add_argument('--md', metavar='file', default='',
                   help='Output filename for the free-water corrected mean '
                        'diffusivity.')
    g.add_argument('--ad', metavar='file', default='',
                   help='Output filename for the free-water corrected axial '
                        'diffusivity.')
    g.add_argument('--rd', metavar='file', default='',
                   help='Output filename for the free-water corrected radial '
                        'diffusivity.')
    g.add_argument('--evecs', metavar='file', default='',
                   help='Output filename for the eigenvectors of the '
                        'tissue tensor.')
    g.add_argument('--evals', metavar='file', default='',
                   help='Output filename for the eigenvalues of the '
                        'tissue tensor.')
    g.add_argument('--tensor', metavar='file', default='',
                   help='Output filename for the tissue tensor '
                        'coefficients.')
    g.add_argument('--tensor_format', choices=supported_tensor_formats,
                   default='fsl',
                   help="Format used for the tensors saved in --tensor file. "
                        "[%(default)s]\n" + tensor_format_description)
    g.add_argument('--fw_init', metavar='file', default='',
                   help='Output filename for the free water fraction at '
                        'initialization (before the gradient descent).')

    g1 = p.add_argument_group(title='Model options')
    g1.add_argument('--init_method', default='MD',
                    choices=['S0', 'MD', 'hybrid'],
                    help='Method used to initialize the tissue fraction:\n'
                         '  S0: from the b0 intensity (see --s_tissue and '
                         '--s_water).\n'
                         '  MD: from the MD of a DTI fit on the highest '
                         'shell (see --tissue_md).\n'
                         '  hybrid: combination of S0 and MD. '
                         '[%(default)s]')
    g1.add_argument('--iso_diff', type=float, default=3e-3,
                    help='Mean diffusivity (MD) of free water. '
                         '[%(default)s]')
    g1.add_argument('--tissue_md', type=float, default=0.6e-3,
                    help='Expected MD of the tissue, used by the MD and '
                         'hybrid initializations. [%(default)s]')
    g1.add_argument('--min_tissue_diff', type=float, default=0.001e-3,
                    help='Minimal diffusivity expected in tissue, used by '
                         'the S0 and hybrid initializations. [%(default)s]')
    g1.add_argument('--max_tissue_diff', type=float, default=2.5e-3,
                    help='Maximal diffusivity expected in tissue, used by '
                         'the S0 and hybrid initializations. [%(default)s]')
    g1.add_argument('--s_tissue', type=float,
                    help='Typical b0 intensity of tissue (S0 and hybrid '
                         'initializations).\nIf not set (or if --s_water is '
                         'not set), the 75th percentile of the b0 in the '
                         'mask is used.')
    g1.add_argument('--s_water', type=float,
                    help='Typical b0 intensity of free water (S0 and hybrid '
                         'initializations).\nIf not set (or if --s_tissue '
                         'is not set), the 95th percentile of the b0 in the '
                         'mask is used.')

    g2 = p.add_argument_group(title='Optimization options')
    g2.add_argument('--iterations', type=int, default=100,
                    help='Number of gradient descent iterations. The '
                         'regularization is turned off for the second half '
                         'of the iterations. [%(default)s]')
    g2.add_argument('--learning_rate', type=float, default=0.01,
                    help='Learning rate (time step) of the gradient '
                         'descent. [%(default)s]')
    g2.add_argument('--metric_ratio', type=float, default=1.,
                    help='Ratio between the spatial and the tensor '
                         'dimensions in the Beltrami metric (beta). '
                         '[%(default)s]')
    g2.add_argument('--reg_weight', type=float, default=1.,
                    help='Weight of the Beltrami regularization term '
                         '(alpha). [%(default)s]')

    add_b0_thresh_arg(p)
    add_skip_b0_check_arg(p, will_overwrite_with_min=True)
    add_verbose_arg(p)
    add_overwrite_arg(p)

    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.getLevelName(args.verbose))

    # Verifications
    if not args.not_all:
        args.fw = args.fw or 'fw.nii.gz'
        args.fa = args.fa or 'fw_corrected_fa.nii.gz'
        args.md = args.md or 'fw_corrected_md.nii.gz'
        args.ad = args.ad or 'fw_corrected_ad.nii.gz'
        args.rd = args.rd or 'fw_corrected_rd.nii.gz'
        args.evecs = args.evecs or 'fw_corrected_evecs.nii.gz'
        args.evals = args.evals or 'fw_corrected_evals.nii.gz'
        args.tensor = args.tensor or 'fw_corrected_tensor.nii.gz'

    outputs = [args.fw, args.fa, args.md, args.ad, args.rd, args.evecs,
               args.evals, args.tensor, args.fw_init]
    if args.not_all and not any(outputs):
        parser.error('When using --not_all, you need to specify at least '
                     'one metric to output.')

    if args.iterations < 1:
        parser.error('--iterations must be at least 1.')

    assert_inputs_exist(parser, [args.in_dwi, args.in_bval, args.in_bvec],
                        args.mask)
    assert_outputs_exist(parser, args, outputs)
    assert_headers_compatible(parser, args.in_dwi, args.mask)

    # Loading
    img = nib.load(args.in_dwi)
    if img.ndim != 4:
        parser.error('The input DWI must be a 4D volume.')
    data = img.get_fdata(dtype=np.float32)
    affine = img.affine
    zooms = img.header.get_zooms()[:3]
    mask = get_data_as_mask(nib.load(args.mask),
                            dtype=bool) if args.mask else None

    bvals, bvecs = read_bvals_bvecs(args.in_bval, args.in_bvec)
    if not is_normalized_bvecs(bvecs):
        logging.warning('Your b-vectors do not seem normalized...')
        bvecs = normalize_bvecs(bvecs)

    args.b0_threshold = check_b0_threshold(bvals.min(),
                                           b0_thr=args.b0_threshold,
                                           skip_b0_check=args.skip_b0_check)

    # The MD initialization uses the highest shell: b-values must be
    # grouped in shells. The b0s are set to exactly 0.
    shells_centroids, indices_shells = identify_shells(bvals, args.b_thr,
                                                       round_centroids=True)
    bvals = shells_centroids[indices_shells].astype(float)
    b0s_mask = bvals <= args.b0_threshold
    bvals[b0s_mask] = 0
    if np.sum(b0s_mask) == 0:
        parser.error('No b0 volume found. Check --b0_threshold.')
    logging.info('Computing Free Water with Beltrami on {} shells found at '
                 '{}.'.format(len(shells_centroids), shells_centroids))

    # Scaling to the units of the model (ms/um^2)
    gtab = gradient_table(bvals / UNIT_SCALING, bvecs=bvecs, b0_threshold=0)

    # Fit
    model_kwargs = {'Diso': args.iso_diff * UNIT_SCALING,
                    'tissue_MD': args.tissue_md * UNIT_SCALING,
                    'min_tissue_diff': args.min_tissue_diff * UNIT_SCALING,
                    'max_tissue_diff': args.max_tissue_diff * UNIT_SCALING,
                    'iterations': args.iterations,
                    'learning_rate': args.learning_rate,
                    'metric_ratio': args.metric_ratio,
                    'reg_weight': args.reg_weight,
                    'zooms': np.asarray(zooms)}
    if args.s_tissue is not None and args.s_water is not None:
        model_kwargs['Stissue'] = args.s_tissue
        model_kwargs['Swater'] = args.s_water
    elif args.s_tissue is not None or args.s_water is not None:
        logging.warning('Both --s_tissue and --s_water must be set to be '
                        'used. Using percentiles of the b0 instead.')

    logging.info('Fitting the model with the {} initialization and {} '
                 'iterations...'.format(args.init_method, args.iterations))
    model = BeltramiModel(gtab, init_method=args.init_method, **model_kwargs)
    fit = model.fit(data, mask=mask)

    if mask is None:
        mask = np.ones(data.shape[:-1], dtype=bool)

    # Back to scilpy units (mm^2/s)
    evals = fit.evals / UNIT_SCALING

    def _save(arr, filename):
        arr = np.nan_to_num(arr, nan=0., posinf=0., neginf=0.)
        arr[~mask] = 0
        nib.save(nib.Nifti1Image(arr.astype(np.float32), affine), filename)

    # Saving
    if args.fw:
        _save(np.clip(fit.fw, 0, 1), args.fw)

    if args.fw_init:
        _save(np.clip(fit.fw0, 0, 1), args.fw_init)

    if args.fa:
        _save(np.clip(fractional_anisotropy(evals), 0, 1), args.fa)

    if args.md:
        _save(mean_diffusivity(evals), args.md)

    if args.ad:
        _save(axial_diffusivity(evals), args.ad)

    if args.rd:
        _save(radial_diffusivity(evals), args.rd)

    if args.evecs:
        _save(fit.evecs, args.evecs)

    if args.evals:
        _save(evals, args.evals)

    if args.tensor:
        tensor_vals = lower_triangular(fit.quadratic_form / UNIT_SCALING)
        tensor_vals = convert_tensor_from_dipy_format(
            tensor_vals, final_format=args.tensor_format)
        _save(tensor_vals, args.tensor)


if __name__ == "__main__":
    main()
