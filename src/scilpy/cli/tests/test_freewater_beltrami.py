#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['commit_amico.zip'])
tmp_dir = tempfile.TemporaryDirectory()


def test_help_option(script_runner):
    ret = script_runner.run(['scil_freewater_beltrami', '--help'])
    assert ret.success


def test_execution_commit_amico(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_dwi = os.path.join(SCILPY_HOME, 'commit_amico',
                          'dwi.nii.gz')
    in_bval = os.path.join(SCILPY_HOME, 'commit_amico',
                           'dwi.bval')
    in_bvec = os.path.join(SCILPY_HOME, 'commit_amico',
                           'dwi.bvec')
    mask = os.path.join(SCILPY_HOME, 'commit_amico',
                        'mask.nii.gz')
    ret = script_runner.run(['scil_freewater_beltrami', in_dwi,
                             in_bval, in_bvec, '--mask', mask,
                             '--b_thr', '30', '--iterations', '10',
                             '--fw_init', 'fw_init.nii.gz'])
    assert ret.success


def test_execution_not_all(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_dwi = os.path.join(SCILPY_HOME, 'commit_amico',
                          'dwi.nii.gz')
    in_bval = os.path.join(SCILPY_HOME, 'commit_amico',
                           'dwi.bval')
    in_bvec = os.path.join(SCILPY_HOME, 'commit_amico',
                           'dwi.bvec')
    mask = os.path.join(SCILPY_HOME, 'commit_amico',
                        'mask.nii.gz')
    ret = script_runner.run(['scil_freewater_beltrami', in_dwi,
                             in_bval, in_bvec, '--mask', mask,
                             '--b_thr', '30', '--iterations', '10',
                             '--init_method', 'hybrid', '--not_all',
                             '--fw', 'fw_hybrid.nii.gz',
                             '--fa', 'fa_hybrid.nii.gz'])
    assert ret.success
