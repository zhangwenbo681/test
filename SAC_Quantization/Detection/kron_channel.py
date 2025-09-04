#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 21:49:07 2025

@author: zyw
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

# Function for generating Kronecker correlated channel matrix
def KronChannel(SampleSize, TxAntNum, RxAntNum, TSratio, RSratio, device):
    # 1. Generate Rayleigh channel matrix
    Hiid = np.sqrt(1 / 2) * (torch.randn([SampleSize, RxAntNum, TxAntNum], device=device) \
                             + 1j * torch.randn([SampleSize, RxAntNum, TxAntNum], device=device))
    # Hiid = np.sqrt(1 / 2) * (torch.randn(RxAntNum, TxAntNum) + 1j * torch.randn(RxAntNum, TxAntNum))

    # 2. Generate the Transmit UpperMatrix
    indexT = torch.tensor(toeplitz(-torch.arange(TxAntNum), torch.arange(TxAntNum)), device=device).unsqueeze(dim=-3)
    randT = torch.rand([1, 1], device=device)
    phaseT = torch.exp(1j*randT*np.pi/2*indexT)
    ampT = TSratio**torch.abs(indexT)
    Rt = ampT*phaseT

    Ct = torch.linalg.cholesky(Rt, upper=True)
    # 3. Generate the Receive UpperMatrix
    indexR = torch.tensor(toeplitz(-torch.arange(RxAntNum), torch.arange(RxAntNum)), device=device).unsqueeze(dim=-3)
    randR = torch.rand([1, 1], device=device)
    phaseR = torch.exp(1j*randR*np.pi/2*indexR)
    ampR = RSratio**torch.abs(indexR)
    Rr = ampR*phaseR
    Cr = torch.linalg.cholesky(Rr, upper=True)

    Hkron = Cr.matmul(Hiid.matmul(Ct.conj().transpose(-1,-2)))
    
    return Hkron