# -*- coding: utf-8 -*-
"""
Created on Wed Sep 26 20:06:27 2018

@author: XiaoTao Wang
"""

import numpy as np
from scipy.special import ndtr

def apa_submatrix(M, pos, w=5):
    
    Len = M.shape[0]

    apa = []
    for i, j in pos:
        if (i-w>=0) and (i+w+1<=Len) and (j-w>=0) and (j+w+1<=Len):
            tmp = M[i-w:i+w+1, j-w:j+w+1].toarray()
            mask = np.isnan(tmp)
            if mask.sum() > 0:
                continue
            if tmp.mean()==0:
                continue
            
            tmp = tmp / tmp.mean()
            apa.append(tmp)
    
    return apa

def apa_analysis(apa, w=5, cw=3):
    
    apa = np.asarray(apa, dtype=np.float64)
    if apa.size == 0:
        raise ValueError('apa_analysis received an empty submatrix collection')
    # remove outliers (only when submatrices are not already mean-normalized)
    mean_arr = np.mean(apa, axis=(1, 2))
    p99 = np.percentile(mean_arr, 99)
    p1 = np.percentile(mean_arr, 1)
    if not np.isclose(p1, p99, rtol=1e-9, atol=1e-12):
        mask = (mean_arr < p99) & (mean_arr > p1)
        avg = apa[mask].mean(axis=0) if np.any(mask) else apa.mean(axis=0)
    else:
        avg = apa.mean(axis=0)
    lowerpart = avg[-cw:,:cw]
    upperpart = avg[:cw,-cw:]
    maxi = upperpart.mean() * 5
    ## APA score
    low_mean = lowerpart.mean()
    low_std = lowerpart.std()
    score = avg[w,w] / low_mean if low_mean != 0 else np.nan
    ## z-score
    z = (avg[w,w] - low_mean) / low_std if low_std != 0 else np.nan
    p = 1 - ndtr(z) if np.isfinite(z) else np.nan
    
    return avg, score, z, p, maxi