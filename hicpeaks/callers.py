# -*- coding: utf-8 -*-
"""
Created on Sun Sep 2 20:13:22 2018

@author: XiaoTao Wang
"""
import logging
from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.signal import find_peaks, peak_widths
from scipy.stats import poisson
from sklearn.cluster import dbscan
from statsmodels.sandbox.stats.multicomp import multipletests

logger = logging.getLogger(__name__)


def pw_ww_pairs(pw, ww, maxww):

    pool = []
    for p, w in zip(pw, ww):
        for i in range(w, maxww + 1):
            pool.append((i, p))
    pool = [(i[1], i[0]) for i in sorted(pool)]

    return pool


def _build_sat(arr):
    """Build (H+1, W+1) 2D summed-area table (prefix sum)."""
    sat = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    np.cumsum(arr, axis=0, dtype=np.float64, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, dtype=np.float64, out=sat[1:, 1:])
    return sat


def _rect_sum(sat, r0, r1, c0, c1):
    """Vectorized clamped rectangle sum over [r0, r1) x [c0, c1) on a 2D SAT."""
    H = sat.shape[0] - 1
    W = sat.shape[1] - 1
    ra = np.clip(r0, 0, H)
    rb = np.clip(r1, 0, H)
    ca = np.clip(c0, 0, W)
    cb = np.clip(c1, 0, W)
    empty = (rb <= ra) | (cb <= ca)
    res = sat[rb, cb] - sat[ra, cb] - sat[rb, ca] + sat[ra, ca]
    if np.any(empty):
        res = np.where(empty, 0.0, res)
    return res


def _ll_sum(sat, lr, lc, pi, wi):
    """Lower-left neighborhood sum: dr in [1..wi], dc in [-wi..-1] minus [1..pi]x[-pi..-1]."""
    return (
        _rect_sum(sat, lr + 1, lr + wi + 1, lc - wi, lc)
        - _rect_sum(sat, lr + 1, lr + pi + 1, lc - pi, lc)
    )


def _donut_sum(sat, lr, lc, pi, wi):
    """Donut neighborhood sum: [-wi..wi]^2 minus [-pi..pi]^2 minus center crosshairs."""
    return (
        _rect_sum(sat, lr - wi, lr + wi + 1, lc - wi, lc + wi + 1)
        - _rect_sum(sat, lr - pi, lr + pi + 1, lc - pi, lc + pi + 1)
        - _rect_sum(sat, lr, lr + 1, lc - wi, lc - pi)
        - _rect_sum(sat, lr, lr + 1, lc + pi + 1, lc + wi + 1)
        - _rect_sum(sat, lr - wi, lr - pi, lc, lc + 1)
        - _rect_sum(sat, lr + pi + 1, lr + wi + 1, lc, lc + 1)
    )


def _eval_tiled_neighborhoods(M, cM, IR, chromLen, num, vxi, vyi, p_w, maxww, max_d,
                              min_local_reads=25, need_ll=True):
    """Evaluate Reads, bS, bE at sparse pixel coordinates (vxi, vyi) across (pi, wi)
    in O(chromLen * max_d) using row-tiled 2D summed-area tables, computing bS/bE
    only at the first width wi where each pixel reaches min_local_reads."""
    n_pix = vxi.size
    unique_pw = sorted({p for p, _ in p_w})
    p_min = unique_pw[0]
    # Group (pi, wi) by pi so each pi tracks its own remaining active pixels
    wi_by_pi = defaultdict(list)
    for pi, wi in p_w:
        wi_by_pi[pi].append(wi)
    all_wi = sorted({w for _, w in p_w})

    ir_arr = np.zeros(num, dtype=np.float64)
    min_ir = num
    for k, val in IR.items():
        if 0 <= k < num:
            ir_arr[k] = val
            if k < min_ir:
                min_ir = k

    # Track for each pixel & pi: the first wi where Reads >= min_local_reads (-1 if never)
    hit_wi = {pi: np.full(n_pix, -1, dtype=np.int32) for pi in unique_pw}
    bSK_hit = {pi: np.zeros(n_pix, dtype=np.float64) for pi in unique_pw}
    bEK_hit = {pi: np.zeros(n_pix, dtype=np.float64) for pi in unique_pw}
    if need_ll:
        bSY_hit = {pi: np.zeros(n_pix, dtype=np.float64) for pi in unique_pw}
        bEY_hit = {pi: np.zeros(n_pix, dtype=np.float64) for pi in unique_pw}
    else:
        bSY_hit = bEY_hit = None

    if n_pix == 0:
        return hit_wi, bSK_hit, bEK_hit, bSY_hit, bEY_hit, ir_arr

    tile_h = 1024
    r_starts = np.searchsorted(vxi, np.arange(0, chromLen, tile_h))
    r_ends = np.append(r_starts[1:], n_pix)

    for t_idx, r0 in enumerate(range(0, chromLen, tile_h)):
        s_i = int(r_starts[t_idx])
        e_i = int(r_ends[t_idx])
        if s_i == e_i:
            continue
        r1 = min(chromLen, r0 + tile_h)
        row_lo = max(0, r0 - maxww)
        row_hi = min(chromLen, r1 + maxww)
        col_lo = max(0, r0 - maxww)
        col_hi = min(chromLen, r1 + max_d + maxww)

        M_tile = M[row_lo:row_hi, col_lo:col_hi].toarray().astype(np.float64, copy=False)
        cM_tile = cM[row_lo:row_hi, col_lo:col_hi].toarray().astype(np.float64, copy=False)

        d_grid = np.arange(col_lo, col_hi)[None, :] - np.arange(row_lo, row_hi)[:, None]
        in_ir = (d_grid >= min_ir) & (d_grid < num)
        EM_tile = np.zeros_like(cM_tile)
        EM_tile[in_ir] = ir_arr[d_grid[in_ir]]

        sat_M = _build_sat(M_tile)
        sat_cM = _build_sat(cM_tile)
        sat_EM = _build_sat(EM_tile)

        lr_tile = vxi[s_i:e_i] - row_lo
        lc_tile = vyi[s_i:e_i] - col_lo
        n_t = e_i - s_i

        # For each pi, sweep its wi values in ascending order, dropping pixels once hit
        for pi in unique_pw:
            rem = np.arange(n_t, dtype=np.int64)
            for wi in wi_by_pi[pi]:
                if rem.size == 0:
                    break
                r_nums = _ll_sum(sat_M, lr_tile[rem], lc_tile[rem], p_min, wi)
                passed = r_nums >= min_local_reads
                if passed.any():
                    hit_local = rem[passed]
                    hit_global = s_i + hit_local
                    lr_h = lr_tile[hit_local]
                    lc_h = lc_tile[hit_local]
                    hit_wi[pi][hit_global] = wi
                    bSK_hit[pi][hit_global] = _donut_sum(sat_cM, lr_h, lc_h, pi, wi)
                    bEK_hit[pi][hit_global] = _donut_sum(sat_EM, lr_h, lc_h, pi, wi)
                    if need_ll:
                        bSY_hit[pi][hit_global] = _ll_sum(sat_cM, lr_h, lc_h, pi, wi)
                        bEY_hit[pi][hit_global] = _ll_sum(sat_EM, lr_h, lc_h, pi, wi)
                    rem = rem[~passed]

    return hit_wi, bSK_hit, bEK_hit, bSY_hit, bEY_hit, ir_arr


def _gap_filter_mask(xi, yi, is_gap, w, chromLen):
    """Exact O(N) prefix-sum equivalent of per-pixel range(lower, upper) & gaps check."""
    if not np.any(is_gap):
        return np.ones(xi.size, dtype=bool)
    cs = np.empty(chromLen + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(is_gap, out=cs[1:])
    idx = np.arange(chromLen)
    lo = np.where(idx > w, idx - w, 0)
    hi = np.where((idx + w) < chromLen, idx + w, chromLen - 1)
    near_gap = (cs[hi] - cs[lo]) > 0
    return ~(near_gap[xi] | near_gap[yi])


def _poisson_1_minus_cdf_unique(obs_vals, rv):
    """Evaluate 1 - poisson.cdf(obs_vals, rv) once per unique count value."""
    uniq, inv = np.unique(obs_vals, return_inverse=True)
    p_uniq = 1.0 - poisson.cdf(uniq, rv)
    return p_uniq[inv]


def lambdachunk(E):

    if E.size == 0:
        return []

    numbin = int(np.ceil(np.log(E.max()) / np.log(2) * 3 + 1))
    if numbin <= 0:
        return []

    lvs = np.empty(numbin, dtype=np.float64)
    rvs = np.empty(numbin, dtype=np.float64)
    lvs[0] = 0.0
    rvs[0] = 1.0
    if numbin > 1:
        ks = np.arange(2, numbin + 1, dtype=np.float64)
        lvs[1:] = np.power(2.0, (ks - 2.0) / 3.0)
        rvs[1:] = np.power(2.0, (ks - 1.0) / 3.0)

    pos = np.flatnonzero(E > 0.0)
    if pos.size == 0:
        return [(0 if b == 0 else lvs[b], 1 if b == 0 else rvs[b], np.empty(0, dtype=np.int64)) for b in range(numbin)]

    E_pos = E[pos]
    bins = np.searchsorted(lvs, E_pos, side='left') - 1
    valid = (bins >= 0) & (bins < numbin)
    if valid.any():
        pos_v = pos[valid]
        bins_v = bins[valid]
        strict = E[pos_v] < rvs[bins_v]
        pos_v = pos_v[strict]
        bins_v = bins_v[strict]
    else:
        pos_v = np.empty(0, dtype=np.int64)
        bins_v = np.empty(0, dtype=np.int64)

    order = np.argsort(bins_v, kind='mergesort')
    sorted_pos = pos_v[order]
    counts = np.bincount(bins_v[order], minlength=numbin)
    ends = np.cumsum(counts)
    starts = ends - counts

    Pool = []
    for b in range(numbin):
        lv = 0 if b == 0 else lvs[b]
        rv = 1 if b == 0 else rvs[b]
        Pool.append((lv, rv, sorted_pos[starts[b]:ends[b]]))

    return Pool


def hiccups(M, cM, B1, B2, IR, chromLen, Diags, cDiags, num, chrom, pw=[2], ww=[5],
            maxww=20, sig=0.1, sumq=0.01, double_fold=1.75, single_fold=2, maxapart=2000000,
            res=10000, use_raw=False, min_marginal_peaks=3, onlyanchor=True, min_local_reads=25):

    p_w = pw_ww_pairs(pw, ww, maxww)

    ## Peak Calling ...
    vxi, vyi = M.nonzero()
    max_d = maxapart // res
    Mask = ((vyi - vxi) >= min(ww)) & ((vyi - vxi) <= max_d)
    vxi = vxi[Mask]
    vyi = vyi[Mask]
    flocals = ['K', 'Y'] # Order is important
    bSV = {}; bEV = {}
    for pi in pw:
        bSV[pi] = {}; bEV[pi] = {}
        for fl in flocals:
            bSV[pi][fl] = np.zeros(vxi.size)
            bEV[pi][fl] = np.zeros(vxi.size)

    logger.info('Chrom:{0}, Observed Contact Number: {1}'.format(chrom, vxi.size))

    RefIdx = {}; iniNum = {}
    for pi in pw:
        RefIdx[pi] = np.arange(vxi.size)
        iniNum[pi] = vxi.size

    totalNum = vxi.size
    if totalNum == 0:
        return {}

    logger.info('Chrom:{0}, Two local neighborhoods, two expected matrices ...'.format(chrom))
    hit_wi, bSK_hit, bEK_hit, bSY_hit, bEY_hit, ir_arr = _eval_tiled_neighborhoods(
        M, cM, IR, chromLen, num, vxi, vyi, p_w, maxww, max_d, min_local_reads=min_local_reads, need_ll=True
    )

    frozen_w = maxww
    for pi, wi in p_w:
        if wi > frozen_w:
            continue
        logger.info('Chrom:{0},    Peak width:{1}, Donut width:{2}'.format(chrom, pi, wi))
        if iniNum[pi] == 0:
            continue
        EIdx = np.flatnonzero(hit_wi[pi] == wi)
        logger.info('Chrom:{0},    ({1},{2}) Valid Contact Number from This Loop: {3}'.format(chrom, pi, wi, EIdx.size))
        Valid_Ratio = EIdx.size / float(iniNum[pi])
        bSV[pi]['K'][EIdx] = bSK_hit[pi][EIdx]
        bEV[pi]['K'][EIdx] = bEK_hit[pi][EIdx]
        bSV[pi]['Y'][EIdx] = bSY_hit[pi][EIdx]
        bEV[pi]['Y'][EIdx] = bEY_hit[pi][EIdx]

        iniNum[pi] -= EIdx.size
        left_Ratio = iniNum[pi] / float(totalNum)

        logger.info('Chrom:{0},    ({1},{2}) Total Valid Ratio after This Loop: {3:.3f}'.format(chrom, pi, wi, 1 - left_Ratio))

        if (Valid_Ratio < 0.3) and (wi >= max(ww)):
            logger.info('Chrom:{0},    ({1},{2}) Ratio of valid contact is too small, assign maximum donut width to {3} ...'.format(chrom, pi, wi, wi))
            frozen_w = wi

        if (left_Ratio < 0.03) and (wi >= max(ww)):
            logger.info('Chrom:{0},    ({1},{2}) Very few or no contacts are left, assign maximum donut width to {3} ...'.format(chrom, pi, wi, wi))
            frozen_w = wi

        if wi < frozen_w:
            logger.info('Chrom:{0},    ({1},{2}) {3} Contacts will get into next loop ...'.format(chrom, pi, wi, iniNum[pi]))

    pixel_table = {} # Store combined peak list

    logger.info('Chrom:{0}, Poisson Models and Benjamini-Hochberg Correcting for lambda chunks ...'.format(chrom))
    Description = {'K': 'Donut backgrounds', 'Y': 'Lower-left backgrounds'}
    is_gap = np.asarray(cM.sum(axis=1)).ravel() == 0
    M_vals_all = np.asarray(M[vxi, vyi]).ravel()
    cM_vals_all = np.asarray(cM[vxi, vyi]).ravel()
    d_all = vyi - vxi
    ir_all = np.where(d_all < num, ir_arr[np.minimum(d_all, num - 1)], 0.0)
    w_min = min(ww)

    for pi, wi in zip(pw, ww):
        xpos = {}; ypos = {}; Ovalues = {}; ICE = {}
        Fold = {}; pvalues = {}; qvalues = {}
        cEM_Y_nonzero = set()
        for fl in flocals:
            logger.info('Chrom:{0},    Peak width:{1}, Donut width:{2}, {3} ...'.format(chrom, pi, wi, Description[fl]))
            Mask = (bEV[pi][fl] != 0) & (d_all >= wi)
            cEM_vals = ir_all[Mask] * (bSV[pi][fl][Mask] / bEV[pi][fl][Mask])
            nz_cem = cEM_vals != 0
            xi = vxi[Mask][nz_cem]
            yi = vyi[Mask][nz_cem]
            cEM_nz = cEM_vals[nz_cem]
            if fl == 'Y':
                cEM_Y_nonzero = set(zip(xi.tolist(), yi.tolist()))
            Evalues = cEM_nz * B1[xi] * B2[yi]
            pos_e = Evalues > 0
            Evalues = Evalues[pos_e]
            xi = xi[pos_e]
            yi = yi[pos_e]
            Ovalues[fl] = M_vals_all[Mask][nz_cem][pos_e]
            ICE[fl] = cM_vals_all[Mask][nz_cem][pos_e]
            Fold[fl] = Ovalues[fl] / Evalues
            logger.info('Chrom:{0},    ({1},{2}), Valid contact number: {3}'.format(chrom, pi, wi, xi.size))

            pvalue = np.ones(xi.size)
            qvalue = np.ones(xi.size)

            logger.info('Chrom:{0},    ({1},{2}), Lambda chunking ...'.format(chrom, pi, wi))
            chunks = lambdachunk(Evalues)
            logger.info('Chrom:{0},    ({1},{2}), Number of chunks: {3}'.format(chrom, pi, wi, len(chunks)))
            for chunk in chunks:
                logger.debug('Chrom:{0},        ({1},{2}), lv: {3:.3g}, rv: {4:.3g}, Num: {5}'.format(chrom, pi, wi, chunk[0], chunk[1], chunk[2].size))
                if chunk[2].size > 0:
                    logger.debug('Chrom:{0},        ({1},{2}), Assign P values ...'.format(chrom, pi, wi))
                    chunkP = _poisson_1_minus_cdf_unique(Ovalues[fl][chunk[2]], chunk[1])
                    pvalue[chunk[2]] = chunkP
                    logger.debug('Chrom:{0},        ({1},{2}), Multiple testing ...'.format(chrom, pi, wi))
                    cResults = multipletests(chunkP, alpha=sig, method='fdr_bh')
                    cP = cResults[1] # Corrected Pvalue
                    qvalue[chunk[2]] = cP
                else:
                    logger.debug('Chrom:{0},        ({1},{2}), Skipping ...'.format(chrom, pi, wi))

            reject = qvalue <= sig
            qvalue = qvalue[reject]
            pvalue = pvalue[reject]
            Ovalues[fl] = Ovalues[fl][reject]
            ICE[fl] = ICE[fl][reject]
            Evalues = Evalues[reject]
            Fold[fl] = Fold[fl][reject]
            xi = xi[reject]
            yi = yi[reject]

            logger.info('Chrom:{0},    ({1},{2}), Remove Gap Effects ...'.format(chrom, pi, wi))
            if xi.size > 0 and np.any(is_gap):
                keep_g = _gap_filter_mask(xi, yi, is_gap, w_min, chromLen)
                xi = xi[keep_g]
                yi = yi[keep_g]
                Ovalues[fl] = Ovalues[fl][keep_g]
                ICE[fl] = ICE[fl][keep_g]
                pvalue = pvalue[keep_g]
                qvalue = qvalue[keep_g]
                Fold[fl] = Fold[fl][keep_g]
                Evalues = Evalues[keep_g]

            xpos[fl] = xi
            ypos[fl] = yi
            pvalues[fl] = pvalue
            qvalues[fl] = qvalue

        logger.info('Chrom:{0},    Peak width:{1}, Donut width:{2}, Combine two local filters ...'.format(chrom, pi, wi))

        if use_raw:
            preDonuts = dict(zip(zip(xpos['K'], ypos['K']), zip(Ovalues['K'], Ovalues['K'], Fold['K'], pvalues['K'], qvalues['K'])))
        else:
            preDonuts = dict(zip(zip(xpos['K'], ypos['K']), zip(ICE['K'], Ovalues['K'], Fold['K'], pvalues['K'], qvalues['K'])))
        preLL = dict(zip(zip(xpos['Y'], ypos['Y']), zip(ICE['Y'], Ovalues['Y'], Fold['Y'], pvalues['Y'], qvalues['Y'])))

        commonPos = set(preDonuts.keys()) & set(preLL.keys())
        postcheck = set(preDonuts.keys()) - set(preLL.keys())
        for ci, cj in postcheck:
            if (int(ci), int(cj)) not in cEM_Y_nonzero:
                commonPos.add((ci, cj))

        Donuts = {}; LL = {}
        for ci, cj in commonPos:
            Donuts[(ci, cj)] = preDonuts[(ci, cj)]
            if (ci, cj) in preLL:
                LL[(ci, cj)] = preLL[(ci, cj)]
            else:
                LL[(ci, cj)] = preDonuts[(ci, cj)]

        for pixel in Donuts:
            donut, ll = Donuts[pixel], LL[pixel]
            key = (pixel[0] * res, pixel[1] * res)
            if (donut[2] > double_fold) and (ll[2] > double_fold) and ((donut[2] > single_fold) or (ll[2] > single_fold)):
                if not key in pixel_table:
                    pixel_table[key] = key + (0,) + donut + ll[2:]
                else:
                    if (donut[-1] < pixel_table[key][7]) and (ll[-1] < pixel_table[key][10]):
                        pixel_table[key] = key + (0,) + donut + ll[2:]

    logger.info('Chrom:{0}, Combine peak pixels of different pw-ww pairs ...'.format(chrom))
    logger.info('Chrom:{0}, Perform greedy clustering and additional filtering ...'.format(chrom))
    Donuts = {(k[0] // res, k[1] // res): pixel_table[k][3:8] for k in pixel_table}
    LL = {(k[0] // res, k[1] // res): pixel_table[k][8:] for k in pixel_table}
    peak_list = local_clustering(Donuts, LL, res, min_count=min_marginal_peaks, r=2 * res, sumq=sumq,
                                 onlysummit=onlyanchor)
    final_table = {}
    for pixel, cen, radius in peak_list:
        key = (pixel[0] * res, pixel[1] * res)
        final_table[key] = (cen[0] * res, cen[1] * res) + (radius * res,) + pixel_table[key][4:]

    return final_table


def bhfdr(M, cM, B1, B2, IR, chromLen, Diags, cDiags, num, chrom, pw=2, ww=5, sig=0.05, maxww=20,
          maxapart=2000000, res=10000, min_marginal_peaks=3, onlyanchor=False):

    ## Peak Calling ...
    xi, yi = M.nonzero()
    max_d = maxapart // res
    Mask = ((yi - xi) >= ww) & ((yi - xi) <= max_d)
    xi = xi[Mask]
    yi = yi[Mask]
    bSV = np.zeros(xi.size)
    bEV = np.zeros(xi.size)

    logger.info('Chrom:{0}, Observed Contact Number: {1}'.format(chrom, xi.size))

    RefIdx = np.arange(xi.size)
    RefMask = np.ones(xi.size, dtype=bool)
    iniNum = totalNum = xi.size
    if totalNum == 0:
        return {}

    logger.info('Chrom:{0}, Calculate the expected matrix ...'.format(chrom))
    p_w = [(pw, w) for w in range(ww, maxww + 1)]
    hit_wi, bSK_hit, bEK_hit, _, _, ir_arr = _eval_tiled_neighborhoods(
        M, cM, IR, chromLen, num, xi, yi, p_w, maxww, max_d, min_local_reads=16, need_ll=False
    )

    last_w = ww - 1
    for w in range(ww, maxww + 1):
        logger.info('Chrom:{0},    Current window width: {1}'.format(chrom, w))
        if iniNum == 0:
            break
        EIdx = np.flatnonzero(hit_wi[pw] == w)
        logger.info('Chrom:{0},    Valid Contact Number from This Loop: {1}'.format(chrom, EIdx.size))
        Valid_Ratio = EIdx.size / float(iniNum)
        bSV[EIdx] = bSK_hit[pw][EIdx]
        bEV[EIdx] = bEK_hit[pw][EIdx]
        last_w = w
        iniNum -= EIdx.size
        left_Ratio = iniNum / float(totalNum)

        logger.info('Chrom:{0},    Total Valid Ratio after This Loop: {1:.3f}'.format(chrom, 1 - left_Ratio))

        if Valid_Ratio < 0.3:
            logger.info('Chrom:{0},    Ratio of valid contact is too small, break the loop ...'.format(chrom))
            break

        if left_Ratio < 0.03:
            logger.info('Chrom:{0},    Very few or no contacts are left, break the loop ...'.format(chrom))
            break

        logger.info('Chrom:{0},    {1} Contacts will get into next loop ...'.format(chrom, iniNum))

    RefMask = (hit_wi[pw] >= ww) & (hit_wi[pw] <= last_w)

    Mask = np.logical_and((bEV != 0), RefMask)
    xi = xi[Mask]
    yi = yi[Mask]
    bRV = bSV[Mask] / bEV[Mask]

    d_sel = yi - xi
    ir_sel = np.where(d_sel < num, ir_arr[np.minimum(d_sel, num - 1)], 0.0)
    cEM_vals = ir_sel * bRV
    nz_cem = cEM_vals != 0
    xi = xi[nz_cem]
    yi = yi[nz_cem]
    cEM_vals = cEM_vals[nz_cem]

    logger.info('Chrom:{0}, Construct Poisson Models ...'.format(chrom))
    Evalues = cEM_vals * B1[xi] * B2[yi]
    Mask = (Evalues > 0)
    Evalues = Evalues[Mask]
    xi = xi[Mask]
    yi = yi[Mask]
    if Evalues.size == 0:
        return {}
    Poisses = poisson(Evalues)
    logger.info('Chrom:{0}, Number of Poisson Models: {1}'.format(chrom, Evalues.size))
    logger.info('Chrom:{0}, Assign a p-value for each Observed Contact Frequency ...'.format(chrom))
    Ovalues = np.asarray(M[xi, yi]).ravel()
    pvalues = 1 - Poisses.cdf(Ovalues)
    Fold = Ovalues / Evalues

    logger.info('Chrom:{0}, Benjamini-Hochberg correcting for multiple tests ...'.format(chrom))
    cResults = multipletests(pvalues, alpha=sig, method='fdr_bh')
    reject = cResults[0]
    cP = cResults[1]
    xpos = xi[reject]
    ypos = yi[reject]
    pvalues = pvalues[reject]
    qvalues = cP[reject]
    Ovalues = Ovalues[reject]
    Fold = Fold[reject]

    logger.info('Chrom:{0}, Remove Gap Effects ...'.format(chrom))
    is_gap = np.asarray(cM.sum(axis=1)).ravel() == 0
    if xpos.size > 0 and np.any(is_gap):
        keep_g = _gap_filter_mask(xpos, ypos, is_gap, ww, chromLen)
        xpos = xpos[keep_g]
        ypos = ypos[keep_g]
        pvalues = pvalues[keep_g]
        qvalues = qvalues[keep_g]
        Ovalues = Ovalues[keep_g]
        Fold = Fold[keep_g]

    logger.info('Chrom:{0}, Perform greedy clustering and additional filtering ...'.format(chrom))
    Donuts = dict(zip(zip(xpos, ypos), zip(Ovalues, Fold, pvalues, qvalues)))
    pixel_list = local_clustering(Donuts, None, res, min_count=min_marginal_peaks, r=2 * res,
                                  onlysummit=onlyanchor)
    pixel_table = {}
    for pixel, cen, radius in pixel_list:
        donut = Donuts[pixel]
        if donut[1] > 2:
            pixel_table[(pixel[0] * res, pixel[1] * res)] = (cen[0] * res, cen[1] * res) + (radius * res,) + donut

    return pixel_table


def find_anchors(pos, min_count=3, min_dis=20000, wlen=200000, res=10000):

    min_dis = max(min_dis // res, 1)
    wlen = min(wlen // res, 10)

    lo = int(np.min(pos)) - 1
    hi = int(np.max(pos)) + 2
    signal = np.bincount(pos - lo, minlength=hi - lo)
    summits = find_peaks(signal, height=min_count, distance=min_dis)[0]
    if summits.size == 0:
        return set()
    widths = peak_widths(signal, summits, rel_height=1, wlen=wlen)
    left_ips = np.round(widths[2]).astype(int)
    right_ips = np.round(widths[3]).astype(int)
    sorted_order = sorted(range(summits.size), key=lambda k: (signal[summits[k]], summits[k]), reverse=True)

    peaks = set()
    records = {}
    for k in sorted_order:
        i = int(summits[k])
        lb = lo + int(left_ips[k])
        rb = lo + int(right_ips[k])
        if not len(peaks):
            peaks.add((lo + i, lb, rb))
            for b in range(lb, rb + 1):
                records[b] = (lo + i, lb, rb)
        else:
            for b in range(lb, rb + 1):
                if b in records:
                    m_lb = min(lb, records[b][1])
                    m_rb = max(rb, records[b][2])
                    summit = records[b][0]
                    peaks.remove(records[b])
                    break
            else:
                m_lb, m_rb, summit = lb, rb, lo + i
            peaks.add((summit, m_lb, m_rb))
            for b in range(m_lb, m_rb + 1):
                records[b] = (summit, m_lb, m_rb)

    return peaks


def _cluster_core(sort_list, r, visited, final_list):

    if len(sort_list) < 2:
        return
    pos = np.asarray([i[1] for i in sort_list], dtype=np.int64)
    _, labels = dbscan(pos, eps=r, min_samples=2)
    by_label = defaultdict(list)
    for idx, lbl in enumerate(labels):
        if lbl != -1:
            by_label[lbl].append(idx)
    pool = set()
    for i, p in enumerate(sort_list):
        if p[1] in pool:
            continue
        c = labels[i]
        if c == -1:
            continue
        sub = pos[by_label[c]]
        cen = p[1]
        rad = r
        Local = [p[1]]
        ini = -1
        while len(sub):
            if pool:
                keep = np.fromiter(((int(q[0]), int(q[1])) not in pool for q in sub), dtype=bool, count=len(sub))
                sub = sub[keep]
                if len(sub) == 0:
                    break
            dists = np.hypot(sub[:, 0] - cen[0], sub[:, 1] - cen[1])
            inside = dists <= rad
            out_arr = sub[~inside]
            if inside.any():
                for q in sub[inside]:
                    Local.append((int(q[0]), int(q[1])))
            if len(out_arr) == ini:
                break
            ini = len(out_arr)
            tmp = np.asarray(Local)
            cen = tuple(tmp.mean(axis=0).round().astype(int))
            ldists = np.hypot(tmp[:, 0] - cen[0], tmp[:, 1] - cen[1])
            rad = np.int32(np.round(ldists.max())) + r
            sub = out_arr
        for q in Local:
            pool.add(q)
        final_list.append((p[1], cen, rad))

    visited.update(pool)


def local_clustering(Donuts, LL, res, onlysummit=False, min_count=3, r=20000, sumq=1):

    final_list = []
    x = np.r_[[i[0] for i in Donuts]]
    y = np.r_[[i[1] for i in Donuts]]
    if x.size == 0:
        return final_list

    x_anchors = find_anchors(x, min_count=min_count, min_dis=r, res=res)
    y_anchors = find_anchors(y, min_count=min_count, min_dis=r, res=res)
    r = max(r // res, 1)
    visited = set()

    x_map = defaultdict(list)
    for idx_a, x_a in enumerate(x_anchors):
        for b in range(x_a[1], x_a[2] + 1):
            x_map[b].append(idx_a)
    y_map = defaultdict(list)
    for idx_b, y_a in enumerate(y_anchors):
        for b in range(y_a[1], y_a[2] + 1):
            y_map[b].append(idx_b)

    buckets = defaultdict(list)
    for xi_v, yi_v in zip(x.tolist(), y.tolist()):
        xs_a = x_map.get(xi_v)
        ys_a = y_map.get(yi_v)
        if xs_a and ys_a:
            val = Donuts[(xi_v, yi_v)][0]
            for ia in xs_a:
                for ib in ys_a:
                    buckets[(ia, ib)].append((val, (xi_v, yi_v)))

    for ia in range(len(x_anchors)):
        for ib in range(len(y_anchors)):
            sort_list = buckets.get((ia, ib))
            if sort_list:
                sort_list.sort(reverse=True)
                _cluster_core(sort_list, r, visited, final_list)

    sort_list = [] # out of anchor
    for i, j in zip(x, y):
        if (i, j) in visited:
            continue
        sort_list.append((Donuts[(i, j)][0], (i, j)))
    sort_list.sort(reverse=True)
    _cluster_core(sort_list, r, visited, final_list)

    x_summits = set([i[0] for i in x_anchors])
    y_summits = set([i[0] for i in y_anchors])
    for i, j in zip(x, y):
        if (i, j) in visited:
            continue
        if not LL is None:
            qpass = (Donuts[(i, j)][-1] + LL[(i, j)][-1] <= sumq)
        else:
            qpass = (Donuts[(i, j)][-1] <= sumq / 2)

        if onlysummit:
            if qpass and ((i in x_summits) or (j in y_summits)):
                final_list.append(((i, j), (i, j), 0))
        else:
            if qpass:
                final_list.append(((i, j), (i, j), 0))

    return final_list
