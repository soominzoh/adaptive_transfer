"""
DEDP Method - Diastolic Exponential Decay Pressure
Du et al. (2023)에서 DEDP의 레퍼런스로 활용한 Tagawa et al. (2019)를 참고하여 구현했습니다

이완기 구간의 지수 감쇠 함수: P(t) = P₀ * exp(-λt)

대안:
    Gao et al. (2016)에서는 “candidate central BP waveform over each diastolic interval is log transformed, and a line is fitted to these data”
    즉 APW를 로그 변환해서 linear fitting을 했습니다. 이 방법도 고려해보는 것이 좋을 것 같습니다.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist
from atf_core import process_ptt


def exponential_decay(t, P0, lam):
    """지수 감쇠 함수"""
    return P0 * np.exp(-lam * t)


def compute_dedp(apw, fs, dn_sec, end_sec=None):
    """
    DEDP 계산 - 이완기 구간 지수 감쇠 fitting
    
    Parameters
    ----------
    apw : array
        Aortic pressure waveform
    fs : float
        Sampling frequency
    dn_sec : float
        Diastolic start time (seconds)
    end_sec : float, optional
        Diastolic end time (seconds)
        
    Returns
    -------
    출력 (dict)
        mse, lambda, P0, r_squared, wald_p, wald_pass
    
    Note
    ----
    Wald test는 아래 내용을 참고하여 제가 임의로 추가했습니다.
    Tagawa et al. (2019): "The curve fitting was considered successful if λ was statistically different from 0"
    즉 λ=0이면 지수 감쇠가 없다는 의미

        W = (추정값 - 귀무가설값) / 표준오차
        W < 1.96 이면 귀무가설 채택 (λ=0), 지수감쇠가 아니라는 뜻
    """
    apw = np.asarray(apw, dtype=float)
    N = len(apw)
    t = np.arange(N) / fs
    
    # Diastolic segment
    start_idx = int(np.argmin(np.abs(t - dn_sec)))
    end_idx = N if end_sec is None else int(np.argmin(np.abs(t - end_sec)))
    
    if end_idx <= start_idx:
        print("Error: end_idx <= start_idx")
        return None
    
    seg = apw[start_idx:end_idx]
    t_seg = t[start_idx:end_idx] - t[start_idx]
    
    try:
        # Curve fitting
        params, pcov = curve_fit(
            exponential_decay, t_seg, seg,
            p0=[seg[0], 0.1],  # P0 시작값은 seg[0]의 압력값. λ는 0.1
            bounds=([0.0, 0.0], [np.inf, np.inf]),  # P0 및 λ이 음수인거는 말이 안 되니 양수로 bound 설정

            # 수렴 안 하는것같으면 maxfev값 조정,혹은 scipy.optimize.curve_fit 다른 파라미터 조정
            # maxfev=5000 
        )
        P0_fit, lam_fit = params
        
        # Residuals
        seg_pred = exponential_decay(t_seg, P0_fit, lam_fit)
        residual = seg - seg_pred
        mse = float(np.mean(residual ** 2))
        
        # R-square
        ss_res = np.sum(residual ** 2)
        ss_tot = np.sum((seg - np.mean(seg)) ** 2)
        r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        
        # Wald test (λ ≠ 0?)
        # 그냥 pass/fail만 표시하고 fail에 대한 조건은 따로 안 걸어놨습니다
        se_lam = np.sqrt(pcov[1, 1])
        if se_lam > 1e-12:
            t_stat = lam_fit / se_lam
            df = len(seg) - 2
            p_value = float(2 * (1 - t_dist.cdf(np.abs(t_stat), df)))
        else:
            p_value = 1.0
        
        return {
            'mse': mse,
            'lambda': float(lam_fit),
            'P0': float(P0_fit),
            'r_squared': r_squared,
            'wald_p': p_value,
            'wald_pass': (p_value < 0.05)
        }
        
    except Exception:
        return {'mse': np.inf, 'lambda': np.nan, 'P0': np.nan,
                'r_squared': 0.0, 'wald_p': 1.0, 'wald_pass': False}


def optimize_ptt_dedp(bpw, fs, dn_sec, end_sec=None,
                       ptt_min_sec=0.005, ptt_max_sec=0.3, ptt_step_sec=0.001):
    """
    PTT sweep - DEDP 최소화
    논문이랑 다르게 우선 ptt min~max 범위를 임의로 지정
    
    Parameters
    ----------
    bpw : array
        Brachial pressure waveform
    fs : float
        Sampling frequency
    dn_sec : float
        DN time in BPW (seconds)
    end_sec : float, optional
        End time in BPW (seconds)
    ptt_min_sec : float
        Minimum PTT (seconds)
    ptt_max_sec : float
        Maximum PTT (seconds)
    ptt_step_sec : float
        PTT step (seconds)
        
    Returns
    -------
    best_result : dict or None
        Best result with lowest MSE
    all_results : list of dict
        All valid results
    """
    ptt_candidates = np.arange(ptt_min_sec, ptt_max_sec + ptt_step_sec, ptt_step_sec)
    
    best_mse = np.inf
    best_result = None
    all_results = []
    
    for ptt_sec in ptt_candidates:
        # APW reconstruction
        result = process_ptt(bpw, ptt_sec, fs)
        if result is None:
            continue
        
        # DEDP 계산
        dedp = compute_dedp(result['apw'], fs, dn_sec, end_sec)
        
        if np.isinf(dedp['mse']) or np.isnan(dedp['mse']):
            continue
        
        # 결과 저장
        all_results.append({
            'ptt_sec': ptt_sec,
            'alpha': result['alpha'],
            'beta': result['beta'],
            'mse': dedp['mse'],
            'lambda': dedp['lambda'],
            'r_squared': dedp['r_squared'],
            'wald_pass': dedp['wald_pass']
        })
        
        # Update best DEDP
        if dedp['mse'] < best_mse:
            best_mse = dedp['mse']
            best_result = {**result, **dedp}
    
    return best_result, all_results
