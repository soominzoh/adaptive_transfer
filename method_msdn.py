"""
MSDN Method - Minimum Second Derivative Norm

가장 매끄러운 APW 선택: MSDN = mean((d²APW/dt²)²)
"""

import numpy as np
from atf_core import process_ptt


def compute_msdn(apw, fs):
    """
    MSDN 계산 - 2차 미분의 제곱 평균
    
    Parameters
    ----------
    apw : array
        Aortic pressure waveform
    fs : float
        Sampling frequency
        
    Returns
    -------
    msdn : float
        Mean squared second derivative
    """
    dt = 1.0 / fs
    
    # 1st derivative
    d1 = np.gradient(apw, dt)
    
    # 2nd derivative
    d2 = np.gradient(d1, dt)
    
    # MSDN
    msdn = float(np.mean(d2 ** 2))
    
    return msdn


def optimize_ptt_msdn(bpw, fs, ptt_min_sec=0.005, ptt_max_sec=0.3, ptt_step_sec=0.001):
    """
    PTT sweep - MSDN 최소화
    
    Parameters
    ----------
    bpw : array
        Brachial pressure waveform
    fs : float
        Sampling frequency
    ptt_min_sec : float
        Minimum PTT (초)
    ptt_max_sec : float
        Maximum PTT (초)
    ptt_step_sec : float
        PTT step (초)
        
    Returns
    -------
    best_result : dict or None
        Best result with lowest MSDN
    all_results : list of dict
        All valid results
    """
    ptt_candidates = np.arange(ptt_min_sec, ptt_max_sec + ptt_step_sec, ptt_step_sec)
    
    best_msdn = np.inf
    best_result = None
    all_results = []
    
    for ptt_sec in ptt_candidates:
        # APW reconstruction
        result = process_ptt(bpw, ptt_sec, fs)
        if result is None:
            continue
        
        # MSDN computation
        msdn = compute_msdn(result['apw'], fs)
        
        # Store result
        all_results.append({
            'ptt_sec': ptt_sec,
            'alpha': result['alpha'],
            'beta': result['beta'],
            'msdn': msdn
        })
        
        # Update best
        if msdn < best_msdn:
            best_msdn = msdn
            best_result = {**result, 'msdn': msdn}
    
    return best_result, all_results
