"""
ATF Core - APW 복원 수식 

주요 수식:
1. 11번 식: ΔBPW(n + n_AB + 1) = θ1·ΔBPW(n + n_AB) + θ2·ΔBPW(n - n_AB)
   → α = Fs * (1 - θ1), β = -Fs * θ2

2. 반사 계수(주파수영역): Γ_B(ω) = β / (jω + α) 

3. (Adaptive) Transfer Function: H(ω) = (1 + Γ_B(ω)) * e^(-jωPTT) / (1 + Γ_B(ω) * e^(-2jωPTT))

4. APW Reconstruction: APW(ω) = BPW(ω) / H(ω)
"""

import numpy as np


def estimate_alpha_beta(bpw, ptt_samples, fs):
    """
    Du et al. 11번 식 풀이 - α, β 추정
    
    ΔBPW(n + n_AB + 1) ≈ θ1 * ΔBPW(n + n_AB) + θ2 * ΔBPW(n - n_AB)
    
    where:
        θ1 = (1 - α/Fs)
        θ2 = (-β/Fs)
    
    따라서:
        α = Fs * (1 - θ1)
        β = -Fs * θ2
    
    Parameters
    ----------
    bpw : array
        Brachial pressure waveform
    ptt_samples : int
        PTT, in samples (n_AB)
    fs : float
        Sampling frequency (Hz)
        
    Returns
    -------
    alpha : float
        감쇠 계수
    beta : float
        반사 계수
    """
    bpw = np.asarray(bpw, dtype=float)
    d_bpw = np.diff(bpw)
    
    n_ab = ptt_samples
    n_min = n_ab
    n_max = len(d_bpw) - n_ab - 2
    
    # LS regression
    n_indices = np.arange(n_min, n_max)
    N_row = len(n_indices)
    
    y = np.zeros(N_row)
    Phi = np.zeros((N_row, 2))
    
    for i, n in enumerate(n_indices):
        y[i] = d_bpw[n + n_ab + 1]
        Phi[i, 0] = d_bpw[n + n_ab]
        Phi[i, 1] = d_bpw[n - n_ab]
    
    theta, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    theta1, theta2 = theta
    
    # Convert to alpha, beta
    alpha = fs * (1.0 - theta1)
    beta = -fs * theta2
    
    return float(alpha), float(beta)


# H(ω) 수식 전개
def build_transfer_function(alpha, beta, ptt_sec, N, fs):
    """
    Transfer Function H(ω) 구성
    
    Γ_B(ω) = β / (jω + α)
    H(ω) = (1 + Γ_B(ω)) * e^(-jωPTT) / (1 + Γ_B(ω) * e^(-2jωPTT))
    
    Parameters
    ----------
    alpha : float
        감쇠 계수
    beta : float
        반사 계수
    ptt_sec : float
        PTT in seconds
    N : int
        Signal length
    fs : float
        Sampling frequency (Hz)
        
    Returns
    -------
    H : Transfer function 
    """
    #  FFT 주파수 축 [Hz] → 각주파수 [rad/s]
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    omega = 2 * np.pi * freqs
    
    # Γ_B(ω)
    Gamma_B = beta / (1j * omega + alpha)
    
    # 전달지연에 의한 위상 (PTT 한 번/두 번 왕복)
    exp_minus_jw_ptt = np.exp(-1j * omega * ptt_sec)
    exp_minus_2jw_ptt = np.exp(-2j * omega * ptt_sec)
    
    # 분자 분모 구성
    numerator = (1.0 + Gamma_B) * exp_minus_jw_ptt
    denominator = 1.0 + Gamma_B * exp_minus_2jw_ptt
    
    # divide-by-zero 방지
    denominator = np.where(
        np.abs(denominator) < 1e-6,
        1e-6 * np.exp(1j * np.angle(denominator)),
        denominator
    )
    
    H = numerator / denominator
    
    return H


# H(ω)적용하여 BPW → APW 
## fft가 아니라 라플라스 변환 사용해야 함
## 우선은 rfft로 구현
def reconstruct_apw(bpw, alpha, beta, ptt_sec, fs):
    """
    APW 복원: APW(ω) = BPW(ω) / H(ω)
    
    Parameters
    ----------
    bpw : array
        Brachial pressure waveform
    alpha : float
        감쇠 계수
    beta : float
        반사 계수
    ptt_sec : float
        PTT in seconds
    fs : float
        Sampling frequency (Hz)
        
    Returns
    -------
    apw : array
        Reconstructed aortic pressure waveform
    """
    bpw = np.asarray(bpw, dtype=float)
    N = len(bpw)
    
    # Build transfer function
    H = build_transfer_function(alpha, beta, ptt_sec, N, fs)
    
    # FFT of BPW
    BPW_f = np.fft.rfft(bpw)
    
    # APW in frequency domain
    APW_f = BPW_f / H
    
    # Inverse FFT
    apw = np.fft.irfft(APW_f, n=N)
    
    return apw


def process_ptt(bpw, ptt_sec, fs):
    """
    단일 PTT 값에 대해 APW 복원
    
    Parameters
    ----------
    bpw : array
        Brachial pressure waveform
    ptt_sec : float
        PTT in seconds
    fs : float
        Sampling frequency (Hz)
        
    Returns
    -------
    result : dict or None
        Keys: 'apw', 'alpha', 'beta', 'ptt_sec'
        α 또는 β가 0 이하이면 None 반환
    """
    ptt_samples = int(round(ptt_sec * fs))
    
    # ptt 0이면 오류나는거 방지하기
    # 지금은 0일 일은 없으니 주석처리
    #if ptt_samples < 1:
    #    ptt_samples = 1
    
    try:
        # alpha, beta 추정
        alpha, beta = estimate_alpha_beta(bpw, ptt_samples, fs)
        
        # alpha, beta 음수면 None으로
        if alpha <= 0 or beta <= 0:
            return None
        
        # APW 복원
        apw = reconstruct_apw(bpw, alpha, beta, ptt_sec, fs)
        
        return {
            'apw': apw,
            'alpha': alpha,
            'beta': beta,
            'ptt_sec': ptt_sec
        }
        
    except Exception:
        return None

