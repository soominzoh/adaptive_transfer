"""
Main - ATF 실행 스크립트
세그먼트 지정하고 MSDN 또는 DEDP로 PTT 최적화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def load_segment(csv_path):
    """세그먼트 데이터 및 메타데이터 로드"""
    # BPW 로드
    df = pd.read_csv(csv_path)
    bpw = df["filtered"].values.astype(float)
    
    # 메타데이터 로드
    meta_path = csv_path.replace('.csv', '_meta.txt')
    metadata = {}
    
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            for line in f:
                line = line.strip()
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    if 'DN time (relative)' in key:
                        metadata['dn_relative'] = float(value.split()[0])
                    elif 'Duration' in key:
                        metadata['duration'] = float(value.split()[0])
                    elif 'Sampling rate' in key:
                        metadata['fs'] = float(value.split()[0])
    
    return bpw, metadata


def save_apw_csv(apw, bpw, fs, output_dir, segment_name, method, ptt_sec):
    """복원된 APW를 CSV로 저장 """
    N = len(apw)
    
    # APW time-shift 보정 (플롯과 동일)
    # 전달함수의 e^(-jωPTT) 항 때문에 APW가 앞으로 shift됨
    # +ptt_samples만큼 다시 뒤로 밀어서 저장
    ptt_samples = int(round(ptt_sec * fs))
    
    if ptt_samples > 0 and ptt_samples < N:
        apw_shifted = np.roll(apw, +ptt_samples)
    else:
        apw_shifted = apw
    
    df = pd.DataFrame({
        'bpw': bpw,
        'apw': apw_shifted
    })
    
    csv_path = os.path.join(output_dir, f"apw_{segment_name}_{method}_PTT{ptt_sec*1000:.1f}ms.csv")
    df.to_csv(csv_path, index=False)
    print(f"[OK] BPW/APW saved: {csv_path}")
    return csv_path


def plot_results(best_result, all_results, method, save_path):
    """결과 시각화"""
    bpw = best_result.get('bpw')
    apw = best_result['apw']
    fs = best_result.get('fs', 250.0)
    N = len(apw)
    t = np.arange(N) / fs
    
    # APW time-shift 보정 (플롯용)
    # 전달함수의 e^(-jωPTT) 항 때문에 APW가 앞으로 shift됨
    # +ptt_samples만큼 뒤로 shift해서 플롯에 표시
    ptt_sec = best_result.get('ptt_sec', 0.0)
    ptt_samples = int(round(ptt_sec * fs))
    
    if ptt_samples > 0 and ptt_samples < N:
        apw_plot = np.roll(apw, +ptt_samples)  
    else:
        apw_plot = apw
    
    # PTT 데이터 추출
    ptt_values = [r['ptt_sec'] for r in all_results]
    alpha_values = [r['alpha'] for r in all_results]
    beta_values = [r['beta'] for r in all_results]
    
    if method == 'MSDN':
        metric_values = [r['msdn'] for r in all_results]
        metric_name = 'MSDN'
        metric_str = f"{best_result['msdn']:.2e}"
    else:  # DEDP
        metric_values = [r['mse'] for r in all_results]
        metric_name = 'MSE (DEDP)'
        metric_str = f"MSE={best_result['mse']:.2e}, λ={best_result['lambda']:.4f}, R²={best_result['r_squared']:.3f}"
    
    # Plot
    fig = plt.figure(figsize=(15, 20))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # (1) PTT vs Metric
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(ptt_values, metric_values, 'o-', markersize=4, linewidth=1.5, alpha=0.7)
    ax1.axvline(best_result['ptt_sec'], color='red', linestyle='--', linewidth=2,
                label=f"Best PTT = {best_result['ptt_sec']*1000:.1f} ms ({best_result['ptt_sec']:.4f} s)")
    ax1.set_xlabel("PTT (s)", fontsize=12)
    ax1.set_ylabel(metric_name, fontsize=12)
    ax1.set_title(f"{metric_name} vs PTT (n={len(all_results)} candidates)", 
                  fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # (2) PTT vs Alpha
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(ptt_values, alpha_values, 'o-', markersize=3, linewidth=1.5, 
             alpha=0.7, color='tab:green')
    ax2.axvline(best_result['ptt_sec'], color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_xlabel("PTT (s)", fontsize=11)
    ax2.set_ylabel("α", fontsize=11)
    ax2.set_title("Alpha vs PTT", fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # (3) PTT vs Beta
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(ptt_values, beta_values, 'o-', markersize=3, linewidth=1.5,
             alpha=0.7, color='tab:orange')
    ax3.axvline(best_result['ptt_sec'], color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel("PTT (s)", fontsize=11)
    ax3.set_ylabel("β", fontsize=11)
    ax3.set_title("Beta vs PTT", fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # (4) Waveforms
    ax4 = fig.add_subplot(gs[2, :])
    if bpw is not None:
        ax4.plot(t, bpw, 'b-', alpha=0.5, linewidth=1.5, label='BPW')
    ax4.plot(t, apw_plot, 'r-', linewidth=1.5, label='APW (reconstructed)')
    
    # DEDP일 때 지수함수 곡선 추가
    if method == 'DEDP' and 'lambda' in best_result and 'P0' in best_result:
        dn_sec = best_result.get('dn_relative', None)
        end_sec = best_result.get('duration', None)
        
        if dn_sec is not None and not np.isnan(best_result['lambda']) and best_result['lambda'] > 0:
            # 이완기 구간 찾기
            start_idx = int(np.argmin(np.abs(t - dn_sec)))
            if end_sec is not None:
                end_idx = int(np.argmin(np.abs(t - end_sec)))
            else:
                end_idx = N
            
            if end_idx > start_idx:
                # 이완기 구간 시간축 (DN 시작을 t=0으로)
                t_diastole = t[start_idx:end_idx] - t[start_idx]
                
                # 지수함수: P(t) = P0 * exp(-λt)
                P0 = best_result['P0']
                lam = best_result['lambda']
                exp_fit = P0 * np.exp(-lam * t_diastole)
                
                # 원래 시간축으로 변환
                t_exp = t[start_idx:end_idx]
                
                # 지수함수 곡선 플롯
                ax4.plot(t_exp, exp_fit, 'g--', linewidth=2, alpha=0.8, 
                        label=f'Exponential fit (λ={lam:.4f})')
    
    ax4.set_xlabel("Time [s]", fontsize=11)
    ax4.set_ylabel("Amplitude", fontsize=11)
    ax4.set_title(
        f"Best Result: PTT={best_result['ptt_sec']*1000:.1f}ms ({best_result['ptt_sec']:.4f}s), "
        f"α={best_result['alpha']:.2f}, β={best_result['beta']:.2f}, {metric_str}",
        fontsize=11, fontweight='bold'
    )
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[OK] Plot saved: {save_path}")
    plt.show()


def run(segment_csv, method='MSDN', ptt_min_sec=0.005, ptt_max_sec=0.3, ptt_step_sec=0.001):
    """
    메인 실행 함수
    
    Parameters
    ----------
    segment_csv : str
        세그먼트 CSV 경로
    method : str
        'MSDN' 또는 'DEDP'
    ptt_min_sec : float
        PTT 최소값 (초 단위)
    ptt_max_sec : float
        PTT 최대값 (초)
    ptt_step_sec : float
        PTT 스텝 (초)
    """
    method = method.upper()
    print("="*60)
    print(f"ATF - {method} Method")
    print("="*60)
    
    # Output 폴더 생성
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    # 세그먼트 이름 추출 
    segment_name = os.path.splitext(os.path.basename(segment_csv))[0]
    
    # 데이터 로드
    bpw, metadata = load_segment(segment_csv)
    fs = metadata.get('fs', 250.0)
    
    print(f"\nSegment: {os.path.basename(segment_csv)}")
    print(f"Samples: {len(bpw)} ({len(bpw)/fs:.3f} s)")
    print(f"Fs: {fs} Hz")
    print(f"Output directory: {output_dir}/")
    
    # 최적화
    if method == 'MSDN':
        from method_msdn import optimize_ptt_msdn
        
        print(f"\nRunning MSDN optimization...")
        print(f"PTT range: {ptt_min_sec*1000:.1f}-{ptt_max_sec*1000:.1f} ms ({ptt_min_sec:.4f}-{ptt_max_sec:.4f} s, step: {ptt_step_sec:.4f} s)")
        
        best_result, all_results = optimize_ptt_msdn(
            bpw, fs, ptt_min_sec, ptt_max_sec, ptt_step_sec
        )
        
        if best_result is None:
            print("Failed - no valid candidates")
            return
        
        print(f"  Valid candidates: {len(all_results)}")
        print(f"\n  Best PTT: {best_result['ptt_sec']*1000:.1f} ms ({best_result['ptt_sec']:.4f} s)")
        print(f"  Alpha: {best_result['alpha']:.4f}")
        print(f"  Beta: {best_result['beta']:.4f}")
        print(f"  MSDN: {best_result['msdn']:.6e}")
        
        # BPW 추가 (플롯용)
        best_result['bpw'] = bpw
        best_result['fs'] = fs
        
        # 플롯 저장
        plot_path = os.path.join(output_dir, f"result_{segment_name}_msdn.png")
        plot_results(best_result, all_results, 'MSDN', plot_path)
        
        # APW CSV 저장 (BPW 포함, time 축 제외)
        save_apw_csv(best_result['apw'], bpw, fs, output_dir, segment_name, 'MSDN', best_result['ptt_sec'])
        
    elif method == 'DEDP':
        from method_dedp import optimize_ptt_dedp
        
        if 'dn_relative' not in metadata:
            print("[X] Error: DEDP requires 'dn_relative' in metadata")
            return
        
        dn_sec = metadata['dn_relative']
        end_sec = metadata.get('duration', None)
        
        print(f"DN time: {dn_sec:.4f} s")
        if end_sec:
            print(f"End time: {end_sec:.4f} s")
        
        print(f"\nRunning DEDP optimization...")
        print(f"PTT range: {ptt_min_sec*1000:.1f}-{ptt_max_sec*1000:.1f} ms ({ptt_min_sec:.4f}-{ptt_max_sec:.4f} s, step: {ptt_step_sec:.4f} s)")
        
        best_result, all_results = optimize_ptt_dedp(
            bpw, fs, dn_sec, end_sec, ptt_min_sec, ptt_max_sec, ptt_step_sec
        )
        
        if best_result is None:
            print("Failed - no valid candidates")
            return
        
        print(f"  Valid candidates: {len(all_results)}")
        print(f"\n  Best PTT: {best_result['ptt_sec']*1000:.1f} ms ({best_result['ptt_sec']:.4f} s)")
        print(f"  Alpha: {best_result['alpha']:.4f}")
        print(f"  Beta: {best_result['beta']:.4f}")
        print(f"  MSE: {best_result['mse']:.6e}")
        print(f"  Lambda: {best_result['lambda']:.6f}")
        print(f"  R²: {best_result['r_squared']:.4f}")
        print(f"  Wald: {'PASS' if best_result['wald_pass'] else 'FAIL'}")
        
        # BPW 추가 (플롯용)
        best_result['bpw'] = bpw
        best_result['fs'] = fs
        best_result['dn_relative'] = dn_sec  # DEDP 지수함수 플롯용
        best_result['duration'] = end_sec  # DEDP 지수함수 플롯용
        
        # 플롯 저장
        plot_path = os.path.join(output_dir, f"result_{segment_name}_dedp.png")
        plot_results(best_result, all_results, 'DEDP', plot_path)
        
        # APW CSV 저장 
        save_apw_csv(best_result['apw'], bpw, fs, output_dir, segment_name, 'DEDP', best_result['ptt_sec'])
    
    else:
        print(f"[X] Unknown method: {method}")
        return
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # segment 파일 경로 입력
    SEGMENT_CSV = r"D:\codes\adaptive_transfer\segmentation\segments\normal\01054557508_2\segment_0004.csv" #원하는 segment 지정
    
    # 실행
    run(
        segment_csv=SEGMENT_CSV,
        method='DEDP', # or MSDN
        ptt_min_sec=0.05,  # 50 ms
        ptt_max_sec=0.2,    # 200 ms
        ptt_step_sec=0.001  # 1 ms
    )

