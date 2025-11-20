# ATF 논문 재현

> Du et al. - 2023 - Personalized aortic pressure waveform estimation from brachial pressure waveform using an adaptive transfer function 

위 논문의 방법론을 재현, P3의 초수축기 구간 Brachial Oscillometric Waveform을 Aortic Waveform으로 복원을 시도

Aortic Waveform, 혹은 해당 파형의 AIx, SPTI/DPTI, PPA 등의 지표를 산출하여 분류모델에 활용하고자 함




```프로젝트 구조
adaptive_transfer/
├── atf_core.py # ATF 핵심 수식 구현
│ # - α, β 추정 (estimate_alpha_beta)
│ # - 전달함수 구성 (build_transfer_function)
│ # - APW 복원 (reconstruct_apw)
│
├── main.py # 메인 실행 스크립트
│ # - 세그먼트 로드 및 최적화 실행
│ # - 결과 시각화 및 저장
│
├── method_msdn.py
│ # - MSDN 기반 PTT 추정
│
├── method_dedp.py 
│ # - DEDP 기반 PTT 추정
│
├── segmentation/ # 세그먼트 추출 관련
│ ├── segmentation.py # 세그먼트 추출 (manual annotation)
│ ├── segments/ # 추출된 세그먼트 저장 폴더
│ │ ├── normal/ # 정상군 세그먼트 
│ │ └── abnormal/ # 질환군 세그먼트 
│ └── .csv # 원본 P3 데이터 파일들
│
├── references/ # 관련 논문 및 참고 자료
│ ├── Du et al. 2023 # 메인 논문 (ATF)
│ └── DEDP관련 레퍼/ # DEDP 관련 참고 논문들
│
└── plots/ # 결과 플롯 
```



## 핵심 모듈
### **atf_core.py**
Du et al. (2023) 논문의 ATF 수식을 구현한 핵심 모듈입니다.

**주요 함수:**
- `estimate_alpha_beta(bpw, ptt_samples, fs)`: 감쇠 계수 α와 반사 계수 β를 추정 (논문 11번 식)
- `build_transfer_function(alpha, beta, ptt_sec, N, fs)`: H(ω) 수식 구현
- `reconstruct_apw(bpw, alpha, beta, ptt_sec, fs)`: BPW를 APW로 복원 (APW(ω) = BPW(ω) / H(ω))
- `process_ptt(bpw, ptt_sec, fs)`: 특정 PTT 값에 대해 APW 복원

### **main.py**
메인 실행 스크립트로, 세그먼트를 입력받아 PTT 최적화를 수행합니다.

**주요 기능:**
- MSDN 또는 DEDP 방법 선택하여 PTT 최적화 실행
- 결과 시각화 및 csv로 저장

**사용 방법:**

1. **스크립트 직접 실행:**
   `main.py` 파일 하단의 `if __name__ == "__main__"` 블록 파라미터 수정 및 실행:
   n
   from main import run
   
   run(
       segment_csv="segmentation/segments/normal/segment_0002.csv", 
       method='DEDP',  # 또는 'MSDN' 
       ptt_min_sec=0.005,   # 5 ms
       ptt_max_sec=0.3,     # 300 ms
       ptt_step_sec=0.001   # 1 ms
   )

2. **다른 스크립트에서 import:**
   from main import run
   
   run(
       segment_csv="segmentation/segments/normal/segment_0002.csv", 
       method='DEDP'
   )

**출력:**
- `output/` 폴더에 결과 플롯 이미지 (`result_*.png`) 및 CSV 파일 (`apw_*.csv`) 저장



## PTT 추정 방법

Du et al. 논문에서는 PTT 탐색 범위의 하한을 1 샘플, 상한을 APW에서 파형 분리(waveform separation, double peak)가 일어나기 직전까지로 했으나, 상한 기준이 모호하여 현재 구현에서는 시간 범위 탐색을 사용합니다 (기본값: 5-300 ms).


1. **MSDN (Minimum Second Derivative Norm)**
   - 가장 매끄러운 APW를 선택 (2차 미분 최소화)
   - 계산이 빠르고 간단함

2. **DEDP (Diastolic Exponential Decay Pressure)**
   - 이완기 지수 감쇠가 가장 잘 맞는 APW를 선택

---


### **method_msdn.py**

논문의 MSDN 간단히 구현해봤으며, 참고용으로만 활용 부탁드립니다.

---

### **method_dedp.py**
**DEDP (Diastolic Exponential Decay Pressure)** ":이완기 구간의 APW가 지수 감쇠 함수 P(t) = P₀e^(-λt)에 가장 잘 curve fitting 되는 PTT를 선택
Tagawa et al. (2019)의 지수 감쇠 함수를 참고했습니다.

**핵심 함수:**
- `compute_dedp(apw, fs, dn_sec, end_sec)`: 이완기 구간 지수 감쇠 fitting 및 MSE, λ, R² 계산
- `optimize_ptt_dedp(bpw, fs, dn_sec, end_sec, ptt_min_sec, ptt_max_sec, ptt_step_sec)`: PTT 범위를 스윕하며 DEDP MSE 최소화

---

## 세그먼트 추출

### **segmentation/segmentation.py**
P3 파형에서 비트 단위 세그먼트를 수동으로 추출하여 세그먼트 별로 저장

**작동 방식:**
1. 원본 P3 데이터에 bandpass filter (0.5-40 Hz) 적용
2. 필터링된 신호를 2초 단위로 표시
3. 각 비트마다 3개 포인트를 클릭하여 annotation:
   - 첫 번째: Beat Start (foot)
   - 두 번째: Dicrotic Notch (DN)
   - 세 번째: Beat End (next foot)
4. 'Done' 버튼으로 세그먼트 저장

**입력:** `segmentation/` 폴더의 CSV 파일 (P3 데이터)  
**출력:** `segmentation/segments/` 폴더에 개별 세그먼트 CSV 및 메타데이터 저장

**필터링 관련:**
- Baseline drift 제거를 위해 필터링이 필요하나, 필터링 조건에 따라 이완기 구간의 morphology와 지수함수 fitting에 영향을 줍니다.
- 보수적으로 적용해야 할 것 같으며, 현재는 0.5-40 Hz bandpass filter를 사용합니다.
- 메인 논문 (Du et al., 2023)에는 필터링 관련 세부적인 언급은 없습니다

**Diastolic 구간 정의:**
- Dicrotic notch의 정확한 시작점에 대한 명확한 정의가 없습니다.
- Tagawa 논문의 figure를 참고하여 dicrotic notch 시작 부분부터 diastolic 구간으로 사용했습니다.

![Tagawa et al., 2019 - Diastolic Exponential Decay](./references/Tagawa_figure1.png)  
*Figure 1. Tagawa et al. (2019) - Diastolic exponential decay fitting 예시. (A) 대동맥압 파형에서 (B) 이완기 구간을 추출하여 지수함수 P(t) = P₀e^(-λt)로 fitting.*

---


## 결과 예시

### 정상군 파형 복원 예시
![정상군 복원 예시](./plots/result_sample_normal.png)
일반적인 중심 대동맥 → 상완 커프 사이의 PTT는 0.1-0.2초 (100-200 ms)인데, 결과에서는 37 ms로 작게 나옵니다. 

### 질환군 파형 복원 예시 1
![질환군 복원 예시](./plots/result_sample_abnormal.png)
α, β 값이 대부분 **음수**로 나와 PTT 추정이 실패한 경우입니다.

### 질환군 파형 복원 예시 2
![질환군 복원 예시](./plots/result_sample_abnormal2.png)
지수함수 fit 품질이 낮아 Wald test에 실패한 경우입니다. 이완기 구간이 지수 감쇠 모양을 잘 따르지 않는 경우입니다.

---

TO-DOs

- 필터링 기준 (HR/60)*0.8로 적용