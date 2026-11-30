# 인공지능공학 3팀 — 종합운동장역 다음 날 수요 예측

## 제출 안내

- GitHub: https://github.com/sangmin65/jamsil-subway-demand-forecasting
- 제출 코드 브랜치: https://github.com/sangmin65/jamsil-subway-demand-forecasting/tree/feat/initial-experiment-setup
- 정확한 제출 코드 버전과 파일 SHA256: `SUBMISSION_MANIFEST.json`
- `submission_all.zip`: 코드·데이터·최종 저장 모델을 포함한 통합본. 이것 하나만 풀면 됩니다.
- 별도 제출 시 `source_code.zip`, `data.zip`, `final_models.zip`을 같은 폴더에 풉니다. 모두 `jamsil-subway-demand-forecasting/` 아래로 합쳐집니다.
- ZIP에는 `.git`, 가상환경, 캐시를 넣지 않았습니다. 데이터와 모델은 제출 압축본에 포함하며 GitHub에는 올리지 않습니다.

## 제출 예시와 실제 파일 대응

| 제출 예시 | 실제 파일 | 역할 |
|---|---|---|
| main.py / train.py | `src/experiment.py` | 학습 없는 사전 점검, RF·MLP·LSTM·CNN 학습, 검증, 저장 |
| model.py | `src/models.py` | RF 및 신경망 구조·활성화·옵티마이저 정의 |
| dataset.py | `src/dataset.py` | CSV 로딩, 범위 선택, 표준화, 인코딩, 과거 입력 창, 시간순 분할 |
| utils.py | `src/evaluation.py`, `src/losses.py`, `src/baselines.py` | MAE·RMSE, 조기 종료, Huber 손실, 단순 예측 기준 |
| 최종 평가 | `tools/evaluate_final.py` | 저장 모델과 해시 확인 후 RF·LSTM 50:50 비교 |
| requirements.txt | `requirements.txt`, `requirements-lock.txt`, `requirements-gpu-wsl-lock.txt` | 직접 의존성과 실제 CPU/GPU 환경 버전 |
| README.md | 이 문서 | 제출 구성과 실행 방법 |

`src/experiment.py`는 직접 파일 실행 대신 저장소 루트에서 `python -m src.experiment`로 실행합니다.
`tools/`에는 실험 실행·집계·분석 스크립트가 있고 `reports/experiments/`에는 EXP-001~016 및 분석·최종 평가 기록이 있습니다.
`README_PROJECT.md`와 `docs/RUNBOOK.md`는 개발 이력입니다. 과거의 미실행 표시와 외부 원본 경로는 해당 시점의 기록이며, 제출본 실행은 이 문서를 따릅니다.

## 사용 데이터

| 제출 경로 | 설명 |
|---|---|
| `data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv` | 실제 학습 입력. 승하차와 야구 수집 기록이 날짜 기준으로 결합된 자료 |
| `data/raw/KBO원천데이터_정리.csv` | 경기 원천 정리 자료. note는 사후 상태별 분석용이며 모델 입력에서 제외 |
| `data/raw/종합운동장역_2·9호선_2024-2025_1-12월_시간대별.csv` | 결합 전 승하차 자료, 참고·출처 추적용 |
| `data/reference/holidays_2024_2025.json` | 모델에서 사용하는 공휴일 참조 목록 |

팀원이 수집·제공한 자료를 바이트 변경 없이 포함했습니다. 학습 코드는 이미 결합된 CSV에서 시작하며 결합 전 자료부터의 크롤링·결합 전체를 자동 재현하는 패키지는 아닙니다. 출처·수집 점검 이력은 `docs/` 및 `reports/decisions/`에 있습니다.
실제 학습 범위는 2024~2025년 종합운동장역 2호선입니다. 다른 연도·9호선은 입력 파일에 있더라도 해당 학습 범위에서 제외합니다.
경기 기록 없음은 확정 비경기일이 아닙니다. 일정의 예측 전날 가용성 및 승하차 자료 공개 지연은 미검증입니다. 보충 공연·농구 자료는 학습하지 않았습니다.

## 실행 환경 설치

Python 3.12를 사용합니다. 아래 명령은 압축 해제 후 `jamsil-subway-demand-forecasting` 폴더에서 실행합니다.

Windows CPU 환경:

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
./.venv/Scripts/python.exe -m pip check
```

이후 명령의 `python`은 Windows에서는 `./.venv/Scripts/python.exe`로 바꿔 사용합니다.
Linux/WSL GPU 실험 환경은 별도 가상환경에 `requirements-gpu-wsl-lock.txt`를 설치합니다. 원래 CPU 실험은 TensorFlow 2.20.0, GPU 실험은 2.21.0을 사용했습니다. GPU 드라이버·환경은 `docs/RUNBOOK.md`의 GPU 절을 참고합니다. 설치 패키지의 배포 상태와 하드웨어에 따라 별도 환경 조정이 필요할 수 있으며, CPU/GPU 사이 결과의 완전 일치를 보장하지 않습니다.
`requirements.txt`는 핵심 학습 직접 의존성입니다. 그래프·PDF 작성 등 선택적 보조 도구는 matplotlib·reportlab·pypdf 등 별도 의존성과 일부 Windows 글꼴 경로를 사용합니다. 학습·전처리·지표 검증에는 문서 작성 도구가 필요하지 않습니다.

## 학습 없는 점검 — 먼저 실행

```powershell
python -m unittest discover -s tests -v
python -m src.experiment preflight --config configs/submission_rf.json --source "data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv" --kbo-source "data/raw/KBO원천데이터_정리.csv" --output outputs/check-rf
python -m src.experiment preflight --config configs/submission_lstm_cpu.json --source "data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv" --kbo-source "data/raw/KBO원천데이터_정리.csv" --output outputs/check-lstm
```

preflight는 데이터·모델 구성과 합성 입력 순전파를 확인하며 학습이나 실제 최종 평가를 하지 않습니다. 출력 폴더는 매번 새 이름으로 지정합니다. 학습 스크립트는 결과 디렉터리를 자동 생성합니다.

## 학습 재실행 — 오래 걸릴 수 있음

```powershell
python -m src.experiment train --config configs/submission_rf.json --source "data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv" --kbo-source "data/raw/KBO원천데이터_정리.csv" --output outputs/retrain-rf
python -m src.experiment train --config configs/submission_lstm_cpu.json --source "data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv" --kbo-source "data/raw/KBO원천데이터_정리.csv" --output outputs/retrain-lstm
```

RF 제출 설정은 원래 실행 설정에서 실행 대상을 RF·3일로만 좁힌 사본이며 모델 하이퍼파라미터는 동일합니다. LSTM 제출 설정은 최종 선택 실행 설정의 사본입니다. `configs/initial.json`은 최초 실험 값이며 최종 LSTM 설정이 아닙니다.
`submission_lstm.json`은 원래 GPU 필수 조건을 보존합니다. 위 예시의 `submission_lstm_cpu.json`은 GPU 필수 검사만 해제한 CPU 허용 사본이며 모델·학습 하이퍼파라미터는 같습니다. GPU 환경에서는 원래 설정을 사용합니다. CPU 재학습이 기존 GPU 결과와 같다는 의미는 아닙니다.
학습 실행은 상반기 검증까지 수행하며 하반기 최종 평가를 자동 수행하지 않습니다. 재학습 결과는 새로운 실행 결과이고 제출한 과거 모델과 동일하다고 가정하지 않습니다.

## 저장 모델과 기존 결과

- RF: `outputs/first-run-2026-11-03/rf_3d/model.joblib`
- LSTM: `outputs/loss-comparison-2026-11-11/mae/lstm_14d/model.keras`
- 각 실행의 원래 설정·전처리·검증 예측·날짜·보고서도 함께 포함했습니다.
- 최종 구성·고정 해시: `configs/final_evaluation.json`
- 이미 완료된 최종 결과: `reports/experiments/FINAL-001_frozen-evaluation.md`, `reports/metrics/final_evaluation.json`
- 최종 예측 사본: `submission_results/final-evaluation-2026-11-11/`

원래 최종 평가 재현 명령은 아래와 같습니다. 저장 모델·데이터가 필요하며, 결과 기록을 작성하므로 재현 전용 복사본에서 실행합니다. 현재 통합 ZIP에는 해당 출력 경로를 비워 두었습니다. CPU/GPU 차이로 기존 검증 예측과의 엄격한 일치 검사가 실패할 경우 허용오차를 임의로 바꾸지 말고 원래 GPU 환경을 확인합니다.

```powershell
python tools/evaluate_final.py --source "data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv" --kbo-source "data/raw/KBO원천데이터_정리.csv"
```

이 명령은 `outputs/final-evaluation-2026-11-11`을 새로 만들고 기존 보고서 경로에 재현 결과를 씁니다. 재학습한 모델로 자동 대체하지 않습니다. 제출 준비 과정에서는 새 학습·하반기 재평가를 실행하지 않았습니다.

## 최종 요약과 한계

- 학습 2024년 352일 / 검증 2025년 상반기 181일 / 최종 2025년 하반기 178일(사전 탐색 6일 제외).
- RF: 과거 3일, 나무 200개, 최대 깊이 10, 최소 잎 표본 3, 시드 42.
- LSTM: 과거 14일, LSTM 32유닛 1층 → 부가정보 결합 → Dense 32 → 출력 36. Adam 0.003, MAE, 배치 8, 최대 2,000회, patience 50, Dropout 0, 시드 42.
- 음수 예측을 각 모델에서 0으로 보정 후 50:50 평균. 반올림 없음.
- 최종 MAE: RF 246.98명, 결합 241.04명(2.41% 개선). 고수요·피크 오차와 RMSE는 악화했으며 모든 기간·상황의 우위를 주장하지 않습니다.
- 목표는 하루 앞 시간대별 전체 승하차이며 야구 인과 효과나 역내 동시 체류 인원을 예측한 것이 아닙니다.

## 제출 준비 검증 (2026-11-30)

- 기존 Windows CPU 가상환경에서 테스트 16개 통과(일부는 합성 자료의 짧은 학습·저장·복원 검사 포함).
- 통합 ZIP을 별도 폴더에 실제 압축 해제하여 RF 및 CPU 허용 LSTM 사전 점검 통과. 새로운 실험 학습·하반기 재평가 없음.
- `.git` 없는 압축 해제본은 환경 보고서의 Git 값을 null로 기록하며 실행됩니다. 제출 원본 커밋은 매니페스트에서 확인합니다.
- 입력 CSV는 기존 최종 평가의 SHA256과 일치하며, 최종 모델·전처리·원래 설정은 고정 해시와 일치합니다. ZIP CRC 및 포함 파일 바이트 대조를 통과했습니다.
- 새 컴퓨터에서 패키지를 처음부터 설치하는 검증은 하지 않았습니다. TensorFlow의 기존 deprecated API 경고는 발생했지만 위 점검은 정상 종료했습니다.
