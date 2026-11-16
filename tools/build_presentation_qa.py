"""Presentation Q&A, verified code anchors and portable code snapshot. No training."""
from pathlib import Path
import subprocess,json,zipfile,hashlib
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
SHA=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
BASE='https://github.com/sangmin65/jamsil-subway-demand-forecasting/blob/'+SHA+'/'
# Anchor strings are resolved and asserted against the current checkout.
anchors={
 'filter':('src/dataset.py','def load_frame'),
 'pre':('src/dataset.py','def fit_preprocessor'),
 'context':('src/dataset.py','def make_context'),
 'window':('src/dataset.py','histories = np.stack'),
 'split':('src/dataset.py','split_masks ='),
 'inputs':('src/dataset.py','def inputs'),
 'rf':('src/models.py','return RandomForestRegressor'),
 'seed':('src/models.py','keras.utils.set_random_seed'),
 'mlp':('src/models.py','if name == "mlp":'),
 'lstm':('src/models.py','x = keras.layers.LSTM'),
 'cnn':('src/models.py','daily = keras.layers.TimeDistributed'),
 'head':('src/models.py','output = keras.layers.Dense'),
 'dropout':('src/models.py','rate = float(config.get'),
 'optimizer':('src/models.py','optimizer_name = config.get'),
 'loss':('src/models.py','loss_name = config.get'),
 'fit':('src/experiment.py','model.fit(x_train'),
 'checkpoint':('src/experiment.py','def on_epoch_end'),
 'infer':('src/experiment.py','def predict_neural'),
 'metric':('src/evaluation.py','def metrics'),
 'stop':('src/evaluation.py','class StopTracker'),
 'seedlist':('configs/seeds_2026-11-07.json','"seed_selection"'),
 'seedrun':('tools/run_seed_comparison.py','trial_config.update(seed=seed'),
 'three':('configs/learning_tuning.json','"seeds"'),
 'final':('configs/final_evaluation.json','"seed"'),
 'combine':('tools/evaluate_final.py',"combined=(predictions['RF']"),
 'freeze':('tools/evaluate_final.py',"for path,digest in spec['sha256'].items()"),
 'peak':('tools/evaluate_final.py','def diagnostics'),
 'boot':('tools/verify_robustness.py','def bootstrap'),
 'backtest':('tools/verify_robustness.py','for train_end, end in'),
 'delta':('tools/run_loss_comparison.py','delta=float(round'),
 'baseline':('src/baselines.py','def baseline_predictions'),
 'test':('tests/test_setup.py','def test_alignment_common_dates'),
 'futuretest':('tests/test_robustness.py','def test_future_demand'),
 'seedmean':('tools/analyze_ensemble_seeds.py','def main'),
 'initial':('configs/initial.json','"seed"'),
}
refs={}
for key,(file,needle) in anchors.items():
 lines=(ROOT/file).read_text(encoding='utf8').splitlines()
 matches=[i+1 for i,line in enumerate(lines) if needle in line]
 assert len(matches)==1,(file,needle,matches)
 refs[key]=dict(file=file,line=matches[0],url=BASE+file+'#L'+str(matches[0]))

# Six questions per page: short oral answer, follow-up explanation, verified anchor.
DATA=r'''
01 프로젝트·최종 결론
무엇을 예측한 프로젝트인가요?||종합운동장역 2호선의 다음 날 06~24시, 18개 시간대의 승차·하차 인원 총36개를 예측했습니다.||하루 총합이나 승강장 동시 체류 인원, 열차 혼잡도를 예측한 것은 아닙니다. 한 표본은 하루이고 출력은36차원입니다.||window
최종 모델과 결과를 한 문장으로 말해보세요.||시드42 RF3일과 LSTM14일의 예측을50:50으로 결합했고, 하반기178일 MAE241.04명으로 RF246.98명보다2.41% 낮았습니다.||최종 평가 전에 구성과 모델 파일을 고정했습니다. 고수요·피크와 RMSE는 악화했으므로 모든 상황에서 우수하다고 말하지 않습니다.||final
왜 이 역과 야구를 대상으로 했나요?||야구 일정과 시간대별 이동 수요의 관계를 예측 문제로 확인하기 위해 범위를 종합운동장역2호선으로 정했습니다.||처음부터 야구가 수요 증가의 유일한 원인이라고 가정하지 않았고, 다른 행사나 통근 수요도 실제 인원에 포함될 수 있습니다.||filter
신경망 수업인데 RF를 사용해도 의미가 있나요?||MLP·LSTM·1D CNN을 실제로 구축·비교하고, RF를 강한 비교 기준으로 사용했습니다. 최종 결합에도 LSTM이 포함됩니다.||신경망을 무조건 채택하지 않고 데이터와 평가 결과에 따라 선택한 과정, 실패한 튜닝의 이유를 설명하는 것이 핵심입니다.||rf
이 모델은 실제 현장에 바로 배포할 수 있나요?||아직 실험 단계입니다. 전날 수요 자료와 당시 공개 일정의 확보 가능성을 확인하고 급증 대응을 추가 검증해야 합니다.||인력 배치나 안전 개선 효과는 실증하지 않았습니다. 예측 모델 성능과 운영 성과를 구분합니다.||final
241명 오차가 크면 모델에 의미가 있나요?||비교 기준과 수요 수준을 함께 봐야 합니다. 하반기 RF보다 평균5.94명 줄었지만 큰 급증에서의 오차는 여전히 큽니다.||상반기의 단순 기준은 전주379.43명·요일시간 평균450.74명이었습니다. 이 수치를 하반기241.04와 직접 빼서 개선율을 계산하면 안 됩니다.||metric
02 데이터·경기 정보
기간과 표본 수는 어떻게 되나요?||2024~2025년731일×18시간의 역별 행을 점검했고, 공통 과거 입력을 고려한 학습 목표는352일, 검증181일, 최종178일입니다.||학습 표본352일을18배 또는36배 해서 독립된 학습 날짜 수라고 설명하지 않습니다. 하루의 시간대와 승하차는 서로 연관돼 있습니다.||filter
352일과178일이 되는 이유는요?||2024년366일 중 첫14일을 공통 입력 준비로 빼352일이고, 하반기184일 중 사전 탐색한6일을 빼178일입니다.||제외일은9/25·26·27·28·30,10/1입니다. 최종 점수를 본 뒤 나쁜 날짜를 골라 뺀 것이 아닙니다.||split
경기 기록이 없으면 비경기일인가요?||아닙니다. 수집 목록에 기록이 없다는 뜻으로 미확인 상태를 유지했습니다.||has_kbo_record는 실제 개최 여부의 확정값이 아닙니다. 수집 누락과 실제 비경기일을 완전히 구분할 수 없다는 한계가 있습니다.||context
취소 정보나 gamecenter_status를 입력했나요?||note와 gamecenter_status는 모델 입력에서 제외했습니다. note는 사후 상태별 오차 분석에만 사용합니다.||gamecenter_status는 다른 경기의 취소 영향이 섞일 수 있다는 조언이 있었습니다. 수집 기록 수에는 취소 기록이 남을 수 있어 실제 개최 건수와 다릅니다.||context
팀·경기 시간·더블헤더는 어떻게 표현했나요?||홈·원정팀을 경기1·2별 원핫으로, 예정 시작 시각을 자정부터의 분과 존재 표시로 입력했습니다. 최대2건을 처리합니다.||예정 시각 순서의1·2이지 공식 경기 번호가 아닙니다. 신경망의 분 값은1440으로 나누며, 없는 시각은0과 존재표시0으로 구분합니다.||context
공휴일·인기도·다른 행사·내외선은요?||공휴일은 입력했고 별도 인기도 점수나 공연·농구 자료는 넣지 않았습니다. 현재 출력에는 내선·외선 구분이 없습니다.||역별 승하차를 예측하며 방향별 인원을 추정한 모델이 아닙니다. 원자료 집계 정의와 방향 구분 가능성은 구분해 답하고, 확인되지 않은 방향별 수치를 만들지 않습니다.||context
03 입력·전처리·누수
3일·7일·14일은 정확히 무엇인가요?||예측일 이전의 연속된3·7·14일에서 각18시간의 승하차 기록을 사용하는 입력 창입니다.||3일은54시점,14일은252시점이고 각 시점에 승차·하차2값이 있습니다. 3일 전·7일 전·14일 전 세 값만 쓰는 것이 아닙니다.||window
당일 정답이 입력에 들어간 것 아닌가요?||입력은 daily[i-window:i], 정답은 daily[i]이므로 예측일의 실제 인원은 과거 입력에 포함하지 않습니다.||배열 슬라이스 끝 i는 제외됩니다. 제공된 lag컬럼을 그대로 쓰지 않고 정렬한 실제 인원 배열에서 과거 창을 직접 만듭니다.||window
평가 기간의 실제 인원을 다음 날 입력해도 되나요?||전날 실제 기록을 확보한 뒤 하루 앞을 예측한다는 조건에서는 가능합니다. 실제 공개 지연은 별도 한계입니다.||하반기 전체를6개월 전에 예측한 것이 아니며, 평가 기간의 인원으로 모델 가중치를 재학습하지 않았습니다.||window
왜 표준화했으며 어디까지 적용했나요?||신경망 과거 인원은 학습 자료의 승차·하차별 평균과 표준편차로 표준화했습니다. 목표 인원은 원래 단위를 유지했습니다.||평균·표준편차는2024자료에서만 맞추고 검증·평가에 재사용합니다. RF의 수치 입력은 원 단위를 유지합니다.||pre
팀·요일·월을 왜 원핫으로 했나요?||범주 번호에 인위적인 크기 순서를 부여하지 않기 위해서입니다. 처음 본 팀은 별도 unseen 범주로 처리합니다.||원핫은 유사도를 자동으로 나타내지 않으며 월의 순환성도 직접 표현하지 않습니다. 공휴일은 요일과 별개의0/1 입력입니다.||context
결측값을 모두0으로 채웠나요?||아닙니다. 인원값의 결측·음수·무한값은 오류로 처리하고, 경기 시각의 부재만0과 존재표시로 표현합니다.||수집 누락을 실제0명이나 확정 비경기일로 바꾸지 않았습니다. 전체 날짜×시간 격자와 중복·누락도 점검합니다.||filter
04 네 모델과 입력 구조
왜 RF·MLP·LSTM·CNN 네 가지인가요?||표형 비선형 기준, 기본 신경망, 시간 순서 학습, 시간대 국소 패턴이라는 서로 다른 가정을 비교하려고 선정했습니다.||한 모델을 먼저 정답으로 놓기보다 같은 목표와 날짜에서 비교했습니다. 모든 가능한 알고리즘을 탐색한 것은 아닙니다.||inputs
MLP는 무엇을 입력받고 몇 층인가요?||과거 기록과 예측일 정보를 펼쳐 받아, 기준 구조는 Dense64→Dense32→출력36입니다.||은닉 Dense2층과 출력층1개입니다. 과거 순서는 벡터의 위치에 담기지만 순환 구조로 처리하지 않습니다.||mlp
우리 CNN은 어떤 구조인가요?||각 날짜의18시간×2채널에 같은1D 합성곱을 적용하고 펼친 뒤 부가 정보와 결합해36개 값을 출력합니다.||TimeDistributed로 날짜별 Conv1D 가중치를 공유합니다. 밤사이 빈 구간을 넘어 합성곱하지 않고 풀링 대신 Flatten으로 위치를 보존했습니다.||cnn
시간대를 입력 컬럼으로 따로 넣나요?||현재 하루 전체36출력 모델에서는 과거 배열과 출력의 고정된 위치가 시간대를 구분합니다.||출력은06시 승차·하차,07시 승차·하차 순서입니다. 각 행을 독립 시간대 표본으로 학습하는 방식과 다릅니다.||window
RF와 LSTM의 입력 모양은 무엇인가요?||최종 기준 RF는 과거3일108값+부가정보51값=159차원, LSTM은252×2 과거 배열과51차원 부가정보를 따로 받습니다.||51은 저장된 학습 팀 어휘를 포함한 최종 입력 기준이며, 다른 학습 기간에서는 팀 어휘에 따라 달라질 수 있습니다.||inputs
입력 기간이 모델마다 달라도 공정한가요?||초기에 모든 모델에3·7·14일을 비교했고, 같은 평가 날짜에서 모델별로 유리한 기간을 골랐습니다.||모델 구조만의 효과를 동일 입력 길이에서 분리한 최종 비교는 아닙니다. 실용적 후보 선택과 순수 구조 비교를 구분합니다.||split
05 RF 상세
RF는 어떻게 예측하나요?||여러 결정트리가 입력을 조건으로 분기해 잎에서 인원을 예측하고, 트리들의 예측을 평균합니다.||최종 설정은200나무,최대깊이10,최소잎표본3입니다. 신경망처럼 역전파와 에포크로 학습하지 않습니다.||rf
나무200·깊이10·잎3은 어떤 의미인가요?||나무 수는 평균에 참여하는 트리 수, 깊이는 분기의 최대 단계, 잎3은 잎에 필요한 최소 학습 표본 수입니다.||이 프로젝트에서 표본 단위는 하루입니다. 깊이10은 정확히10층까지 모든 가지를 만든다는 뜻이 아니고, 잎3은3명이라는 뜻도 아닙니다.||rf
RF도 랜덤한가요?||네. bootstrap=True로 학습 날짜 표본을 복원 추출하며 random_state가 그 난수 과정 등을 제어합니다.||현재 max_features=1.0이라 매 분할에서 전체 특성을 후보로 봅니다. 무조건 일부 특성만 고르는 RF라고 설명하면 우리 설정과 다릅니다.||rf
RF도 MAE로 학습했나요?||RF의 내부 분할 기준은 squared_error이고, 최종 모델 비교 지표가 MAE입니다.||학습 기준과 평가 지표는 다를 수 있습니다. LSTM의 손실 MAE와 RF의 분할 기준을 동일한 함수라고 설명하지 않습니다.||rf
RF가 신경망보다 잘한 이유를 증명했나요?||이번 자료와 탐색 조건에서 RF 성능이 좋았다는 사실은 확인했지만, 원인을 하나로 증명한 것은 아닙니다.||학습 날짜 수가 적고 표형 부가정보가 있는 점 등이 가능한 설명입니다. 신경망은 일반적으로 불필요하다는 결론은 아닙니다.||baseline
시간대별 RF18개를 쓰면 좋아지지 않았나요?||상반기 MAE304.78명으로 기존 RF255.87명보다19.11% 악화했습니다.||각 모델200나무여서 총나무도200→3600으로 늘었습니다. 출력 분리와 전체 용량 증가가 함께 바뀐 비교이고, 모든 시간대별 모델이 나쁘다는 뜻은 아닙니다.||inputs
06 LSTM 상세
LSTM은 CNN인가요? 왜 썼나요?||LSTM은 순환 신경망 계열이며, 과거 시간 순서의 정보를 상태에 반영하기 위해 사용했습니다. CNN과 다른 구조입니다.||현재는 마지막 은닉 출력에 예측일 달력·경기 정보를 결합합니다. 모든 시점에 부가정보를 반복 넣는 구조가 아닙니다.||lstm
LSTM1층인데 전체 신경망은 몇 층인가요?||LSTM층1개, Dense 은닉층1개, Dense 출력층1개가 있습니다. 학습 가중치를 가진 주요 층은3개입니다.||입력층·Concatenate까지 세는 방식에 따라 전체 레이어 수 표현이 달라져, 발표에서는 LSTM1층·Dense32·출력36으로 말합니다.||lstm
32유닛은32일 또는32층인가요?||아닙니다. 한 시점에서 표현하는 은닉 상태의 차원입니다. 입력은14일이고 LSTM층 수는1개입니다.||유닛을 늘리면 표현 용량과 파라미터·계산량이 늘지만 성능 개선을 보장하지 않습니다. 최종 신경망 파라미터는8356개입니다.||lstm
활성화 함수가 왜 여러 개인가요?||LSTM 내부는 정보 후보·상태 표현에tanh, 게이트에sigmoid를 쓰고, 뒤 Dense는ReLU, 출력은linear입니다.||게이트는0~1 비율로 통과량을 조절합니다. 활성화 함수 종류 수와 층 수는 같은 개념이 아닙니다.||lstm
LSTM 게이트와 상태는 무엇인가요?||입력·망각·출력 게이트로 새 정보 반영, 기존 기억 유지, 외부로 내보낼 정보를 조절합니다.||셀 상태와 은닉 상태가 있고, 이 구조는 긴 의존성 학습을 돕지만 이번 데이터의 실제 장기 패턴을 잘 학습했다는 별도 증명은 아닙니다.||lstm
밤사이와 날짜 사이 상태를 어떻게 처리하나요?||18시간 기록을 날짜 순으로 연결하므로 LSTM에서23시 다음은 다음 날06시 기록입니다. 00~06시 값을 만들어 넣지 않습니다.||모든 시점 간 실제 간격이 같지는 않다는 표현 한계가 있습니다. stateful=False라 서로 다른 하루 표본 사이의 상태를 이어 보존하지 않습니다.||lstm
07 시드 핵심
시드가 무엇인가요?||의사난수 생성의 시작 상태를 정하는 값입니다. 같은 조건에서 난수에 따른 실험 변동을 재현·비교하는 데 사용합니다.||날짜를 바꾸거나 성능을 직접 높이는 숫자가 아닙니다.42가 다른 정수보다 본질적으로 좋은 값이라는 근거는 없습니다.||seed
우리 시드 목록은 어떻게 정했나요?||기존42에 결과 확인 전 뽑은907394·892611·659988·622763을 더해5개로 비교했습니다.||DEC-030과 설정에는 SystemRandom으로 중복 없이 추출했다고 기록돼 있습니다. 학습할 때마다 다시 추첨하지 않고 저장된 목록을 사용합니다.||seedlist
후속 실험은 왜3시드이고 최종은42인가요?||후속은 기존 목록의 첫3개42·907394·892611로 계산 비용을 제한했고, 최종은 평가 전에 기존42 한 쌍으로 고정했습니다.||가장 점수가 좋은 시드를 찾아 최종으로 고른 것이 아닙니다. 세 시드만으로 변동 전체를 충분히 설명한다고 주장하지 않습니다.||three
시드는 코드 어디에서 적용되나요?||RF는 RandomForestRegressor의random_state, 신경망은 keras.utils.set_random_seed에 config의seed를 전달합니다.||신경망 유틸리티는 Python·NumPy·백엔드 난수 시드를 설정합니다. 별도로 만든 default_rng는 명시적 시드가 필요하며 부트스트랩은42를 따로 전달합니다.||seed
시간은 일정한데 시드를 바꾸는 이유가 있나요?||시간축은 그대로이고, 모델이 학습을 시작하거나 표본을 고르는 무작위 과정만 달라집니다.||같은 시험 문제로 다른 초기 조건의 학습을 반복해 우연히 좋은 한 번의 결과인지 보는 것입니다. 데이터의 시간순 분할은 바꾸지 않습니다.||seedrun
shuffle=True면 시간 순서를 섞어 누수 아닌가요?||학습용 하루 표본의 배치 순서를 섞는 것이고, 각 표본 안의14일×18시간 순서는 유지됩니다.||train/validation/test 날짜를 섞지 않습니다. stateful=False인 창 기반 모델이며, 순서를 유지해야 하는 stateful 연속 학습과 구분합니다.||fit
08 시드·재현성 꼬리질문
같은 시드면 언제나 똑같은가요?||동일 입력·코드·소프트웨어·하드웨어 환경과 결정적 연산 등의 조건이 필요합니다. 시드 하나로 모든 환경의 완전 일치를 보장하지 않습니다.||우리 코드는 enable_op_determinism과float32를 설정하고 패키지·자료 해시, 저장 모델 복원 예측도 확인합니다.||seed
CPU와GPU에서 같은42인데 왜 점수가 달랐나요?||연산 경로와 OS·TensorFlow 등 환경이 함께 달랐기 때문일 수 있습니다. GPU 자체가 정확도를 개선했다고 단정하지 않았습니다.||같은GPU에서 Dropout0 기준을 다시 실행해 변경 조건과 비교했습니다. GPU의 주된 기대 효과는 계산 속도입니다.||seed
시드마다 다른 날짜로 검증하나요?||아닙니다. 같은181일을 그대로 사용하고 학습 난수만 달리합니다.||그래서3시드×181일을543개의 독립된 검증 날짜라고 말하지 않습니다. 시드 반복은 시간순 교차검증과 다릅니다.||seedmean
시드 점수 평균과 예측 평균은 무엇이 다른가요?||점수 평균은 각 모델의MAE를 평균하고, 예측 평균은 같은 관측값의 예측들을 먼저 평균한 뒤MAE를 계산합니다.||세 시드 결합의 점수 평균은250.60, 여섯 모델 예측을 합친 구성의MAE는250.16입니다. 절대값 연산 때문에 일반적으로 같지 않습니다.||seedmean
표준편차가 작으니 통계적으로 확실한가요?||아닙니다. 세 시드 점수의SD는 학습 난수 변동을 보여주며 기간별 일반화나95% 신뢰구간을 의미하지 않습니다.||결합은250.60±0.55였지만 날짜 블록 분석 구간은0을 포함하고 후속3기간 중2기간은RF가 더 좋았습니다.||boot
왜 다섯 시드 중 최고만 고르지 않았나요?||좋게 나온 난수만 고르면 선택 편향이 생길 수 있어 평균·변동·개선 방향을 함께 확인했습니다.||원래42도 초기 탐색에 사용됐다는 한계가 있습니다. 다른 시드 확인이 검증 데이터 반복 사용의 편향을 없애지는 않습니다.||seedlist
09 학습·튜닝
에포크·배치·학습률·옵티마이저는 무엇인가요?||에포크는 학습 자료를한 번 사용하는 주기, 배치는 한 번의 갱신에 쓰는 표본 묶음, 학습률은 갱신 크기, 옵티마이저는 갱신 규칙입니다.||최종은 최대2000회·배치8·Adam0.003입니다.352일/8=44회 갱신이 한 에포크에 일어나며 배치16이면22회입니다.||fit
왜2000회를 전부 학습하지 않았나요?||최대 횟수는 상한이고 검증MAE가50회 연속 개선되지 않으면 조기 종료합니다. 최선 가중치를 복원합니다.||최종 LSTM은1710회가 최선,1760회 종료입니다. min_delta0이며 엄격히 작아져야 개선으로 봅니다.||stop
최선 모델은 어디에서 저장하고 복원하나요?||매 에포크 검증 뒤 개선 시 best.weights.h5를 저장하고 학습 종료 후 load_weights로 복원해 model.keras를 저장합니다.||마지막 에포크 점수를 최선 모델 점수로 쓰지 않습니다. 저장된 모델의 옵티마이저 상태를 이용한 이어 학습은 별도로 검증하지 않았습니다.||checkpoint
가중치는 직접 정했나요? Adam의 값은요?||학습 가중치는 역전파와Adam으로 자동 갱신합니다. 사람이 정한 것은 구조·학습률 등의 하이퍼파라미터입니다.||Adam은lr0.003,beta1=0.9,beta2=0.999,epsilon1e-7,amsgrad=False,weight_decay=None입니다. 모델 결합 비율0.5는 별도로 고정한 값입니다.||optimizer
왜층 확대·배치·RMSprop 등을 시도했나요?||용량 부족과 최적화 문제를 구분하려고 설정을 비교했습니다.3시드에서batch8은270.46으로batch16의273.85보다 개선됐습니다.||3층+batch8은271.78로1층+batch8보다 악화했습니다. 학습률 감소와RMSprop도 이번 범위에서 이득이 없었고 모든 조합의 전수 검색은 아닙니다.||three
Dropout0.1/0.2는 왜 썼고 최종에서는 왜 뺐나요?||은닉 표현을 일부 무작위로 끊는 비교적 약한 규제로 시험했습니다. LSTM은0에서269.26,0.1에서280.09,0.2에서283.34로 악화했습니다.||마지막Dense 뒤에 적용했고 LSTM 내부dropout/recurrent_dropout은0입니다. 학습 시 유지 출력을1/(1-rate)로 보정하고 추론에서는 꺼집니다. 출력값을 평균내는 연산이 아닙니다.||dropout
10 손실·평가 지표
MAE와RMSE는 무엇이고 왜둘 다 보나요?||MAE는절대오차의 평균,RMSE는제곱오차 평균의 제곱근입니다. RMSE는 큰 오차에 더 민감합니다.||같은 인원 단위지만 의미가 다릅니다. 전체MAE 개선과RMSE 악화는 충분히 동시에 나타날 수 있습니다.||metric
MAE241명은매번241명 틀린다는 뜻인가요?||아닙니다.178일×18시간×승하차2=6408개 절대오차의 평균입니다. 작은 오차와 큰 오차가 섞여 있습니다.||일총량 오차나 최대오차,정확도 백분율이 아닙니다. 예측이 실제보다 큰지 작은지도MAE만으로는 알 수 없습니다.||metric
RF도MAE·MSE·Huber를 모두 비교했나요?||손실 비교는LSTM에 했습니다. seed42에서MAE269.26,Huber288.76,MSE346.58이었습니다.||Huber delta800은학습 기간 전주 기준 오차90백분위784명을100명 단위로 반올림했습니다. 손실마다 최적 학습률까지 탐색한 비교는 아닙니다.||delta
왜인원을로그 변환하지 않았나요? 0명 없어서인가요?||0명 여부와로그 변환 필요성은 별개입니다. 원래 인원 단위의절대오차를 우선해 목표값을 그대로 유지했습니다.||로그 변환은 큰 값의 영향과오차의 의미를 바꿀 수 있습니다. 이번에 목표로그 변환의 효과를 실험했다고 주장하지 않습니다.||pre
음수 예측은왜0으로 바꾸나요?||인원은음수가 될 수 없어평가·결합 전에0으로 보정합니다. 반올림은 하지 않습니다.||출력층은linear이므로 음수가 가능하고 학습 손실은 원출력에서 계산됩니다. 조기 종료는보정 후 검증MAE를 사용하므로 둘을 구분합니다.||metric
고수요·피크의정의는 무엇인가요?||고수요 임계값은상반기에서정한 승차1049.3·하차1425.6명이며,피크는날짜별·방향별 실제 최대인원 시점입니다.||하반기에서임계값을 다시맞추지 않았습니다. 실제피크 시점MAE는예측 최대값과실제 최대값의차이와 다를 수 있고,안전기준이 아닙니다.||peak
11 결합·최종 평가
LSTM이더 나쁜데왜RF와결합하나요?||평균 성능이 더 나쁜 모델도 다른 관측값에서RF의오차를 보완할 수 있습니다. 상반기에서실제로결합MAE가낮아졌습니다.||모든날에보완하지는않습니다.125일개선·56일악화였고 극단사례와고수요 오차를별도로확인했습니다.||combine
50:50을어떻게학습했나요? 스태킹인가요?||결합 비율을학습한 것이 아니라개별모델의보정된 예측을동일비중으로평균했습니다.스태킹 메타모델은없습니다.||최종 평가전에50:50으로고정했습니다. 다양한비율을탐색해최적비율을찾았다는뜻은아닙니다.||combine
6모델평균이더좋은데왜최종으로안썼나요?||상반기250.16으로한쌍250.55보다0.39명좋았지만 모델수2→6과작은추가이득을고려해한쌍을선택했습니다.||검증최저수치만선택한것이아니라단순성을함께고려한결정이며,하반기결과를본뒤바꾼선택이아닙니다.||final
최종평가는어떻게고정하고실행했나요?||설정파일에모델·전처리·설정의SHA256과기간·비율을기록하고,평가코드에서해시를확인한뒤저장모델로추론했습니다.||최종코드에새fit호출은없습니다. 학습/검증자료로전처리를다시맞추지않고기존2024학습전처리를재사용했습니다.||freeze
최종결과가얼마나좋아졌나요?||하반기전체MAE246.98→241.04,승차278.41→269.00,하차215.54→213.07로개선됐습니다.||RMSE는승차857.46→880.37,하차526.40→548.92로악화했고 고수요·피크도악화했습니다. 개선과한계를함께보고합니다.||metric
하반기가상반기보다점수가좋으니학습이더됐나요?||아닙니다. 같은고정모델이고재학습하지않았습니다. 두기간의수요분포·계절·경기구성이달라직접튜닝효과로해석할수없습니다.||최종평가에서RF대비개선율은같은하반기의두모델을비교한2.41%입니다. 상반기점수와빼서계산하지않습니다.||final
12 검증 한계·압박 질문
부트스트랩 결과를쉽게설명해보세요.||연속날짜묶음을반복추출해RF대비개선폭의변동을봤습니다.7일묶음95%구간은-5.29~14.89명으로0을포함했습니다.||3·7·14일블록으로10000회시드42분석했습니다. 양수재표집비율은진짜우위일확률이나p값이아니고,반복선택편향도보정하지못합니다.||boot
시간순추가검증은최종평가와무엇이다른가요?||2024년내부의1~6월→7~8월,1~8월→9~10월,1~10월→11~12월세구간을새로학습해검증했습니다.||학습끝한달에서에포크를고른뒤전체학습기간재학습합니다.합계결합264.75/RF270.69이나결합우위1/3구간이고,완전히새독립자료는아닙니다.||backtest
마지막구간LSTM9회종료면실험이잘못된것아닌가요?||최선9회·종료59회로patience50규칙대로진행됐습니다.내부10월검증의에포크선택에민감했다는한계입니다.||재학습은선택된9회로했고,외부11~12월점수를보고횟수를추가하지않았습니다. 비시즌에LSTM이항상열등하다는결론은아닙니다.||backtest
과적합이나데이터누수가전혀없다고보장하나요?||보장하지않습니다. 입력시점·전처리·정렬검사를통과했지만 반복검증선택편향과일정의사전가용성미확인은남습니다.||학습·검증곡선과모델복원을확인했습니다. Dropout으로격차가줄어도성능은악화할수있어격차만으로판단하지않았습니다.||futuretest
AI가코드를다짠것아닌가요? 팀이한일은무엇인가요?||AI를코드작성·실행·정리에활용했습니다. 발표에서는실제팀이참여한설정결정·자료확인·결과해석과검토범위를구체적으로설명해야합니다.||원인분석·실험선택·실패해석을자기말로설명하고,직접작성하지않은코드를직접작성했다고말하지않습니다. 각팀원의기여는실제한일만답합니다.||test
더개선하려면무엇이필요하고코드는어디부터보나요?||사전가용성이확인된행사정보,공개지연검증,급증대응평가와새미사용기간이필요합니다. 코드는dataset→models→experiment→evaluation→evaluate_final순서로봅니다.||이번발표에서는새학습없이현재결과와한계를정리합니다.이후하반기를보고수정하면같은하반기를독립최종평가라고다시부를수없습니다.||final
'''

sections=[]
for raw in DATA.strip().splitlines():
 if '||' not in raw: sections.append((raw,[])); continue
 row=raw.split('||');assert len(row)==4 and row[3] in refs
 sections[-1][1].append(row)
assert len(sections)==12 and all(len(rows)==6 for _,rows in sections)
pdfmetrics.registerFont(TTFont('Malgun','C:/Windows/Fonts/malgun.ttf'))
pdfmetrics.registerFont(TTFont('MalgunB','C:/Windows/Fonts/malgunbd.ttf'))
styles={
 'title':ParagraphStyle('title',fontName='MalgunB',fontSize=18,leading=24,spaceAfter=12,textColor=colors.HexColor('#14364d')),
 'q':ParagraphStyle('q',fontName='MalgunB',fontSize=10.2,leading=15,spaceAfter=5,textColor=colors.HexColor('#126a78')),
 'a':ParagraphStyle('a',fontName='Malgun',fontSize=9,leading=13.5,spaceAfter=4,wordWrap='CJK'),
 'detail':ParagraphStyle('detail',fontName='Malgun',fontSize=8.5,leading=12.5,spaceAfter=4,wordWrap='CJK',textColor=colors.HexColor('#45525d')),
 'ref':ParagraphStyle('ref',fontName='Malgun',fontSize=7.5,leading=10,spaceAfter=11,wordWrap='CJK',textColor=colors.HexColor('#5a6a75'))}
def para(text,style='a'):return Paragraph(escape(text).replace('\n','<br/>'),styles[style])
def refpara(key):
 r=refs[key];return Paragraph(f'코드: <a href="{r["url"]}" color="#1565a0">{r["file"]}:{r["line"]}</a>',styles['ref'])
story=[];txt=[]
story += [para('발표 예상 질문 · 답변 · 코드 안내','title'),para('2026.11.16 | 72문항 | 코드 기준 '+SHA[:7]),Spacer(1,14)]
intro=['모든 질문을 예측할 수는 없지만 핵심 개념·수치·구현·한계와 압박 질문까지 폭넓게 정리했다. 각 문항의 첫 답변은20~30초 답변용, 추가 설명은 꼬리질문용이다.',
 '최종 결과: seed42 RF3일 + LSTM14일의50:50. 하반기178일 MAE241.04명, RF246.98명 대비2.41% 개선. 고수요·피크·RMSE는 악화.',
 '최종 LSTM: LSTM32유닛1층 → 부가정보 결합 → Dense32(ReLU) → Dense36(linear). MAE,Adam0.003,batch8,max2000,patience50,Dropout0.',
 '최종 RF: 나무200,max_depth10,min_samples_leaf3,max_features1.0,bootstrapTrue,criterion squared_error,n_jobs1,seed42.',
 '먼저 연습할 문항: Q02·06(결론/오차), Q08·14·15(날짜/누수), Q32·34(구조/활성화), Q37~48(시드), Q50(조기 종료), Q56(지표), Q62·64·65(결합/최종), Q70·71(한계/AI 활용).',
 '코드 링크는 아래 기준 커밋의 GitHub 줄 번호로 연결된다. 저장소 접근 권한이 없으면 함께 제공한 code_snapshot 폴더에서 같은 상대경로를 연다. 줄 번호는 이 버전 기준이다.',
 '주의: configs/initial.json은 첫 실험 값이며 최종값 전체를 뜻하지 않는다. 최종 선택과파일 해시는 configs/final_evaluation.json, 실제 학습값은 거기에 지정된 run/config.json이다. ZIP에 이 두 실행 설정도 넣었다.',
 '모르는 질문에는 미검증 범위를 명확히 답한다. 정확도%·인과 효과·안전 개선·모든 기간 우위·완전한 누수 부재를 입증했다고 말하지 않는다.']
for t in intro:story.extend([para(t),Spacer(1,10)])
txt+=['발표 예상 질문·답변·코드 안내','2026-11-16 / 기준 '+SHA,'']+intro+['']
number=0
for title,rows in sections:
 story.extend([PageBreak(),para(title,'title')]);txt.extend(['\n'+title,''])
 for q,a,d,key in rows:
  number+=1;r=refs[key]
  block=[para(f'Q{number:02}. {q}','q'),para('답변: '+a),para('추가 설명: '+d,'detail'),refpara(key)]
  story.append(KeepTogether(block));txt.extend([f'Q{number:02}. {q}','답변: '+a,'추가 설명: '+d,f'코드: {r["file"]}:{r["line"]}',r['url'],''])
story.extend([PageBreak(),para('코드 현장 안내 · 공식 문서','title')]);txt+=['\n코드 현장 안내','']
for label,key in [('데이터 필터·누락 검사','filter'),('표준화·팀 어휘','pre'),('경기·달력 입력','context'),('과거창/당일 정답','window'),('날짜 분할','split'),('RF 생성·random_state','rf'),('신경망 난수·결정적 연산','seed'),('LSTM 구조·활성화','lstm'),('Dropout','dropout'),('옵티마이저·손실','optimizer'),('학습·shuffle·배치','fit'),('최선 가중치 저장','checkpoint'),('조기 종료 판정','stop'),('MAE/RMSE·음수 보정','metric'),('시드 목록','seedlist'),('시드별 실행 설정','seedrun'),('최종 구성 고정','final'),('50:50 산술 결합','combine'),('누수 회귀 검사','futuretest')]:
 r=refs[key];story.append(Paragraph(f'{label}: <a href="{r["url"]}" color="#1565a0">{r["file"]}:{r["line"]}</a>',styles['detail']));txt.append(f'{label}: {r["file"]}:{r["line"]}\n{r["url"]}')
official=[('Keras 시드 설정','https://www.tensorflow.org/api_docs/python/tf/keras/utils/set_random_seed'),('TensorFlow 결정적 연산의 조건','https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism'),('RandomForestRegressor','https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html')]
story.append(Spacer(1,12))
for title,url in official:
 story.append(Paragraph(f'<a href="{url}" color="#1565a0">공식 문서: {title}</a>',styles['detail']));txt+=['공식 문서: '+title,url]
story.append(para('공식 문서는 API 의미를 확인하기 위한 참고다. 실제 패키지 버전은 저장된 실험 환경/lock 파일이 기준이며 최신 웹 문서의 기본값을 실험값으로 대체하지 않는다.','detail'))
def footer(c,doc):
 c.setFont('Malgun',8);c.setFillColor(colors.HexColor('#677883'));c.drawString(48,28,'인공지능공학 3팀 | 발표 Q&A | 2026.11.16');c.drawRightString(547,28,str(doc.page))
out=ROOT/'output/pdf';out.mkdir(parents=True,exist_ok=True)
pdf=out/'발표_예상질문72_답변_코드안내_2026-11-16.pdf'
SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=40,bottomMargin=50,title='발표 예상질문 72문항과 코드 안내',author='인공지능공학 3팀').build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(pdf);assert len(reader.pages)==14, f'Unexpected page overflow: {len(reader.pages)}'
textpath=ROOT/'reports/발표_예상질문72_답변_코드안내_2026-11-16.txt';textpath.write_text('\n'.join(txt),encoding='utf8')
bundle=ROOT/'outputs/presentation-qa-2026-11-16';bundle.mkdir(exist_ok=True)
files={r['file'] for r in refs.values()}
files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'reports/experiments').glob('*.md'))
files.update(['outputs/first-run-2026-11-03/config.json','outputs/loss-comparison-2026-11-11/mae/config.json','configs/learning_tuning.json','requirements-gpu-wsl-lock.txt'])
manifest={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sorted(files)}
manifest.update(code_commit=SHA,questions=number)
with zipfile.ZipFile(bundle/'발표질문_답변_코드묶음_2026-11-16.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.write(pdf,pdf.name);z.write(textpath,textpath.name)
 for name in sorted(files):z.write(ROOT/name,'code_snapshot/'+name)
 z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
 z.writestr('읽어주세요.txt','PDF는14쪽이며72문항입니다. txt는검색·수정용입니다. code_snapshot은참고용부분코드로완전한실행환경이아닙니다. 실제학습설정2개는outputs하위에포함되어있습니다. 현재실험결과를변경하지않았습니다.')
print('Questions:',number,'Pages:',len(reader.pages),'Code anchors:',len(refs))
