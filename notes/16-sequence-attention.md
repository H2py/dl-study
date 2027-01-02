# Course5 - Week3 — Sequence model & Attention mechanism

## 한 문장 요약
Seq2Seq를 통해, RNN의 many-to-many model의 이해를 높이고, attention mechanism에 대해 공부한다.

## 배우지 않은 사람에게 설명한다면
### 1. Sequence to Sequence
Seq2Seq는 RNN의 many to many를 차용한 방법으로, 주로 언어 번역 시, 채택하는 아키텍쳐이다.

언어 번역 시, 문장 내 전체 맥락을 고려하지 않고 문장을 번역하면 오번역이 될 가능성이 있기 때문에 전체 입력을 시퀀스로 받고 이를 토대로 번역을 하는 구조를 채택한다.

가장 쉬운 접근법으로 greedy search 알고리즘을 채택하여, 현재 타임스탬프에서 가장 최적의 확률을 가지는 단어를 선택한다. 이 경우 각 타임스탬프마다 좋은 번역이 될 수 있어도 여러 가능성을 열어두지 않았기에 번역이 획일화 되거나, 되려 전체 번역된 문장은 낮은 확률을 가질 수 있다.

따라서 대안으로 사용되는 것이 Beam Search 알고리즘이며 이는 각 time stamp 마다 상위 n개의 후보를 메모리에 저장하며 다음 단어를 생성한다.

후보의 개수 n이 커지면 전체 연산량은 증가하지만 알고리즘의 정확도나 다양성은 증가할 수 있으며, 반면 후보 개수 n이 작은 경우 전체 연산량이 감소할 수 있다.

추가로, 해당 알고리즘을 사용하여 만든 번역본을 y_hat, 인간의 번역본을 y_star라고 지칭할 때 알고리즘 실행 후 인간 번역본의 문장 확률이 알고리즘 후 도출된 문장 확률보다 높다면 알고리즘을 변형하는 시도를 할 수 있으며, y_hat이 y_star보다 높은 경우 네트워크를 바꾸어 현재 오류를 변경할 수 있다.

### 2. Attention mechanism
seq2seq의 가장 치명적인 단점은 문장의 끝 단어를 번역하기 위해 앞의 전체 문장을 알아야하며, 문장이 길어질수록 전달되는 정보가 희석된다는 점이다.

따라서 기존처럼 인코더의 마지막 hidden state 하나에만 전체 문장 정보를 압축해 전달하는 대신, 인코더의 모든 시점의 hidden state를 저장해 두고 디코더가 필요할 때마다 참조할 수 있도록 만든다.

decoder의 매 timestamp 마다, hidden state가 갱신되며 이 hidden state는 neural network + softmax를 통해 encoder의 각 단어 입력에 얼마나 집중해야하는지 계산하는 데에 사용된다. 이들의 가중치와 각 hidden state 벡터를 내적하여 context vector를 만들어 deocder 생성 시 참조한다.

## 아직 모르겠는 것



