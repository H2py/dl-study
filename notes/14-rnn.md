# Course5 - Week1 — Recurrent Neural Network

## 한 문장 요약
시계열 데이터를 처리하는 방법인 RNN, RSTM, GRU에 대해서 학습한다.
## 배우지 않은 사람에게 설명한다면
### 1. What is the RNN
RNN(Recurrent Neural Network)는 이전 시점 정보를 활용하여 현재 시점 정보를 처리할 때 데이터 처리 순서 혹은 의존 관계를 확립하는 네트워크를 의미한다.

hidden state는 이전 시점의 정보를 참조하며, 이전 시점의 정보는 그 이전 시점의 정보를 포함하고 있기 때문에 시계열 데이터의 시작 데이터의 정보를 포함한다고 볼 수 있다.

주로, 시계열 데이터를 다룰 때 사용하며 one-to-one, many-to-many와 같은 다양한 구조의 RNN을 구축하여 용도에 맞는 RNN 구축이 가능하다.

다만, 역전파 단계에서 gradient vanishing이 발생하여, 가장 장기적인 이전 시점 정보가 점점 전달이 되지 않게된다.

### 2. LSTM(Long Short Term Memory)
장기적 맥락을 기억하는 Long term memory - cell state
단기적 맥락을 기억하는 short term memory - hidden state
두 메모리를 사용하여 RNN에서 발생한 장기적 맥락이 희석되는 문제를 해소한다.

0~1 값을 가지는 Gate(Vector) 3종류를 사용해서 cell(장기 기억)을 만들며 gate의 종류로는 input, output, forget gate로 구성된다. 각 gate는 가중치의 '역할'을 한다.

forget gate는 이전 cell state 정보를 얼마나 유지할지 결정하는 가중치이며,
input gate는 현 시점의 입력과 이전 hidden state를 바탕으로 얼마나 cell state에 반영할지 대한 가중치,
output gate는 현 시점의 cell state 정보를 얼마나 hidden state에 반영할지에 대한 가중치를 나타낸다.

최종적으로 현 시점 t에 대한 cell state, hidden state를 만드는 것이 목표이다

### 3. GRU (Gated Recurrent Unit)
GRU는 LSTM과 비슷하지만 2가지 gate로 조절되는 것이 특징이다.
cell state 대신 하나의 hidden state로 관리하며,

첫 번째 게이트인 reset gate는 이전 hidden state의 정보를 얼마나 반영할지 결정한다

두 번째 게이트인 update gate는 기존 정보를 얼마나 반영하고, 새로운 후보를 얼마나 반영할지 결정한다

LSTM에 비해 구조가 비교적 단순하다는 장점이 있다.


## 아직 모르겠는 것



