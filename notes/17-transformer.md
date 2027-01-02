# Course5 - Week4 — Transformer Network

## 한 문장 요약
seq2seq는 유지하지만, rnn 구조를 완전히 제거한 채, attention만 사용하는 아키텍쳐인 transformer에 대해 배운다.

## 배우지 않은 사람에게 설명한다면
### 1. Why transformer?
attention은 정보의 희석 문제는 해결하였지만, rnn 아키텍쳐를 사용하기 때문에 t 시점의 정보를 만들기 위해 t-1 정보를 모두 계산해야 한다는 단점이 여전히 존재한다. 이를 해결하기 위해 rnn 구조를 완전히 제거한 transformer에 대해 배운다.

### 2. self-attention
transformer self-attention을 사용하며, 이는 '주변 맥락'을 파악한다는 장점이 있다.

ex. 사과를 주다. / 사과를 한다. 두 문장은 다른 embedding vector를 사용해야하지만, 기존 구조는 그러지 못하므로 주변 문맥을 파악하도록 해야한다.

이를 구현하기 위해 입력 벡터에 서로 다른 가중치를 가진 행렬을 곱해 Query, Key, Value를 만든다.

- Query : 어떤 정보가 중요한 정보인가?
- Key : 어떤 정보가 중요한 정보인지 알려주기 위한 특징을 나타냄
- Value : 실제 전달되는 정보

예를 들어 Jane visits Africa in september이라는 문장에서 Africa에 대해 Query를 생성한다고 가정하면 Query는 현재 문장 내에서 무엇이 가장 관련이 높은 단어인가?라고 직관적으로 이해할 수 있다.

이때, Query를 다른 key와 내적하면 weight를 구할 수 있으며 위 문장의 경우 visit의 weight가 가장 높게 도출될 것이다.

이후 softmax를 통해 기여도를 구해 기존 vector와 내적하면 value vector를 생성할 수 있다.

### 3. Multi-head Attention
self attention을 통해 주변 문맥을 파악할 수 있다고 하였지만, 주변 문맥을 파악하는 질문이 달라질 수 있다.

위 예시 문장 Jane visits Africa in september에서 Africa를 기준으로 "누가 방문하는가?" "어떤 행동인가?" 등등에 따라 각 단어의 중요도가 달라질 것이다.

따라서, self attention을 단 한번만 수행하는 대신 입력 벡터를 작은 차원으로 쪼개서 여러 문맥에 대해 계산을 한 뒤 이들을 합치는 방식으로 여러 문맥을 고려하도록 만든다.

### 4. Positional Encoding
RNN의 특징인 순차적인 연산을 제거하면서 문장의 어순을 나타내지 못하게 된다. 이를 보완하기 위해 사용되는 것이 positional encoding으로 단어의 embedding vector 마다 위치를 나타내는 벡터를 더하여 이를 해결한다.

상대적 거리를 유지하기 위해 일반적인 실수 (1,2,3...100...)를 더하는 것이 아니라 sin, cos을 각각 짝수, 홀수 차원에 대해 사용하여 상대적인 거리를 유지한다.

## 아직 모르겠는 것



