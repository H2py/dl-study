# Course5 - Week2 — Natural Language Processing & Word Embedding

## 한 문장 요약
자연어 처리 방법, word embedding이 무엇인지 배우고 이를 활용하여 감정 분류 혹은 편향을 없애는 테크닉을 배운다.

## 배우지 않은 사람에게 설명한다면
### 1. Intro to Word embedding
단어를 표현할 때 one-hot encoding 방식으로 표현이 가능하다.
one-hot encoding은 중복이 없는 단어 사전(vocabulary) 중 표현하고자 하는 단어만 1, 나머지는 0으로 채워 표현하는 방법을 의미한다.

그러나, 이 경우, 각 단어 사이의 관계를 밝힐 수 없어 단어 유추가 어려워진다. (단어 간 유사도나, 거리 관계 파악 어려움)

따라서, 단어를 여러 Feature에 따른 관련도로 나타내도록 만든다.(최소 0, 최대 1) 예를 들어 남자라는 단어는 성별에 깊은 관련이 있어 0.99라는 점수를, 음식의 경우 관련도가 낮아 0.1이라는 점수를 부과하여 표현한다. 이를 통해 남자-여자라는 단어가 유사한 관계에 있음을 알 수 있다.

### 2. Word2vec
Word2vec은 각 단어를 문맥을 포함한 벡터로 변환하는 단어 임베딩 방식으로 skip-gram 방식과 cbow 방식으로 구분된다.

skip-gram 방식은 중심 단어로부터 맥락을 도출하는 방식
ex. 원문이 The fat sat on the table이라면
sat을 입력 받아 주면 단어인 The, fat, on, the, table 등 주변 후보군을 맞추는 형식으로 학습한다.

cbow는 반대로 맥락에서 중심 단어를 학습하는 방식으로
The fat [?] on the table에서 sat을 맞추는 방식으로 학습한다.

### 3. Word embedding application
#### a. Sentiment Classification
"This is not good"이라는 문장의 각 단어가 별점의 1~5 중에서 무엇을 의미하는지 나타내는지를 알아내는 방법을 찾는다. 

Embedding matrix에서 embedding vector를 추출하여, 이들을 평균내어 sentiment에 대한 평균값을 도출한 뒤, softmax를 통해 분류하면 1~5점에 대한 확률이 도출된다.

다만, 문장의 문맥을 고려하지 못해 Good, not bad는 중립 혹은 부정으로 평가가 될 수 있기에 순서를 고려한 RNN Many-to-One 구조를 채택한다.

#### b. Debiasing Word Embedding
word embedding 시, 편향을 없애는 테크닉을 다룬다.
의사 혹은 간호사는 성별에 대해 중립적이어야 하지만, 학습 결과 의사 중 남자의 수가 많다는 이유로 의사는 남성에 관한 단어, 간호사는 여성에 관한 단어로 분류가 될 수 있다.

이를 방지하기 위해 성별 방향의 성분을 제거한다. 이때, 중립화를 하는 과정에서 성별에 관계가 있는 단어가 중립화를 한 단어와의 거리가 불균등하기 때문에 거리를 동일하게 맞추는 과정 또한 진행한다.

## 아직 모르겠는 것



