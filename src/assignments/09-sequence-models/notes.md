#### a. 기본 RNN에서 기울기 소실이 생기는 이유는 무엇인가. GRU와 LSTM의 게이트는 이를 어떻게 완화하는가.
> 기본 RNN에서 BPTT 시, 가중치 행렬 및 tanh의 미분값이 계속 곱해지는데 이 경우 tanh의 미분값의 범위가 0~1 내에 존재하기 때문에 기울기 소실이 발생한다.

> 반면, GRU 및 LSTM의 게이트는 이전 시점의 정보를 덧셈으로 cell state에 전달함과 동시에 gate를 통해 기울기의 흐름을 조절할 수 있다.

#### b. 기계 번역에서 attention이 없는 인코더-디코더 모델은 긴 문장에서 성능이 떨어진다. 이유는 무엇이고, attention은 이를 어떻게 해결하는가.
> RNN의 구조를 사용하기 때문에 문장이 길수록 이전 문장의 중요한 정보 전달이 희석된다. 이는 이전 정보를 전달하는 context vector가 고정된 길이로 생성되기 때문이라고도 이해할 수 있다. attention은 encoder의 각 벡터(각 단어)를 직접 참조할 수 있도록 만들어 특정 시점에 필요한 정보 누락이 없도록 만든다.

#### c. self-attention에서 Q, K, V는 각각 어떤 역할을 하는가. Transformer에 positional encoding이 필요한 이유는 무엇인가.
> Q(Query), K(Key), V(Value)는 각각   
    - Q : 현재 어떤 정보를 필요로 하는가?  
    - K : 어떤 정보가 필요한 정보인지 특징을 나타낸다.  
    - V : 필요한 정보를 전달한다.

> Positional Encoding이 필요한 이유는 RNN 아키텍쳐를 사용하지 않고 병렬 처리를 사용함으로써 연산의 이점을 확보했지만, 순차적 연산의 이점(순서 관계를 고려하여 계산한다)이 사라졌기 때문이다. 따라서, transformer architecture가 순서 정보를 고려할 수 있도록 position vector를 기존 embedding vector에 더하여 이를 보완한다.