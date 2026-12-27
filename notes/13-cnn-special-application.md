# Course4 - Week4 — Face Recognition & Neural Style Transfer

## 한 문장 요약
CNN의 응용으로, Face recognition & Neural Style Transfer에 대해 배운다.
## 배우지 않은 사람에게 설명한다면
### 1. Face verification
Face verification은 주어진 이미지가 알아내고자 하는 얼굴이 맞는지 검증하는 과정이다. True or False 문제이다.

Face recognition은 여러 대상을 후보군에 놓고 검토해야하므로 99%의 정확도를 가지더라도 적어도 한 번 틀릴 확률이 매우 높아지게 된다.

### 2. One shot learning
얼굴 인식 시스템은 민감한 정보를 다루기 때문에 데이터 정보가 적을 수 밖에 없다. 이 경우 한 장의 데이터로 학습을 하고 들어오는 데이터를 단 번에 맞추는 one-shot learning이 가능해야한다.

기존 방법인 softmax를 차용하면 새로 들어오는 얼굴에 대해서는 학습한 바가 없기 때문에 신뢰도가 낮은 결과를 도출하지만, 이를 유사도나 거리를 학습하는 방식으로 변경하면 새로운 데이터가 들어오더라도 대응이 가능하다.

### 3. Siamese Network
Siamese Network는 두 이미지에 대해 동일한 가중치를 공유하는 신경망으로 학습을 하여 이미지 간 유사도를 학습하는 네트워크이다.

### 4. Triplet Loss
Anchor 이미지 A, 동일 인물의 이미지 P(Positive), 다른 인물의 이미지 N(Negative)로 구성된 3개의 입력에 대해 동일인 간 거리는 짧게, 타인 간 거리는 멀어지게 Loss function을 규정하여 학습을 진행하는 방식으로
d(A, P) <= d(A,N)을 만족하도록 학습한다. 이때, 단순히 두 거리를 0으로 맞추어도 식이 성립할 수 있는데 마진 항을 추가하여, 두 거리간 최소한의 차이를 구분하도록 한다.

### 5. Neural Style Transfer
Neural Style Transfer 만들고자하는 원본 이미지인 Content Image의 내용과 Style Image의 스타일을 결합하여 새로운 이미지를 생성하는 기법을 의미한다. 이를 달성하기 위해, 원본 Content Image와 생성된 이미지 간 cost를 계산하여, 원본 이미지의 객체나 위치를 보존하고자 한다.

그리고 또다른 cost인 style cost는 Activation이 나타나는 정도를 합산하여 만든 Gram matrix를 사용한다. 합산하기 때문에 위치 정보는 희석되지만 style 특징 관계가 유지되므로, 이를 사용한다. 
최종적으로, 경사하강법을 통해 생성된 이미지 픽셀값을 업데이트한다.

## 아직 모르겠는 것



