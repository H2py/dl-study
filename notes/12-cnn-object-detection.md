# Course4 - Week3 — Object Detection

## 한 문장 요약
객체 분류를 넘어, 객체가 어디있는지 어떤 객체인지 알 수 있는 객체 탐지의 여러 기법에 대해 배웠다.
## 배우지 않은 사람에게 설명한다면
### 1. Object localization & landmark detection
지금까지 객체를 분류하는 문제를 주요하게 배웠지만, 객체 탐지를 하기 위해서는 객체가 어디있는지에 대한 정보도 포함해야한다. 이를 위해 ground truth label에 Pc + bw + bh + bx + by + 각 class 를 추가하여, 객체가 어디있는지도 학습을 진행한다.

Pc는 객체가 존재할 확률을 의미하고, bw부터 차례로 bounding box 폭, 높이, bbox 중심 x좌표, y좌표를 의미한다.
이를 통해 객체가 어디 존재하는지 알 수 있다.

추가로, 모델이 내부 위치의 특징점을 인식하는 방법으로는 landmark detection을 사용하며 각 내부 점을 각 좌표로 표현하여 supervised learning으로 학습한다.

### 2. Sliding Window detection & improved version
객체 탐지는 sliding window 방식으로 window 크기를 달리 해가며, 주로 작은 stride로 탐지를 진행한다. 

연산량을 줄이기 위해, FC Layer를 Convolution Layer로 대체한다. 이 경우 전체 이미지를 한 번에 입력받고 중간 결과를 공유하기 때문에 연산량이 감소한다.

### 3. YOLO
YOLO는 위에서 배운 sliding window detection + object localization을 결합한 방식으로 한 이미지를 grid 단위로 구분하여 해당 grid 마다 object detection을 진행한다.

### 4. Anchor box
하나의 grid cell에서 여러 객체를 동시에 탐지하려면 anchor box를 사용한다.

anchor box는 사전에 정의해 둔 다양한 형태의 bbox로, 각 형태에 대응되는 벡터를 할당한다. (Pc + bw + bh + bx + by + 각 class)

따라서 각 grid cell은 사전에 정의한 anchor box의 개수만큼 위 벡터를 갖게 된다.

### 5. U-Net
U-net은 Semantic Segmentation을 가능케하는 네트워크 구조이다. Segmentation은 이미지를 의미 단위로 세밀하게 분할하는 작업으로 각 객체를 bbox가 아닌 비교적 세밀한 윤곽선으로 객체를 표현한다.

U-Net은 다음과 같은 Architecture로 이루어져있다.
```
Encoder(convolution) ->(skip connection) Decoder(transpose convolution)
```
Encoder에서는 이미지 내 각 영역의 특징을 학습하고 최종적으로 객체에 대한 추상적인 정보를 획득하며, Decoder에서는 축소된 이미지를 확대하며, 이 과정에서 각 이미지 영역이 어떤 추상적인 정보에 해당하는지 나타낸다.

그러나, 객체의 국소적이고 세밀한 정보는 가지고 있지 않기 때문에 skip connection을 통해 이를 보완한다.

## 아직 모르겠는 것
#### Q1. Transpose convolution의 직관적인 이해 및 이때의 skip connection 역할 직관적 이해 어려움


