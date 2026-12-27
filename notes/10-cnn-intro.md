# Course4 - Week1 — CNN intro
## 한 문장 요약
CNN이란 무엇이며, 해당 네트워크의 특징이 무엇인지 배운다.

### Edge Detection & Convolution Operation
수평, 수직 엣지를 어떻게 검출하는지 배운다.

CNN은 filter(kernel)을 사용해서 지역적으로 연산을 적용하는 특징을 가지는 네트워크이다.
이때, filter는 컨볼루션 연산 시 사용되는 가중치를 나타내며 컨볼루션 연산이란 이미지의 특정 위치, 지역적인 위치에 창틀(filter)을 갖다대어 해당 부분만 국소적으로 연산을 하는 것을 의미한다. 이는 슬라이딩 윈도우 방식으로 이루어지며 오른쪽 연산을 먼저 진행하고 더 이상 진행하지 못한다면 왼쪽 아래로 내려가서 다시 오른쪽 연산을 적용하는 식이다.

![alt text](images/filter.png)

![alt text](images/edge_image.png)

위는 각각 Vertical edge detection filter와 적용된 이후의 사진이 어떻게 나타내는지를 보이고 있다.

왼쪽과 오른쪽의 밝기차이를 통해 Vertical edge를 감지할 수 있다.
중앙값에 가중치를 더 주어 감지하는 Sobel filter 등도 있다.

### Padding
CNN에서 filter를 적용할 때, 엣지 부분은 반영이 덜 되고, 이미지 크기가 작아지는 효과가 있다.(일반적으로 filter의 height, width가 입력 이미지의 height, width보다 작으므로)

따라서, 이러한 효과를 막기 위해 엣지 부근의 값을 네 방향 모두 한칸씩 늘려 이미지가 축소되는 현상을 방지한다.

기본적으로 게산은 (w+2p-f+1) * (h+2p-f+1)의 형태로 계산하며, w,h는 입력 이미지의 수평, 수직 길이 p는 padding, f는 filter size를 의미한다.

w+2p-f+1 = w등의 식을 전개하여 출력 이미지가 같은 길이와 너비를 가지려면 padding을 얼마나 해야하는지 산출할 수 있다.

### Stride
Stride는 연산을 수행하는 보폭을 조정하는 값으로 전체 이미지 연산량을 줄이는 것이 주요한 목적이다.

⌊(n + 2p - f) / s + 1⌋ × ⌊(n + 2p - f) / s + 1⌋
위와 같이 계산이 가능하다.

### 3d image convolution
이미지는 가로 * 세로 * 채널(R,G,B)의 형태로 구성되어 있으며 여기에 적용되는 filter는 filter_size * filter_size * channel으로 형태를 사용해야한다.

이 경우 가로 or 세로 -filter_size + 1의 형태의 값이 나오며 하나의 결과값이 도출된다.

필터의 개수만큼 output이 나오기 때문에 아래와 같이 생각할 수 있다.
(w-f+1) * (h-f+1) * (filter의 개수)

### layer의 종류
i) conv layer
ii) pooling layer
iii) fully connected layer

conv layer는 앞서 계속 살펴보았던 이미지에 컨볼루션 연산을 적용하여 이미지의 국소적인 특징을 추출하는 과정이고

pooling은 이미지의 중요한 특징만 추출하여 전체 conv 연산량의 수를 줄이는 방법이다.

fully connected layer는 거의 마지막 층에만 존재하여, 이미지 입력값을 가지고 학습을 진행하여 softmax or logistic regression 등 적합한 task를 수행하는 층이다.

이때, pooling은 max pooling / average pooling으로 구분되며 더 많이 사용되는 max pooling에 대해 설명을 하자면

max pooling은 특정 영역 내의 가장 큰 값만 남겨서 새 이미지를 도출하는 방식이다.

두 가지 목적이 있는데
i) 연산량 감소
ii) 위치 변화 강건성

연산량 감소가 되는 것은 자명하고 더 중요한 위치 변화 강건성에 대해서 다루자면, 고양이의 '귀' 특징을 확인하고 싶은데 1 pixel이 달라졌다는 이유로 filter가 귀라는 사실을 인지하지 못할 수가 있다. 그러나 pooling을 사용하면 특정 영역내의 '귀'라는 특징(max value)만을 추출하여 새 이미지로 사용하기 때문에 문제가 없게 된다.

다만 max value가 가장 중요한 정보인지는 미지수이기 때문에 이점을 유의해서 사용해야 한다.

### Why convolution
마지막으로 convolution 연산을 사용하여 network를 구축하는 것의 이점은 첫 번째로 parameter sharing이 있다.

CNN에서 이미지의 크기에 무관하게 filter_size값에 비례한 파라미터만 학습 하면 되기 때문에 적은 파라미터의 수를 학습해도 된다.

이는 컨볼루션 연산이 하나의 필터로 이미지의 각 부분에 연산을 사용하기 때문이며, 한 위치에서 학습한 검출기를 다른 영역에도 사용이 가능하기 때문이다.

두 번째로는 sparsity of connections이다.

이미지는 국소적일수록 연관성이 더 높다는 특징을 가지고 있다. 귀의 특징을 검출하기 위해 근처 영역이 아닌 발이나 배 등의 특징을 알고 있을 필요가 없다는 것이다.

따라서, 국소적인 부분을 제외하고는 이미지 내 연결성이 희소하기 때문에 지역적인 연산을 사용하여 파라미터를 공유하는 필터를 사용하는 것이 가능했다.
