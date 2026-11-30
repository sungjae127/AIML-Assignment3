# AI & ML 과제 3 – 3D 모션 데이터 후처리

태권도 품새 영상(YouTube 쇼츠, 27.4초, 60fps)에서 BlazePose 3D 키포인트를 추출하고, 후처리한 뒤 Unity 캐릭터에 적용했다.
문제 분석과 결과는 보고서(PPT)에 정리되어 있다.

## 파일 구성
| 파일 | 설명 |
|---|---|
| `p1_create_raw_keypoints.py` | YouTube 영상에서 BlazePose 3D 키포인트를 추출한다. 제공된 코드에서 영상 URL만 바꿨다. |
| `p1_2_post_processing.py` | **수정한 후처리 코드.** 제공된 높이 보정에 아래 단계를 추가했다. |
| `BlazeDataExtraction.cs` | **수정한 Unity 스크립트.** CSV 모션을 캐릭터에 입히는 코드다. (보너스) |

## 추가한 후처리 (`p1_2_post_processing.py`의 `enhance_motion()`)
1. **좌우 뒤바뀜 보정**: BlazePose가 왼쪽과 오른쪽 관절을 바꿔 붙인 프레임을 되돌린다.
   얼굴·팔·다리는 직전 5프레임과 비교해서 판단하고, 엉덩이는 "왼쪽 엉덩이는 왼쪽 무릎과 이어진다"는 신체 구조로 판단한다.
2. **이상치 제거**: Hampel 필터를 쓴다. 주변 7프레임의 중앙값에서 크게 벗어난 값을 중앙값으로 바꾼다.
3. **스무딩**: Savitzky-Golay 필터를 쓴다(9프레임 = 60fps에서 0.15초). 이동평균보다 빠른 동작의 최고점을 덜 깎는다.
4. **뼈 길이 고정**: 뼈의 방향은 그대로 두고, 길이만 전체 프레임의 중앙값으로 맞춘다.
5. **높이 보정**: 제공된 방법이다. 정리된 데이터에 적용하도록 마지막 단계로 옮겼다.

결과는 세 가지로 저장된다.
- `_raw.npy`: 후처리 전
- `_target.npy / .csv`: 제공된 높이 보정만 적용
- `_enhanced.npy / .csv`: 위 1~5단계를 모두 적용

Unity는 데이터를 1초에 30프레임씩 재생한다. 그래서 60fps 영상은 Unity용 CSV에 2프레임마다 1개씩만 저장해서 실제 속도로 보이게 했다.

## Unity 스크립트 수정 (`BlazeDataExtraction.cs`)
- **Torso Twist**: 원래 코드는 어깨 선으로 회전 하나를 계산해서 몸 전체에 썼다.
  골반은 엉덩이 선, 가슴은 어깨 선으로 따로 계산하고, 척추는 그 사이를 보간하게 바꿨다.
- **Lean Fix**: 원래 코드는 어깨 선을 수평으로 눌러서(y = 0) 몸 방향을 계산했다.
  옆차기처럼 상체가 옆으로 누우면 이 선이 거의 수직이 되어 상체가 엉뚱하게 돌아갔다.
  척추에 수직인 성분을 쓰도록 바꿔서 이 문제를 해결했다.

두 기능 모두 Inspector에서 켜고 끌 수 있다. 끄면 원래 코드와 똑같이 동작한다.

## 실행 방법
이 저장소의 파일은 수업에서 제공된 프로젝트(Python 프로젝트 `final_project`, Unity 프로젝트)에 넣어서 실행한다.

1. `p1_create_raw_keypoints.py`, `p1_2_post_processing.py`를 `final_project/scripts/` 폴더의 같은 이름 파일과 바꾼다.
2. `BlazeDataExtraction.cs`를 Unity 프로젝트의 `Assets/Scripts/ExtractingEditor/` 폴더의 같은 이름 파일과 바꾼다.
3. 명령 창에서 `final_project` 폴더로 이동한 뒤 아래 명령을 실행한다.
   ```bash
   conda activate ai_ml_final
   python scripts/p1_create_raw_keypoints.py   # 영상 다운로드 + 키포인트 추출
   python scripts/p1_2_post_processing.py      # 후처리 + Viser로 비교 재생 (왼쪽: 제공된 후처리, 오른쪽: 추가 개선)
   ```
4. Unity에서 `BlazePose` 씬을 열고, `final_project/data/processed/`의 `_enhanced.csv`를 불러와 재생한다.

## 결과
| 지표 | 후처리 전 | 제공된 후처리 | 추가 개선 후 |
|---|---|---|---|
| 가장 낮은 발의 높이 (바닥 = 0) | -89 ~ -29cm | 0cm | 0cm |
| 발이 한 프레임에 30cm 넘게 튄 횟수 | 34회 | 34회 | 0회 |
| 엉덩이 높이의 한 프레임 최대 변화 | – | 56.9cm | 4.2cm |
| 관절 평균 가속도 (떨림, cm/frame²) | 3.23 | 3.54 | 0.95 |
| 팔·다리 뼈 길이의 표준편차 | 3.33cm | 3.33cm | 0.03cm |
