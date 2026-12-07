# GoalSpawn-v5 두 물체 연속 시연

`two_views_annotated.mp4`: 사선 + Top-Down, 타겟/거리/전환 타이머 표시.
원본 세 시점: `high_angle.mp4`, `inside_top_down.mp4`, `rear_eye_level.mp4`.

이전 시연의 타겟 2개와 주변 장애물 4개, seed42 고정 장면이다. 목표 거리는 8.4/9.391cm다. GoalSpawn-v5 model10100의 관측/행동/보상/PPO 설정을 유지한다. 고정 장면과 초기 손 창은 연속 시연용이므로 native GoalSpawn 랜덤 스폰의 성능 평가가 아니다.

전환: clean tracked OBB의 목표 XY 거리 3cm **미만**에 최초 진입한 시점부터 1초 후, 또는 현재 타겟의 3D 선속도 ≤2cm/s와 각속도 ≤0.25rad/s가 연속 3초 유지될 때, 또는 단계 시작부터 10초 경과할 때. 셋 중 먼저 만족한 조건으로 전환한다. 목표 진입은 latch되며 이후 이탈해도 1초 타이머가 계속된다. 정지 타이머는 기준 초과 시 초기화한다. 정지/timeout 전환은 목표 성공을 뜻하지 않는다. 물리 실패는 중단한다.

전환 시 손/물체/액션/제어기 상태는 그대로 보존하고 목표 역할과 초기 시각 OBB를 갱신한다. `trace.npz`, `metadata.json`, `validation.json`에 각 단계와 전환 검증을 보존한다. 영상은 25fps이며 단계 종료 프레임을 추가하므로 물리 시간과 수십 ms 차이가 날 수 있다.

종류는 네이티브 8종에서 각 slot별 독립 랜덤 추출했다. 초기 XY 위치는 기존 시연 그대로이며 Z는 각 실제 형상의 밑면에 맞춘다.

- slot 0: cube
- slot 1: 003_cracker_box
- slot 2: mug
- slot 3: cube
- slot 4: cylinder
- slot 5: bottle
