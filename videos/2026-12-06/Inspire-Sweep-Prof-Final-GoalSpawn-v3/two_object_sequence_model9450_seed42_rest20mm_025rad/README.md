# GoalSpawn-v3 두 물체 연속 시연

`two_views_annotated.mp4`: 사선 + Top-Down, 타겟/거리/전환 타이머 표시.
원본 세 시점: `high_angle.mp4`, `inside_top_down.mp4`, `rear_eye_level.mp4`.

이전 시연의 타겟 원통 2개와 주변 원통 4개, seed42 고정 장면이다. 목표 거리는 8.4/9.391cm다. GoalSpawn-v3 model9450의 관측/행동/보상/PPO 설정을 유지한다. 고정 장면과 초기 손 창은 연속 시연용이므로 native GoalSpawn 랜덤 스폰의 성능 평가가 아니다.

전환: clean tracked OBB의 목표 XY 거리 3cm **미만**에 최초 진입한 시점부터 1초 후, 또는 현재 타겟의 3D 선속도 ≤2cm/s와 각속도 ≤0.25rad/s가 연속 3초 유지될 때, 또는 단계 시작부터 10초 경과할 때. 셋 중 먼저 만족한 조건으로 전환한다. 목표 진입은 latch되며 이후 이탈해도 1초 타이머가 계속된다. 정지 타이머는 기준 초과 시 초기화한다. 정지/timeout 전환은 목표 성공을 뜻하지 않는다. 물리 실패는 중단한다.

전환 시 손/물체/액션/제어기 상태는 그대로 보존하고 목표 역할과 초기 시각 OBB를 갱신한다. `trace.npz`, `metadata.json`, `validation.json`에 각 단계와 전환 검증을 보존한다. 영상은 25fps이며 단계 종료 프레임을 추가하므로 물리 시간과 수십 ms 차이가 날 수 있다.
