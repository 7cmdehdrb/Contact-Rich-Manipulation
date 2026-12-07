# 격자 기반 정책 연속 재생·녹화

작업 디렉터리는 workspace root다. 기본 정책은 전체 센서 GoalSpawn-v5와 `model_10100.pt`다. 등록 학습 환경은 수정하지 않고 실행 instance의 배치와 전환만 교체한다.

## 빠른 실행

GUI 재생:

```powershell
& C:/Users/3cmde/miniconda3/envs/env_isaaclab/python.exe src/inspire_sweep_baseline/scripts/play_grid_sequence.py --real-time
```

Headless 녹화:

```powershell
& C:/Users/3cmde/miniconda3/envs/env_isaaclab/python.exe src/inspire_sweep_baseline/scripts/play_grid_sequence.py --record --headless
```

설정만 검사하고 배치 그림 생성(Isaac Sim 초기화 없음):

```powershell
& C:/Users/3cmde/miniconda3/envs/env_isaaclab/python.exe src/inspire_sweep_baseline/scripts/play_grid_sequence.py --validate-only
```

별도 설정과 처음 두 단계만 실행:

```powershell
& C:/Users/3cmde/miniconda3/envs/env_isaaclab/python.exe src/inspire_sweep_baseline/scripts/play_grid_sequence.py --config my_scenario.json --count 2 --timeout 10 --record --headless
```

`--checkpoint`, `--task`, `--seed`, `--output-dir`, `--width`, `--height`, `--record-every`, `--hide-grid`도 지원한다. task는 현재 전체 센서 GoalSpawn-v5만 지원한다. checkpoint는 해당 task와 관측 구조가 맞아야 한다. output 폴더는 새 경로를 사용하며 덮어쓰지 않는다. `--count`는 설정된 단계의 앞 N개를 선택하며 반복 횟수가 아니다.

## 수정할 설정

[configs/grid_sequence.json](configs/grid_sequence.json)을 복사해서 수정한다. 기본은 **2행×5열**, 물체5개, 이동3회다. 격자 외곽을 원통(scale0.9)의 native V5 허용 root 영역 **X ±12.4cm·Y ±42.4cm**와 일치시켰다. 전체 좌우84.8cm×앞뒤24.8cm를 균등 분할하므로 셀 하나는 좌우16.96cm×앞뒤12.4cm다. 초기 배치는 한 번 생성되고 이후 **최대5단계**를 연속 실행한다. 같은 물체를 여러 단계에서 다시 지정할 수 있다. 중간에 손·물체를 원위치로 reset하지 않는다.

| 순서 | 타겟 id | 시작 셀(row,col) | 목표 | 계획 이동 |
| --- | --- | --- | --- | --- |
| 1 | `front` | `[1,3]` 앞줄 오른쪽 | 계획XY `[0.062,0.3146]` | 오른쪽14.5cm |
| 2 | `middle` | `[1,2]` 앞줄 중앙 | 계획XY `[0.062,-0.145]` | 왼쪽14.5cm |
| 3 | `back` | `[0,1]` 뒷줄 왼쪽 두 번째 | 계획XY `[-0.062,-0.0246]` | 오른쪽14.5cm |

배경 물체는 뒷줄 양 끝 `[0,0]`, `[0,4]`다. 넓힌 격자에서는 인접 셀 중심까지도16.96cm라 학습 이동 상한15cm를 넘는다. 따라서 그림의 오른쪽/왼쪽/오른쪽 방향은 유지하되 세 단계 모두 방향+14.5cm로 지정한다. 실제 목표는 단계 시작의 물체 위치를 기준으로 계산하며 시작·목표는 학습 root 영역 안인지 다시 검사한다. 먼 셀까지 이동하려면 동일 물체를 여러 단계로 나누어 호출할 수 있다.

위에서 보며 로봇이 아래에 있을 때:

| 항목 | 의미 |
| --- | --- |
| `cell: [row, column]` | 0부터 시작하는 셀 중심, row는 뒤→앞, column은 왼쪽→오른쪽 |
| `grid.rows`, `grid.columns` | 격자 행/열 수 |
| `grid.x_min/x_max` | 선반 로컬 X 범위(m), +X는 로봇 쪽/화면 아래 |
| `grid.y_min/y_max` | 선반 로컬 Y 범위(m), +Y는 화면 오른쪽 |
| object `id` | 단계에서 참조할 고유 이름 |
| object `cell` 또는 `xy` | 셀 중심 또는 선반 로컬 XY 직접 지정(둘 중 하나) |
| object `kind` | cylinder/cube/mug/bottle/003_cracker_box/004_sugar_box/005_tomato_soup_can/002_master_chef_can/random |
| object `scale` | 고정 배율 또는 `[최소, 최대]` 랜덤 범위 |
| object `yaw_deg` | 물체의 선반 로컬 yaw(기본 −90도) |
| `stages` | 실행할 순서대로1–5개, 각 `target`은 object id |

물체는1–17개다. 첫 타겟을 내부 slot0으로 배치하므로 metadata의 slot 순서가 JSON 물체 순서와 다를 수 있다. 사용자는 id만 지정하면 된다. 실제 종류·배율·yaw에 따른 초기 물체 간 겹침(1cm 간격)과 선반 경계(2cm 여유)를 검사한다. 무작위 종류가 맞지 않으면 실패 원인을 표시하며 배치나 seed를 자동으로 바꾸지 않는다.

각 단계 목표는 다음 세 방식 중 **하나만** 사용한다:

```json
{"target": "front", "goal_cell": [2, 1]}
```

```json
{"target": "middle", "goal_xy": [0.06, 0.12]}
```

```json
{"target": "back", "direction": "down-left", "distance_m": 0.10}
```

방향은 `up/down/left/right/up-left/up-right/down-left/down-right` 또는 선반 XY 벡터 `[dx,dy]`다. 벡터는 정규화하므로 대각선도 전체 이동 거리가 `distance_m`이다. 방향 목표는 **각 단계 시작 당시 실제 물체 root 위치**에 더한다. 절대 목표는 고정 셀/XY를 사용한다. `plan.svg`의 화살표는 앞선 목표에 도달했다고 가정한 계획이며 실제 경로와 다를 수 있다.

격자 전체는 물체마다 실제 cooked 크기와 yaw를 반영한 **native V5 학습 root 영역의 교집합** 안에 있어야 한다. 선반 경계2cm와 학습 workspace inset2cm를 모두 적용하며, 격자 외곽이 범위를 넘으면 허용 범위를 출력하고 중단한다. 목표도 실제 단계 시작 때 이 여유와 학습 이동 거리5–15cm를 다시 검사한다. 실제 영역은 `resolved_plan.json`과 `metadata.json`의 `training_workspace`에 기록된다. `--validate-only`는 자산을 생성하지 않으므로 실제 cooked 형상 검사는 시뮬레이션 초기화 때 수행된다. 목표 셀에 다른 물체가 있다고 이동 경로를 자동 계획하거나 장애물을 우회하지 않는다. 현재 타겟의 정면 OBB를 볼 수 없으면 중단한다. 물체 종류·크기·좁은 격자에 따라 실패할 수 있으며 학습 영역에 포함된다는 사실이 정책 성공을 보장하지는 않는다.

## 단계 전환과 기록

`transition`에서 목표 반경, 목표 최초 진입 뒤 지연, 정지 거리·선/각속도·유지 시간, 최대 시간을 바꾼다. 기본 전환은 다음 중 먼저 충족한 조건이다.

- 목표3cm **미만** 최초 진입 후1초(latch).
- 목표 거리 **5cm 미만**과 선속도≤0.02m/s·각속도≤0.25rad/s를 **동시에 연속3초** 유지. `stationary_radius_m: 0.05`로 변경 가능하며 거리/속도 중 하나라도 벗어나면 정지 타이머를 초기화한다. 정확히5cm는 인정하지 않는다.
- 단계10초 제한.

진입 후 이탈해도 첫 조건의1초 타이머는 유지한다. 종료 시점의 목표 성공은 거리≤`radius_m`과 물리 실패 여부로 별도 기록한다. 5cm 근처 정지나 timeout 전환이3cm 목표 성공을 의미하지 않는다. 물리 실패는 전체 시연을 중단한다.

초기 손 IK/충돌 검사와 native 제어·센서·관측·보상은 유지한다. `hand_start` 객체로 native `ik_params`의 초기 손 창을 덮어쓸 수 있다(예: `initial_x_bounds`, `front_y_bounds`). 기본은 기존 연속 정리 시연의 손 창이다. 잘못된 손 창은 IK 초기화 실패로 이어질 수 있다.

기본 출력은 `outputs/grid_sequences/<실행 시각>/`이다:

- `plan.svg`, `resolved_plan.json`: 배치 그림과 해석된 설정
- `metadata.json`: 실제 종류·단계별 결과·전환 상태 보존·checkpoint/source 해시 대조
- `config.json`, `config_changes.json`: 실제 환경/PPO와 native 환경 대비 차이
- `trace.json`: 매 정책 step의 타겟·목표·거리·전환 타이머·물체 상태
- 녹화 시 `high_angle.mp4`, `inside_top_down.mp4`, `two_views_annotated.mp4`, 초기/종료 PNG

격자와 현재 목표 화살표는 충돌 없는 시각 선으로 표시하며 `--hide-grid`로 숨긴다. 전환 때마다 초기 시각 OBB와 타겟 역할을 갱신하고 물리·액션·제어기 buffer가 exact 보존되는지 검사한다. 두 영상은 정책 주기0.02초·기본2step 간격으로25fps이며 단계 종료 프레임을 추가하므로 물리 시간과 영상 시간에 수십 ms 차이가 날 수 있다.
