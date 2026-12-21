## Final Final v5 계열 학습 명령어

- **환경 수:** 6,144개
- **실행 모드:** Headless
- **학습 방식:** 신규 학습 (처음부터 시작)
- **실행 위치:** 프로젝트 루트

### 1. v5 — 기본 환경

```bash
python src/inspire_sweep_baseline/scripts/train.py --task Inspire-Sweep-After-Final-Final-v5 --headless --num_envs 6144
```

### 2. v5-wo_Tactile — 촉각 관측 제거

```bash
python src/inspire_sweep_baseline/scripts/train.py --task Inspire-Sweep-After-Final-Final-v5-wo_Tactile --headless --num_envs 6144
```

### 3. v5-wo_FT — 손목 Force/Torque 관측 제거

```bash
python src/inspire_sweep_baseline/scripts/train.py --task Inspire-Sweep-After-Final-Final-v5-wo_FT --headless --num_envs 6144
```

### 4. v5-wo_Sensor — 촉각 및 Force/Torque 관측 모두 제거

```bash
python src/inspire_sweep_baseline/scripts/train.py --task Inspire-Sweep-After-Final-Final-v5-wo_Sensor --headless --num_envs 6144
```

### 5. v5-wo_Encoder — 장애물 Encoder 제거

```bash
python src/inspire_sweep_baseline/scripts/train.py --task Inspire-Sweep-After-Final-Final-v5-wo_Encoder --headless --num_envs 6144
```

## 환경별 비교

| 환경 | Tactile | F/T | Encoder | Actor 입력 |
|---|:---:|:---:|:---:|---:|
| **v5** | O | O | O | 124D |
| v5-wo_Tactile | X | O | O | 107D |
| v5-wo_FT | O | X | O | 118D |
| v5-wo_Sensor | X | X | O | 101D |
| v5-wo_Encoder | O | O | X | 284D |

현재 코드에 등록된 최신 환경 ID 5개를 확인했습니다. 실제 학습은 실행하지 않았습니다.