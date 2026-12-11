# Ubuntu SSH 서버 접속

## Ubuntu에서 SSH 서버 열기

```bash
sudo apt update
sudo apt install openssh-server
sudo systemctl enable --now ssh
```

상태 확인:

```bash
sudo systemctl status ssh
```

방화벽을 사용 중이라면 SSH 허용:

```bash
sudo ufw allow OpenSSH
sudo ufw status
```

접속할 Ubuntu PC의 IP 확인:

```bash
hostname -I
```

다른 PC에서 접속:

```bash
ssh 사용자이름@Ubuntu_IP
```

예:

```bash
ssh min@192.168.0.10
```

외부 인터넷에서 접속하려면 공유기에서 **TCP 22번 포트 포워딩**도 설정해야 합니다. 보안을 위해 외부 공개 시에는 키 인증과 포트 변경을 권장합니다.

[일반 지식 안내](README.md)로 돌아간다.


python3 src/inspire_sweep_baseline/scripts/download_training_logs.py --host <YOUR-HOST> --remote-dir '<YOUR-FILE-DIRECTORY>'



python3 src/inspire_sweep_baseline/scripts/download_training_logs.py --host irol@192.168.0.250 --remote-dir '~/Contact-Rich-Manipulation/logs/rsl_rl/inspire_sweep_prof_final_goal_spawn_v6'

python3 src/inspire_sweep_baseline/scripts/download_training_logs.py --host min@192.168.0.30 --remote-dir '~/7cmdehdrb/grad/logs/rsl_rl/inspire_sweep_prof_revision_v0_3_4'


python3 src/inspire_sweep_baseline/scripts/download_training_logs.py --host ssu@192.168.0.180 --remote-dir '~/Desktop/Contact-Rich-Manipulation/logs/rsl_rl/inspire_sweep_prof_final_goal_spawn_v6-test-v2'