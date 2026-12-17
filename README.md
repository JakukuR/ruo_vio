# ruo_vio · HF-Direct

面向 RDK X5 和 x86 的 C++20 双目视觉惯性里程计。输入为同步左右灰度图、带时间戳的 IMU 和相机标定。**HF-Direct** 在左图提取 HF-Net 局部特征，用图像块直接匹配完成跨帧跟踪和双目测深，后端用 5 个关键帧联合估计位姿、速度和 IMU 零偏。

[EuRoC 配置](config/euroc_hf_direct.yaml) · [X5 部署与实拍回放](docs/x5/README.md) · [双目几何与慢转验证](docs/x5/geometry-heading.md) · [低速平移与 IMU 预测](docs/x5/imu-motion.md) · [与主分支 KLT 对照](docs/vio-heading.md)

| 选择版本 | 适用场景 | 验证范围 |
|---|---|---|
| [`codex/hfnet-direct`](https://github.com/JakukuR/ruo_vio/tree/codex/hfnet-direct) | 使用本分支的直接匹配前端 | [`fcfd2e5`](https://github.com/JakukuR/ruo_vio/commit/fcfd2e54678060e488bf2e1e6d9fa519caf243e2) 增加亚像素双目补偿和慢转保护，已在 x86 回放，待 X5 复测 |
| [`69ff92e`](https://github.com/JakukuR/ruo_vio/commit/69ff92e2b6f36396ca10ee30e1bfbd23005b540b) | 复现上次 X5 + TideSense 测试 | 板端使用 hbDNN，限制 LM 尝试次数并在确认静止后保持位置 |
| [`main`](https://github.com/JakukuR/ruo_vio/tree/main) | 查阅原有 KLT / Hybrid 方案 | [原版架构与测试](https://github.com/JakukuR/ruo_vio/blob/bfaef448cd5d22bd7e6a958a9900be533e7c8042/README.md) |

**首次运行**请按[第 4 节](#4-编译与运行)编译。已有工程要在 YAML 中指定 `frontend.mode: hf_direct` 并提供模型。切换 Git 分支不会更改设备已有的 YAML。模型权重、数据集和本机标定需要自行准备。

## 1. 数据流

```mermaid
flowchart TD
    L["左图"] --> HF["按需刷新 HF-Net 局部特征"]
    L --> Track["跨帧图像块匹配"]
    HF --> Track
    IMU["IMU"] --> Pre["预积分与运动预测"]
    Pre --> Track
    Track --> Stereo["极线搜索与双向检查"]
    R["右图"] --> Stereo
    Stereo --> BA["逆深度滑窗优化"]
    Pre --> BA
    BA --> F["视觉惯性位姿 F"]
    BA --> Anchor["更新位姿、速度和零偏"]
    Anchor --> Predict["IMU 前向传播"]
    IMU --> Predict
    Predict --> I["高频预测位姿 I"]
```

图中 `F` 和 `I` 对应流式程序的异步输出。视觉更新频率取决于图像输入和计算耗时。IMU 以 200 Hz 送入时，预测位姿可按 IMU 节奏输出，两种频率应分开统计。

## 2. 算法与配置

- [跨帧跟踪](src/frontend/hf_direct.cpp)用运动预测缩小搜索范围，在 9×9 图像块上进行零均值归一化互相关、亚像素拟合和反向检查。HF-Net 只处理左图，转动较快或跟踪点不足时提前刷新。此路径不调用 KLT。
- **双目几何**沿标定极线搜索右图。深度不可靠时保留左目观测。启动后的前 8 帧内收集 3 次一致估计，对小偏差额外检查方向与观测散布。补偿在本次跟踪期间冻结，不写回外参文件。
- [滑窗后端](src/backend/sliding_window.cpp)优化重投影误差和 IMU 预积分残差，采用逆深度、LM、首次估计雅可比（FEJ）和 QR 边缘化。图像块匹配用于生成观测，后端不做全窗口光度优化。
- **低速运动**用双目深度、相机杆臂和陀螺转角区分平移与原地慢转。双目和惯性都支持平移时否决静止。已确认平移静止且近点支持原地慢转时，可保留软零速约束，让航向继续变化。该检查无法提供绝对航向参考。
- **IMU 预测**在积分期间遇到视觉状态更新时，最多重算一次。C++ 返回值的 `anchor_timestamp_ns` 可用于计算预测时长。流式 F 和 I 列保持不变。[测试与适用范围](docs/x5/imu-motion.md)

| 参数 | [EuRoC 模板](config/euroc_hf_direct.yaml) | X5 回放 |
|---|---:|---:|
| `frontend.mode` | `hf_direct` | `hf_direct` |
| `frontend.max_features` | 120 | 120 |
| `frontend.direct_interval`，最长刷新间隔（帧） | 3 | 3 |
| `backend.window_size` / `max_gn_iterations` | 5 / 4 | 5 / 4 |
| `backend.max_lm_trials`，每次求解的总尝试次数上限 | 0（沿用原限制） | 3 |
| `backend.hold_confirmed_rest`，确认静止后保持位置 | `false` | `true` |
| `backend.enable_local_map_reproj` / `loop_closure.enabled` | `false` / `false` | `false` / `false` |

本分支保留 `klt`、`hfnet` 和 [`hybrid`](config/euroc_hybrid_default.yaml) 模式。可选的[全局回环](src/loop/pose_graph.cpp)需要带 NetVLAD 全局描述子的完整模型。下列 HF-Direct 结果均关闭回环。

## 3. 实测结果

### X5 + TideSense 板端回放

同一段 95.01 秒、1,943 对双目图像的记录。运动段同步处理所有输入帧，另按原始时间戳异步回放测有效视觉频率。静置指标取放稳后 44 秒的首尾位置差。

| 指标 | 主分支 KLT | HF-Direct `5658187` | HF-Direct `69ff92e` |
|---|---:|---:|---:|
| 运动段有效位姿 / 输入 | 363 / 368 | 364 / 368 | 364 / 368 |
| 同步单帧均值 / P95（ms） | 128.71 / 187.65 | 73.53 / 124.83 | 57.59 / 94.82 |
| 异步有效视觉频率（Hz） | 6.39 | 12.11–12.33 | 16.50–16.56 |
| 静置 44 秒首尾位置差（cm） | 5.012 | 5.244 | 0.270 |

相机输入约 20.44 Hz，板端仍有跳帧。记录没有外部参考轨迹，静置位置差只能反映放稳后的稳定性。[测试方法与延迟分布](docs/x5/README.md) · [逐段数据](docs/x5/replay.csv)

### 双目与慢转更新（`69ff92e` → `fcfd2e5`，x86）

| 输入 | 结果 |
|---|---|
| TideSense 室内抽样，422 对图像 | 跳过启动后，双方都有匹配的 415 帧中，帧内平均绝对纵向残差的中位数从 0.732 降至 0.203 px |
| 合成慢转 4 秒，真实转角 −4.125° / +2.750° | 基线两次均输出 0°，新版在停转时输出 −4.254° / +2.832°。静止并注入陀螺零偏时两版均输出 0° |
| EuRoC 五条开发序列，原标定 | 两版导出的轨迹逐字节相同，均零丢失。光照扰动和断图恢复结果也相同 |
| 同五条序列，统一注入 0.5 px 等效标定偏差 | MH_05 的 30 秒相对位移误差从 24.57 降至 18.19 cm。V1_01 位移略有改善、航向误差增加 0.011°，其余三条不变 |

合成慢转区间单帧均值由 4.21 增至 7.23 ms，新版 P95 为 14.10 ms。以上为本地回放，完整室内路线的定位误差和新版 X5 实时性仍待验证。[实验设计与限制](docs/x5/geometry-heading.md) · [分段误差](docs/x5/geometry-euroc.csv) · [压力测试](docs/x5/geometry-stress.csv)

### 低速运动与 IMU 预测（相对 `4af147c`，x86）

合成双目在 4 秒内横移 40 cm，基线把整段判成静止，新版终点位移误差为 5.42 mm。恢复滑窗求解后，该段单帧 P95 从 10.21 增至 13.13 ms。五条正常 EuRoC 和本机 124 帧实拍的导出位姿保持不变。并发预测复测中，两种接口在视觉更新后与新锚点重算的速度差均从 4.91 mm/s 降为零。新版尚未在板端计时。

[实验方法与限制](docs/x5/imu-motion.md) · [22 组运动对照](docs/x5/imu-motion.csv) · [15 组 EuRoC 回放](docs/x5/imu-regression.csv)

### 远景转动和电梯实验（相对本地 P0，x86）

P1 利用连续两个曝光间隔验证远处的原地慢转。4.5 m 合成纯转的两组虚假位移从 20.99 / 22.29 mm 降至 1.15 / 2.26 mm。7 m 的一个方向航向有回退，10 m 细纹理对照仍有误锁。P2 提供独立的停到停升降量估计和轿厢相对数据包导出，只适用于相机固定在轿厢内的离线实验，不自动修改在线高度。

[测试方法与局限](docs/x5/weak-motion.md) · [远景对照](docs/x5/weak-motion.csv) · [轿厢升降对照](docs/x5/cabin.csv) · [无门视野下的乘梯检测与补偿回放](docs/x5/cabin-shadow.md)

**C++ 在线乘梯实验**默认关闭。`elevator.mode: shadow` 只记录事件，`relative` 在确认后补偿轿厢运动。检测复用 HF-Direct 双目跟踪和 IMU，机器人无需转身看门。模拟直行 1.2 m 后停车 2 s，上下行均在启动后 0.45 s 确认。该模式要求机器人相对轿厢静止，停稳后单独报告升降量，尚未接入世界高度或 RTAB-Map。真实乘梯及 X5 时延仍待验证。

[接入方法、回放结果与限制](docs/x5/cabin-cpp.md) · [直行进梯对照](docs/x5/cabin-cpp-approach.csv) · [弱纹理与遮挡](docs/x5/cabin-cpp.csv) · [普通场景回归](docs/x5/cabin-cpp-euroc.csv)

### 弱纹理停车和起步（本机 x86）

初始化新增固定参考帧的运动检查，稀疏视觉确认首次平移后最多补回 250 ms 的 IMU 积分。20 组合成静止回放的平均位移峰值从 112.73 mm 降至输出精度下的零，首个位姿最晚在 0.55 s 输出。3% 纹理下 10 组 40 cm 横移的首次距离误差均值从 42.89 降至 3.53 mm，仍有 3 组往返终点误差增加。5 条 EuRoC 轨迹保持不变。实拍仅保留中央 8% 或 3% 画面时，新旧两版都无法初始化。

[定位过程与限制](docs/x5/weak-rest.md) · [停车与横移](docs/x5/weak-rest-drive.csv) · [实拍遮罩对照](docs/x5/weak-rest-recording.csv) · [本机计时](docs/x5/weak-rest-timing.csv)

### 匀速开机与动态前景（本机 x86）

HF-Direct 在 IMU 平稳时用多帧双目观测估计初速度，并单独检查画面中有没有分布较广的静止背景。相对上一版，37 组合成匀速横移的三维位移误差均值从 125.10 降至 3.50 mm，20 组静止输出保持一致。冷启动时移动板覆盖 25%、50%、75% 的对照均保持静止，全屏移动板仍造成 24.4 cm 虚假位移。尚未验证真实动态人群和板端时延。

[检测条件、反例与复现](docs/x5/cruise.md) · [匀速与前景回放](docs/x5/cruise.csv) · [停车与实拍对照](docs/x5/cruise-regression.csv) · [普通场景回归](docs/x5/cruise-euroc.csv)

## 4. 编译与运行

### 4.1 获取分支和依赖

```bash
git clone --branch codex/hfnet-direct https://github.com/JakukuR/ruo_vio.git
cd ruo_vio

# Ubuntu 22.04
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libeigen3-dev \
  libopencv-dev libyaml-cpp-dev libfmt-dev libgtest-dev python3-venv
```

另需 **g2o** 和 **Sophus**。确保 CMake 能找到 `g2oConfig.cmake` 和 `sophus/se3.hpp`。使用 ROS 2 Humble 提供的依赖时，先执行 `source /opt/ros/humble/setup.bash`。非标准安装路径可用 `-Dg2o_DIR=...` 和 `-DSOPHUS_INCLUDE_DIR=...` 指定。

### 4.2 x86 · ONNX Runtime

准备 ONNX Runtime C++ SDK（含 `include/` 和 `lib/`）及 HFNet-SLAM 发布版 `original.onnx`。将示例中的路径换成本机路径，以下命令均在仓库根目录运行。[模型校验值与导出说明](docs/hf-direct.md)

```bash
ORT_ROOT=/path/to/onnxruntime-linux-x64
MODEL=/path/to/original.onnx

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ORT_ROOT"
cmake --build build -j 3

python3 -m venv build/py
source build/py/bin/activate
python3 -m pip install numpy==1.26.4 onnx==1.17.0 onnxruntime==1.23.2 \
  scipy PyYAML opencv-python-headless==4.10.0.84
python3 scripts/export_hfnet_local.py "$MODEL" build/hfnet-local.onnx

R680_TEST_HFNET_MODEL="$MODEL" R680_TEST_HFNET_LOCAL="$PWD/build/hfnet-local.onnx" \
  ctest --test-dir build --output-on-failure -j 2
```

脚本生成带纹理的平面、双目图像和含噪 IMU，无需数据集即可检查慢转和静止行为。添加 `--motion` 可测试残余加速度偏置、缓慢横移和边转边移，输出停下时与再次静置后的三维位移误差。

```bash
python3 scripts/replay_slow_yaw.py --runner build/vio_las2_runner \
  --model build/hfnet-local.onnx
```

### 4.3 RDK X5 · hbDNN

板端安装 Horizon DNN SDK 后，CMake 检测到 `dnn/hb_dnn.h` 和 `libdnn.so` 时会编译 [BPU 后端](src/loop/hfnet_bpu.cpp)。板端运行使用已编译的 `.bin` 模型。[X5 导出脚本](scripts/export_hfnet_x5_local.py)生成量化前的 ONNX 图，仍需使用板端对应的工具链转换。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
```

复制 [EuRoC 模板](config/euroc_hf_direct.yaml) 为 `direct_x5.yaml`，替换为本机**校正后**的左右相机参数、分辨率、相机到 IMU 外参、时间偏移及 IMU 噪声参数。在已有的 `backend` 段中加入以下两行以复现板端配置。

```yaml
  max_lm_trials: 3
  hold_confirmed_rest: true
```

### 4.4 EuRoC 单序列回放

在第 4.2 节的环境中使用 EuRoC 原始标定。设置 `MAV` 指向包含 `cam0`、`cam1` 和 `imu0` 的目录。真值仅在第二步离线评估时读取。

```bash
MAV=/path/to/EuRoC/V1_01_easy/mav0
build/r680_vio_euroc_runner config/euroc_hf_direct.yaml "$MAV" build/v1_01.tum \
  --hfnet-model build/hfnet-local.onnx --rng-seed 42
python3 scripts/eval_euroc_ate.py build/v1_01.tum \
  "$MAV/state_groundtruth_estimate0/data.csv" --diagnostics
```

本机使用上述命令回放 V1_01 时，日志显示 `Processed 2912 frames, valid=2842, lost=0`，初始化耗时 3.5 秒。可用这组数据检查输入是否完整。

该示例使用仓库模板的默认求解设置。复现第 3 节的 x86 分段对照时，请保留 EuRoC 标定，只加入第 4.3 节的两项后端参数，按[分段分析方法](scripts/vio_stage_analysis.py)评估。

### 4.5 TideSense 流式输入与回放

[流式程序](apps/vio_las2_runner.cpp)从标准输入读取二进制包，位姿写入标准输出，日志写入标准错误。先用同步模式逐帧检查跟踪。以下示例需要准备对应相机的配置、模型、静态偏置和录制包。

```bash
build/vio_las2_runner direct_x5.yaml hfnet_320x200.bin tidesense_imu_bias.yaml \
  --threads 3 < sensor.packets > poses.txt
```

实时接入时加 `--async-imu-odom`。异步模式默认只保留最新待处理图像，直接重定向文件会以读取速度送包。测实时频率时应按采集时间戳送包。加 `--no-drop` 会等待队列空闲，可能增加延迟。

<details>
<summary>输入包与输出字段</summary>

小端紧凑排列。普通包依次包含 12 字节包头 `int64 timestamp_ns, uint32 num_imu`、若干 56 字节 IMU 样本 `int64 timestamp_ns, double wx, wy, wz, ax, ay, az`、左右各一张 W×H 的 8 位灰度图。角速度用 rad/s，加速度用 m/s²。

异步模式支持将 `num_imu` 的最高位置 1，低 31 位为 IMU 样本数，此时包尾不带图像。可用 `0x80000001` 逐个发送 IMU 样本，图像到达时再发送计数为 0 的普通双目包。

```text
I stamp_ns odom_pose(7) map_pose(7) vx vy vz
F fid stamp_ns done_ns valid state tracked stereo odom_pose(7) map_pose(7) loops local_map_matches vio_ms
```

同步输出使用相同的视觉字段，省略开头的 `F`。位姿顺序为 `x y z qx qy qz qw`，坐标系重力对齐、+Z 朝上。请先检查 `valid` 再使用位姿。采集时间戳和本机单调时钟 `done_ns` 可能使用不同时间基准。

</details>

## 5. 代码与实验索引

| 主题 | 入口 |
|---|---|
| C++ 集成 | [系统接口](include/r680_vio/vio_system.hpp) · [双速率调度](src/vio_system.cpp) · [配置定义](include/r680_vio/common/config.hpp) · [构建选项](CMakeLists.txt) |
| RTAB-Map | 设置 `-DRTABMAP_ROOT=/path/to/rtabmap` 并准备依赖后构建[离线建图](apps/rtabmap_runner.cpp)和[实时程序](apps/live_runner.cpp) |
| 分环节定位漂移 | [阶段分解](docs/vio-stage-audit.md) · [关键帧与因子](docs/vio-factor-audit.md) · [IMU 传播](docs/vio-propagation.md) · [速度更新](docs/vio-velocity.md) · [航向与 KLT 对照](docs/vio-heading.md) |
| 泛化与一致性 | [六条 EuRoC 留出序列](docs/euroc-blind.md) · [冻结版本清单](docs/euroc-blind-lock.json) · [EuRoC 与 TUM VI 外部检验](docs/euroc-joint.md) · [观测不确定度](docs/joint-diagnostics.md) |
| 直接法早期实验 | [前端设计](docs/hf-direct.md) · [抗扰动](docs/robust-vio.md) · [自适应权重](docs/adaptive-vio.md) · [局部地图与亚像素](docs/direct-map.md) |
| 后端候选方案 | [远点与跨帧续接](docs/backend-geometry.md) · [高度与尺度](docs/metric-consistency.md) · [自适应位移修正](docs/adaptive-revisions.md) |

历史报告中的 9.02、7.67 和 6.84 cm 是三个冻结版本在五条开发序列上的平均 ATE。6.84 cm 版本在六条留出序列上出现回退，因此保留为[独立实验配置](config/euroc_hf_direct_adaptive.yaml)。各报告的参数、模型和提交以对应实验记录为准。
