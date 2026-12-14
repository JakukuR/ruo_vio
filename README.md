# ruo_vio

**宿主方向与图像块协方差实验**　[EuRoC 全量回归与 TUM VI 外部检验](docs/euroc-joint.md) · [一致性与观测误差](docs/joint-diagnostics.md) · 组合版未通过精度和鲁棒性检查，保留原配置。

**EuRoC 冻结评测**　[六条留出序列的结果与过拟合分析](docs/euroc-blind.md) · [54 次回放数据](docs/euroc-blind-metrics.csv) · [版本锁定清单](docs/euroc-blind-lock.json)

**自适应位移修正**　[五条开发序列平均 ATE 6.84 cm、消融与扰动回归](docs/adaptive-revisions.md) · [逐条数据](docs/adaptive-revisions-metrics.csv) · [独立配置](config/euroc_hf_direct_adaptive.yaml)

**高度与尺度一致性**　[五条序列、消融与扰动回归](docs/metric-consistency.md) · [逐条数据](docs/metric-consistency-metrics.csv) · [独立配置](config/euroc_hf_direct_metric.yaml)

**后端几何实验**　[远点深度加权与跨关键帧续接](docs/backend-geometry.md) · [逐条数据](docs/backend-geometry-metrics.csv) · [独立配置](config/euroc_hf_direct_backend.yaml)

**局部地图与亚像素精修实验**　[五条序列与扰动回归](docs/direct-map.md) · [逐条数据](docs/direct-map-metrics.csv) · [独立配置](config/euroc_hf_direct_map.yaml)

**自适应 VIO**　[五条正常序列、抗扰动回归与消融实验](docs/adaptive-vio.md) · [完整指标](docs/adaptive-vio-metrics.csv) · [独立计时](docs/adaptive-vio-timing.csv)

**抗扰动实验**　[四条 EuRoC 序列与消融结果](docs/robust-vio.md) · [逐次数据](docs/robust-vio-metrics.csv) · [生成可复现的 IMU 与动态前景扰动](scripts/make_vio_stress.py)

**无 KLT 入口**　[复现说明、实测与局限](docs/hf-direct.md) · [EuRoC 参数](config/euroc_hf_direct.yaml) · [直接匹配前端](src/frontend/hf_direct.cpp)

使用 `frontend.mode: hf_direct` 启用 HF-Net 局部描述子、双向归一化图像块匹配和五关键帧滑窗。下方的 Hybrid 架构图与既有板端数据属于原方案。

面向嵌入式机器人（RDK X5 / ARM64 / x86）的 **C++20 双目惯性里程计与全局闭环 SLAM 核心库**（Stereo-Inertial VIO + Dual-Rate 200 Hz Odometry + Local-Map Micro-Loop + Async HF-Net/g2o Loop Closure）。

设计参考 **Project Aria SLAM / VINS / MSCKF / FAST-LIVO-RS** 的工程与数学思路：在消费级小基线双目与低成本 MEMS IMU 上实现 **200 Hz 低延迟里程计**、抗光照突变/弱纹理、抗特征身份漂移（Host-SE(2) 锚定光流 + 局域地图微闭环），并原生支持 **RDK X5 Horizon BPU (`hbDNN`)** 与 **ONNX Runtime** 两种神经特征加速后端。

---

## 1. 系统架构（Architecture）

```mermaid
flowchart LR
    subgraph INPUT ["Sensor Input (Stereo + 200 Hz IMU)"]
        IMU["200 Hz IMU Samples"]
        ST["Stereo Gray Frames"]
    end

    subgraph FAST ["Fast Path (Main Thread, 200 Hz, Lock-Free of BA)"]
        PUSH_IMU["PushImu() + Time-Offset Align"]
        PRED["PredictLatestOdometry()\nIMU Preintegration from Latest Anchor"]
        ODOM200["200 Hz Odom Output ('I' line)\nT_odom_c0 + T_map_c0 + Velocity"]
    end

    subgraph VISUAL ["Visual-Inertial Pipeline (Async Stereo Worker)"]
        FE["Hybrid Frontend (cv::parallel_for_)\n• Gyro-Compensated KLT + Exposure Comp\n• Host-Frame SE(2) Anchored IC-KLT\n• Stereo Cycle Check (1.0 px)\n• Async HF-Net Keypoint Supplement"]
        LMAP["Short-Term Local-Map Micro-Loop\n• 8x6 Spatial Bucketing + ZNCC >= 0.84\n• Bearing-Ray PnP RANSAC + IMU Gate"]
        BE["Sliding Window Backend (LM + ID + FEJ)\n• Inverse-Depth Landmarks\n• Householder QR Jacobian-Domain Marginalization\n• Local-Map Huber Anchors (current KF only)\n• Rolling-Shutter Row Projection & Accel KF"]
        GUARD["Safety Guard & Motion/Static Initializer\n• IMU Shock/Saturation & 3-Layer Dynamic Rej\n• ZARU / Standstill Guard & Relocalization"]
    end

    subgraph LOOP ["Async Global Loop Closure Thread"]
        HF["HF-Net (C++ BPU hbDNN / ONNX Runtime)\n320x200 NetVLAD + Local Descriptors"]
        PG["Geometric Verification + g2o 6-DoF PoseGraph\n(Gravity-Tilt Gate + Temporal Consistency)"]
    end

    IMU --> PUSH_IMU --> PRED --> ODOM200
    PUSH_IMU -.-> BE
    ST --> FE --> BE
    BE -->|"Snapshots (obs>=3, reproj<1.2px)"| LMAP
    LMAP -->|"Top-10 Verified Anchors"| BE
    BE --> GUARD
    GUARD -.->|"Updates Anchor (t_w_b, v, bias, t_map_odom)"| PRED
    GUARD -->|"Keyframes"| HF --> PG
    PG -.->|"Updates T_map_odom"| GUARD
```

### 目录结构

```text
ruo_vio/
├── CMakeLists.txt                      # C++20 构建；自动探测 RDK X5 hbDNN，可选 ORT / RTAB-Map
├── include/r680_vio/
│   ├── vio_system.hpp                  # 顶层 StereoInertialVio 与 200 Hz PredictLatestOdometry 接口
│   ├── common/                         # types.hpp / config.hpp / camera_model.hpp (Pinhole/Kannala-Brandt)
│   ├── imu/                            # preintegrator.hpp (流形 IMU 预积分 + 噪声/零偏雅可比)
│   ├── frontend/                       # optical_flow.hpp / hfnet_frontend.hpp / edge_aligner.hpp
│   ├── backend/                        # initializer.hpp / sliding_window.hpp / safety_guard.hpp
│   └── loop/                           # feature_net.hpp / onnx_backend.hpp / pose_graph.hpp
├── src/
│   ├── vio_system.cpp                  # 双速率主控、局域微闭环调度、重定位与恢复状态机
│   ├── frontend/                       # 多核并行光流、Host-SE(2) 模板匹配、Hybrid HF-Net 前端
│   ├── backend/                        # 滑窗 LM+ID+FEJ 优化器、Householder QR 边缘化、安全门控
│   └── loop/
│       ├── hfnet_bpu.cpp               # RDK X5 原生 C++ Horizon BPU (hbDNN) 推理后端 (~12.9 ms)
│       ├── hfnet_model.cpp             # 统一后端加载器（自动路由 BPU / ORT）
│       ├── onnx_backend.cpp            # x86 / ARM ONNX Runtime 推理后端
│       └── pose_graph.cpp              # 异步 NetVLAD 检索 + PnP 验证 + g2o 6-DoF 位姿图优化
├── apps/
│   ├── vio_las2_runner.cpp             # ★ 生产级双速率流式 Runner（200 Hz 'I' + 异步 'F' + REP-103 Z-up）
│   ├── euroc_runner.cpp                # EuRoC / TUM-VI 离线数据集评测 CLI
│   ├── rtabmap_runner.cpp              # 可选 RTAB-Map 联合离线建图 Runner
│   └── live_runner.cpp                 # 可选 RTAB-Map 实时 Runner
├── live/                               # TideSense 实机双目校正与二进制封包适配器
├── config/                             # 默认 YAML（euroc_hybrid_default.yaml / ov9281 / d455 等）
├── scripts/                            # EuRoC ATE 评测、消融实验、轨迹绘图与数据转换脚本
├── docs/                               # phase1-lm.md / phase23.md 阶段设计记录
└── tests/                              # 10 套 GoogleTest 单元与集成测试
```

---

## 2. 核心算法详解（Algorithms）

### 2.1 前端：抗身份漂移的混合视觉前端（Hybrid Frontend）
1. **陀螺仪补偿 + 曝光补偿 KLT（`src/frontend/optical_flow.cpp`）**
   - 利用帧间 IMU 积分旋转 $R_{c_{\text{curr}}, c_{\text{prev}}}$ 预测特征初值，大幅提升快速转弯跟踪率；
   - 引入仿射光照/曝光增益补偿，抑制明暗突变场景（LightStress / 室内开关灯）的跟踪丢失；
   - 全流程通过 `cv::parallel_for_` 确定性并行（时间跟踪、Host-SE(2)、双目匹配、环检、70 网格补点），RDK X5 ARM64 上前端耗时下降 **42%+**。
2. **Host-Frame SE(2) 锚定 IC-KLT（消除 KLT 特征身份漂移）**
   - 针对传统帧间 KLT 逐帧累积漂移（Feature Identity Drift）的原理性缺陷，特征首次建链时在宿主关键帧提取局部模板，并在后续跟踪帧用旋转预测 + 逆向组合（Inverse Compositional）SE(2) 直接与宿主帧模板对齐校验，剔除缓慢滑移的劣质轨迹。
3. **双目双向循环一致性检验（Stereo Cycle Check）**
   - 左→右追踪后再做右→左回追，闭环误差超过阈值（默认 `1.0 px`）直接剔除，杜绝外点深度污染三角化。
4. **异步神经网络特征补点（Hybrid HF-Net）**
   - 按周期异步调用 HF-Net（X5 BPU 仅 `12.9 ms`）在弱纹理区域补充神经关键点，并复用同一份 NetVLAD 全局描述子给闭环与重定位模块，实现“一次推理、前端 + 闭环 + 重定位三用”。

### 2.2 后端：滑窗非线性优化与局域微闭环（Sliding Window Backend）
1. **Levenberg-Marquardt + 逆深度 + 真雅可比域 Householder QR FEJ 边缘化（`src/backend/sliding_window.cpp`）**
   - 路标采用宿主关键帧逆深度参数化（Inverse Depth），天然兼顾近处与远处特征；
   - 边缘化采用 Householder QR 在真雅可比域直接消元，并严格实施 **FEJ（First-Estimates Jacobian）**，保证 4-DoF 不可观零空间（全局平移 + 偏航）不引入虚假信息；
   - 结合 **FAST-LIVO-RS** 启发：支持滚动快门逐行曝光时间投影、曝光中点对齐与基于线/角加速度的自适应关键帧触发。
2. **短期局域地图微闭环（Short-Term Local-Map Micro-Loop）**
   - 缓存近期滑窗外高置信度路标快照（`kf_obs_count >= 3` 且 `mean_reproj_px < 1.2 px`），当相机重新扫回视野（间隔 $\ge$ 窗口长度，排除短暂 KLT 闪烁）时，通过 `8×6` 空间分桶 + 宿主模板 `ZNCC >= 0.84` + 归一化射线 PnP RANSAC（`1.8 px`）+ IMU 一致性验证，取前 10 个内点生成重投影因子；
   - **关键数值隔离**：局域地图 Huber 因子**仅作用于当前最新关键帧 `window_.back()`，且明确不写入 Householder QR 边缘化先验**，彻底避免锁死 4-DoF 规范自由度导致的轨迹畸变。
3. **IMU 鲁棒性与安全门控（`src/backend/safety_guard.cpp`）**
   - 支持静止初始化与运动中立体惯性初始化（Motion-in-Progress Init）；
   - 解耦旋转/平移 Huber 核、加速度计零偏可观性门控、冲击/饱和检测、抗手持晃动 ZARU 静止保护与 3 层动态外点剔除；
   - 视觉退化或短暂失锁时自动进入 `Degraded / Reloc` 状态，依靠最近关键帧与 HF-Net 特征平滑恢复。

### 2.3 双速率 200 Hz 里程计与异步全局闭环
- **双速率解耦（`StereoInertialVio::PredictLatestOdometry` + `apps/vio_las2_runner.cpp --async-imu-odom`）**：
  - 主线程实时接收 200 Hz IMU，仅轻锁 `imu_mutex_` 从最新视觉锚点前向积分输出 **200 Hz 里程计**（永远不被后端 BA 阻塞）；
  - 后台线程异步消费最新双目帧并刷新视觉锚点与 `T_map_odom`；
  - 输出统一到 **ROS REP-103 重力对齐 `+Z` 朝上** 坐标系（仅去初始 `yaw0` 与平移，严格保留重力方向）。
- **异步全局闭环（`src/loop/pose_graph.cpp`）**：
  - NetVLAD 检索候选帧 → 局部描述子比率检验 + 3D-2D PnP RANSAC → 重力倾角一致性与时间一致性双重验证 → g2o 6-DoF PoseGraph 优化更新 `T_map_odom`。

---

## 3. 实测基准（Benchmarks）

### 3.1 EuRoC MAV 数据集（ATE RMSE，SE(3) 对齐）

| 序列 | 模式 | ATE RMSE | 说明 |
|---|---|---:|---|
| `V1_01_easy` | KLT + Host-SE(2) + LM/ID/FEJ + Local-Map | **5.75 cm** | 较无局域微闭环 (`5.85 cm`) 进一步收敛 |
| `V1_03_difficult` | KLT + Host-SE(2) + LM/ID/FEJ + Local-Map | **8.08 cm** | 高动态强旋转序列 |
| `V1_03_difficult` | Hybrid (HF-Net) + Local-Map | **8.30 cm** | 较早期基线 (`8.88 cm`) 显著提升 |
| `V1_03` LightStress | Hybrid (HF-Net) + 曝光补偿 KLT | **11.61 cm** | `2139 / 2149` 有效跟踪（极端明暗突变） |

### 3.2 RDK X5 实机室外/室内长距离实测（TideSense 7.5 cm 基线双目 + 200 Hz IMU）

[HF-Direct 板端回放与配置](docs/x5/README.md)记录了同一段手持运动的异步输出频率、放稳后的漂移，以及限制 LM 重试次数对 EuRoC 相对误差的影响。

- **129.4 m 连续 150.2 s 办公楼大圈实测**（同时与 BPU DStereo V2.7 + RTAB-Map 并发运行）：
  - 里程计输出速率：**`202.4 Hz`**（`30,359` 帧，零断流）
  - 129.4 m 纯开环首尾闭合误差：**`0.84 m`（`0.65%` 漂移）**，SE(3) 对齐 RMSE `0.51 m`，尺度 `0.9932`，高度 Z 漂移 `0.15 m`
  - 闭环触发：**6 次** BPU HF-Net + g2o 全局闭环 + **201 次**局域微闭环（HF-Net 单次 BPU 推理 **`12.9 ms`**）

---

## 4. 快速部署与测试（Build, Test & Deploy）

### 4.1 依赖安装（Ubuntu 22.04 · x86_64 或 ARM64）

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libeigen3-dev libopencv-dev libyaml-cpp-dev libfmt-dev libgtest-dev \
  libg2o-dev   # 或 ROS 2 Humble 下安装 ros-humble-libg2o
```

> **Sophus**（仅头文件）：若 `/usr/include/sophus/se3.hpp` 不存在，可安装 `ros-humble-sophus` 或从上游克隆 Sophus 头文件至 `/usr/local/include/sophus`（也可通过 `-DSOPHUS_INCLUDE_DIR=...` 指定）。

---

### 4.2 x86_64 开发机编译与单元测试

```bash
git clone git@github.com:JakukuR/ruo_vio.git
cd ruo_vio

# 1) 基础编译（纯 CPU / KLT 模式，零额外 SDK）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) 运行全部 10 套 GoogleTest 单元与集成测试
ctest --test-dir build --output-on-failure
```

如需启用 **ONNX Runtime HF-Net 推理**（x86 跑 Hybrid 模式与神经网络闭环）：

```bash
cmake -S . -B build-ort -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64
cmake --build build-ort -j
ctest --test-dir build-ort --output-on-failure
```

---

### 4.3 RDK X5 (ARM64 + Horizon BPU `hbDNN`) 编译与测试

当板端已安装 Horizon BPU SDK（`/usr/include/dnn/hb_dnn.h` 与 `libdnn.so`）时，CMake **自动探测并编译 `src/loop/hfnet_bpu.cpp`**，无需额外参数：

```bash
source /opt/ros/humble/setup.bash   # 若使用 ROS 2 的 libg2o / RTAB-Map
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/ros/humble
cmake --build build -j 4

# 运行单元测试（传入板端 HF-Net BPU 模型可顺带测 BPU 推理通路）
R680_TEST_HFNET_MODEL=/path/to/hfnet_320x200.bin \
  ctest --test-dir build --output-on-failure
```

---

### 4.4 离线数据集评测（EuRoC MAV）

```bash
# 已按 4.2 启用 ONNX Runtime，Python 环境需安装 onnx、onnxruntime、numpy
python3 scripts/export_hfnet_local.py /path/to/original.onnx build/hfnet-local.onnx
MAV=/path/to/EuRoC/V1_01_easy/mav0
./build/r680_vio_euroc_runner config/euroc_hf_direct.yaml "$MAV" /tmp/v1_01_traj.tum \
  --hfnet-model build/hfnet-local.onnx --rng-seed 42
python3 scripts/eval_euroc_ate.py /tmp/v1_01_traj.tum "$MAV/state_groundtruth_estimate0/data.csv"
```

---

### 4.5 生产级双速率流式 Runner（`vio_las2_runner`）

`vio_las2_runner` 通过 `stdin` 接收二进制双目 + IMU 流，并在异步模式下向 `stdout` 输出 **IMU 预测 `I` 行**与 **视觉更新 `F` 行**（均已对齐到重力 `+Z` 朝上的 REP-103 坐标系）：

```bash
./build/vio_las2_runner \
  config/euroc_hybrid_default.yaml \
  /path/to/hfnet_320x200.bin \
  /path/to/imu_bias.yaml \
  --threads 3 \
  --async-imu-odom \
  --enable-loop \
  --loop-min-gap 25 \
  --dump-opt-traj /tmp/opt-traj.txt \
  < sensor.packets
```

- **二进制输入包格式（Little-Endian）**：`PacketHeader { int64 ts_ns; uint32 num_imu; }` + `num_imu × { int64 ts_ns; double wx, wy, wz, ax, ay, az; }` + `left_gray (W×H u8)` + `right_gray (W×H u8)`。
- 使用 `--async-imu-odom` 时，可将 `num_imu` 的最高位置 1，低 31 位存样本数，后面只发 IMU 样本，省略两张图。单样本即时发送使用 `0x80000001`，图像到达时再发计数为 0 的普通双目包。每 50 ms 打包 10 条 IMU 会造成输出突发。
- **双速率输出格式**：
  - `I <stamp_ns> <ox oy oz oqx oqy oqz oqw> <mx my mz mqx mqy mqz mqw> <vx vy vz>`（基于连续 IMU 的前向预测，实际节奏取决于上游送包和调度）
  - `F <fid> <stamp_ns> <done_ns> <valid> <state> <tracked> <stereo> <odom_pose(7)> <map_pose(7)> <loops> <local_map_matches> <vio_ms>`（异步双目 VIO 更新）

---

## 5. 关键配置参数说明（`config/euroc_hybrid_default.yaml`）

| 参数路径 | 默认值 | 作用 |
|---|---|---|
| `frontend.mode` | `hybrid` | `hf_direct`（无 KLT）、`hfnet`、`klt` 或 `hybrid` |
| `frontend.enable_host_anchored_klt` | `true` | 开启宿主帧 SE(2) 锚定 IC-KLT，抑制长程特征身份漂移 |
| `frontend.stereo_cycle_max_px` | `1.0` | 双目双向环检阈值（像素），过滤错误视差 |
| `frontend.enable_exposure_comp_klt` | `true` | 开启帧间曝光补偿，提升明暗突变鲁棒性 |
| `backend.enable_lm` / `inverse_depth` / `fej` | `true` | LM 阻尼 + 逆深度参数化 + FEJ Householder QR 边缘化 |
| `backend.enable_local_map_reproj` | `true` | 开启短期局域地图微闭环（`local_map_query_stride` 控制抽帧频率） |
| `backend.window_size` / `max_gn_iterations` | `8` / `6` | 滑窗大小与最大迭代次数（RDK X5 实时建议 `6` / `4` 或 `5` / `3`） |
