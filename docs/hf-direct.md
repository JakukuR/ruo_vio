# HF-Net 双目直接匹配与小滑窗 VIO

> 下文的数据对应提交 `8f7a94c`。当前 EuRoC 配置已启用尖峰抑制、陷波与运动一致性检查。后续变更见[抗扰动实验](robust-vio.md)和[自适应视觉与惯性权重](adaptive-vio.md)。

这套实现适用于有硬同步双目、IMU 和相机标定的设备。入口是 [hf_direct 配置](../config/euroc_hf_direct.yaml)。原有 `klt`、`hybrid`、`hfnet` 三种模式保留，已有设备配置不会自动切换。下文数据仅来自 x86 CPU 回放。

## 快速复现

按 [README](../README.md) 安装 C++ 依赖，准备 HFNet-SLAM 发布版的 `original.onnx` 和 ONNX Runtime C++ SDK。本次使用的原模型 SHA-256 为 `354a23f9c28b75ea9056a8eb5586e3b13191426521fd3f5556e5bfd670fc39b5`。权重不随代码分发。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ORT_ROOT"
cmake --build build -j4
python3 -m pip install numpy==1.26.4 onnx==1.17.0 onnxruntime==1.23.2
python3 scripts/export_hfnet_local.py "$MODEL" build/hfnet-local.onnx
R680_TEST_HFNET_MODEL="$MODEL" R680_TEST_HFNET_LOCAL="$PWD/build/hfnet-local.onnx" \
  ctest --test-dir build --output-on-failure
python3 scripts/benchmark_hf_direct.py build/hfnet-local.onnx build/results \
  "$EUROC/V1_01_easy/mav0" "$EUROC/V1_03_difficult/mav0" "$EUROC/V2_02_medium/mav0" --stress
```

`MODEL` 指向完整 ONNX，`EUROC` 指向 [EuRoC](https://projects.asl.ethz.ch/datasets/euroc-mav/) 数据集根目录。脚本保留每次运行的 TUM 轨迹、日志和 CSV。增加 `--baseline /path/to/old/r680_vio_euroc_runner --full-model "$MODEL"` 可对比原仓库 `bfaef44` 的两个前端。单条轨迹的调用示例在 README 第 4.4 节。

## 观测如何进入滑窗

1. [直接匹配前端](../src/frontend/hf_direct.cpp) 在左图上运行 HF-Net，使用足够分散的局部描述子建立轨迹。最长间隔为 3 帧。旋转大、活跃轨迹不足或当前帧直接匹配突然失效时提前刷新。跳帧期间保留每条轨迹上一次确认的描述子。模型缺失会返回错误。
2. IMU 积分给出相对旋转。对已有双目深度的点，再用速度和相机相对 IMU 的杆臂预测平移。候选经过余弦相似度、双向最近邻和距离比值筛选。预测只用于找点。新旧图像块进行 9×9 零均值归一化互相关搜索、二维二次曲面亚像素拟合、参考模板和反向一致性检查。PnP RANSAC 与极线检验负责剔除离群点。没有调用 KLT。
3. 右图不跑网络。在标定模型投影出的极线上分段搜索，通过峰值唯一性、双向检查、三角化和重投影门限后才产生深度。失败时保留单目观测。倒装右相机使用临时旋转图像，保留输入数据。
4. 启动时最多检查 8 帧。每帧需要至少 20 对候选，至少 70% 对绕基线的小转角估计一致，累计 3 组稳定估计才允许冻结补偿。只修正大于 0.75 像素且不超过 `min(stereo_epipolar_px, 3)` 的系统偏差。设置 `frontend.stereo_epipolar_px: 0` 可关闭这一步。右侧观测先映射回标称相机坐标系再进入优化，不写回标定文件。此项无法校正时间不同步、基线尺度或任意外参误差。
5. [滑窗后端](../src/backend/sliding_window.cpp) 保留 5 个关键帧，使用逆深度、FEJ、LM 和 IMU 预积分。图像块相关性差时提高该点的观测噪声。该权重是经验值。后端优化几何重投影残差，未实现全窗口光度 BA。边缘模板仅在需要对齐时从上一关键帧缓存计算。现有 KLT 模板微闭环在新配置中关闭。

## 回放结果

[逐次数据](hf-direct-metrics.csv) 中的 ATE 使用 SE(3) 刚体对齐，不拟合尺度，最近时间戳相差小于 20 ms。RPE 取相距 10 帧且时间差为 0.5 s 的连续有效位姿，在起始 IMU 坐标系比较相对位移，真值时间误差不超过 3 ms。统计的是开环里程计，未使用全局闭环或真值初始化。

| 序列 | 原 KLT ATE cm | 原 HF-Net 含 KLT ATE cm | hf_direct ATE cm | 原 HF-Net → hf_direct 半秒平移 RPE RMSE mm | 新版有效帧 / 总帧 |
|---|---:|---:|---:|---:|---:|
| V1_01 easy | 5.78 | 5.88 | 5.66 | 22.69 → 22.39 | 2842 / 2912 |
| V1_03 difficult | 7.79 | 8.12 | 7.68 | 17.34 → 16.99 | 2139 / 2149 |
| V2_02 medium | 8.45 | 7.85 | 8.70 | 8.77 → 7.61 | 2338 / 2348 |
| V1_03 合成光照 | 4 段，失跟 195 帧 | 11.66 | 10.80 | 17.76 → 17.01 | 2139 / 2149 |

四行新版结果在初始化后均无失跟。V1_01 初始化用时 3.5 s，其余 0.5 s。光照试验使用仓库的 `--light-stress`，从第 100 帧起每 25 帧轮换正常、暗场聚光、过曝和反色。各场景都使用同一份参数。原 KLT 和原 HF-Net 以原 Hybrid 配置关闭混合补点后运行，HF-Net 另指定 `--frontend hfnet`。新版同时调整了前端、窗口、观测权重和边缘提取时机。表中差异反映整套方案的表现，不能单独归因于移除 KLT。

V2_02 是在 V1 上选定参数后加入的跨房间检查。初次运行 ATE 为 14.31 cm，双目匹配率只有 16.8%。独立 ORB 匹配显示校正后左右图的纵坐标差中位数约 −1.87 px。加入启动补偿后双目匹配率达到 76.7%，半秒平移误差中位数由原 HF-Net 的 7.22 mm 降到 6.06 mm，整段 ATE 仍高 0.85 cm。开发过程使用了这条序列，最终表格不能视为独立盲测。

### 计算成本

平台为 Core i9-13900H、GCC 13.2、Release、OpenCV 4.5.4、ORT 1.23.2，输入 752×480，网络 320×200，ORT 两线程，OpenCV 随机种子 42。V1_03 计时在逻辑核 0–3 上顺序执行。统计范围是 runner 中的同步视觉更新，不含读取图片、模型加载或上游排队。CSV 其余各行含并行回放，仅供记录。

| V1_03，2149 帧 | 网络调用 | 平均 ms | P50 ms | P99 ms |
|---|---:|---:|---:|---:|
| 原 HF-Net 含 KLT | 2149 | 35.44 | 35.81 | 48.60 |
| hf_direct | 819 | 9.67 | 7.45 | 34.75 |

新版平均单帧耗时减少 72.7%。推理帧的耗时明显高于仅匹配帧，实时部署应同时关注尾部延迟。两次相同配置的 V1_03 轨迹 SHA-256 一致。

### 遮挡、恢复与预测

- 单独在 V1_03 使用 `--blackout-range 800 820`，即第 800–819 帧左右图全黑。未启用短时续接时，重定位超时，轨迹分成两段。启用后第 820 帧重新建点，第 821 帧恢复有效输出，共 21 帧无效，单段完成。此次 `inertial_restarts=1`、`reloc_successes=0`。遮挡期间仍可能积累漂移，不用缺失区间后的 ATE 证明定位更准。
- 恢复优先查找局部地标、最近有效关键帧的 HF-Net 描述子、可用的全局地图和 ORB。找不到重叠场景时，新配置允许在连续 IMU 支持下短时延续。恢复后的两帧需通过新双目点 PnP，至少 24 个内点、内点比例 ≥70%，并通过 IMU 相对运动检验。重建窗口时保留传播的速度。将 `guard.direct_restart_horizon_s` 设为 0 可禁用续接，最大允许 1.5 s。
- [流式 runner](../apps/vio_las2_runner.cpp) 在 `--async-imu-odom` 下接受独立 IMU 包。沿用旧协议仍会成批收到位姿。新协议见 README 第 4.5 节。预测按时间插值，在 IMU 断档或超过传播时限时停止输出。
- 使用 V1_03 前 100 帧按原始时钟送包，旧协议与独立包的输出时间戳间隔中位数均为 5 ms。实测到达间隔 P99 分别为 50.07 ms 和 5.25 ms。测试包含主机调度与管道开销，不能保证板端硬实时。复现时先安装 Python OpenCV，然后分别带与不带 `--split` 运行下列命令。

```bash
python3 scripts/replay_imu_cadence.py build/vio_las2_runner config/euroc_hf_direct.yaml \
  build/hfnet-local.onnx "$EUROC/V1_03_difficult/mav0" --split
```

## 模型和板端部署边界

[局部模型导出器](../scripts/export_hfnet_local.py) 从计算图裁掉 NetVLAD 分支，保留分数图及 256 维局部描述子。原始文件 132,238,602 字节，裁剪后 1,996,179 字节。三张固定随机输入的两个输出与原图最大绝对差均为 0。没有重新训练、蒸馏或降低局部特征维度。文件体积变化不能直接换算成推理加速倍数。

本配置默认关闭全局闭环。开启 `--enable-loop` 须使用原始三输出模型。全局描述子只在实际推理的图像上可用，其他关键帧仍提交里程计约束。闭环特征库按 `loop_closure.max_database_frames` 留存最近 600 条记录，0 表示不限制。更早地点的检索能力会下降。该上限不覆盖位姿图节点或轨迹。完整模型在 V1_03 前 380 帧的闭环通路测试有 135 次推理，0 次推理失败，未形成闭环。

RDK X5 支持沿用原三输出 `.bin`，也添加了双输出 `detector`、`local` 的读取路径。后者需要实际编译专用模型。在项目根目录可先生成固定输入的浮点图。准备代表目标相机光照和纹理的标定图，每个文件为连续存储的 320×200 float32 灰度像素，取值 0–255，放在 `./cal`。

```bash
python3 scripts/export_hfnet_x5_local.py build/hfnet-local.onnx hfnet-x5-local.onnx
# 在安装 X5 OE 工具链的环境中运行
hb_mapper makertbin --config config/hfnet_x5_local_ptq.yaml --model-type onnx
```

X5 浮点图导出后为 1,976,972 字节。脚本对三组输入检查归一化前的原始输出经解码后的描述子和保留峰值。当前环境没有 hbDNN SDK、hb_mapper 或 X5 硬件，未编译 BPU 分支，未验证量化后的一致性、模型布局和板端延迟。实际部署需使用设备自身的内参、外参、噪声和时间偏移。不能直接把 EuRoC 标定用于实机。

## 相关工作及采用范围

- [Does Robust VIO Need More Learning?](https://arxiv.org/abs/2607.17956) 用学习模型提出双目候选，再由几何和不确定性筛选。本实现让 HF-Net 给出时序关联候选，通过双向光度、三角化和 PnP 复核。没有引入 SEA-RAFT 或学习式方差预测。
- [DALIO](https://arxiv.org/abs/2611.40511) 根据退化程度调整激光匹配点数。这里借用按需计算的思路，用轨迹存活数量、相对转角和匹配失败触发网络刷新。系统不需要 LiDAR。
- [FAST-LIVO2](https://arxiv.org/abs/2408.14035) 讨论图像块参考选择和直接对齐。[VI-DSO](https://arxiv.org/abs/1804.05625) 把光度误差引入视觉惯性优化。此处选择在前端使用直接图像块匹配，保留现有稀疏几何后端。
- [HFNet-SLAM](https://www.mdpi.com/1424-8220/23/4/2113) 展示同一个网络提供局部和全局特征的方式。这里只在需要全局检索时保留完整网络。
- [NVIDIA cuVSLAM 技术报告](https://arxiv.org/html/2506.04359v1) 介绍局部跟踪、异步局部优化和全局图优化的分工。[Meta Project Aria MPS](https://facebookresearch.github.io/projectaria_tools/gen2/ark/mps) 分开提供开环和闭环轨迹。这里分别评估实时预测、开环视觉里程计和全局校正。小滑窗求解仍在视觉线程同步执行，独立的 IMU 预测线程可继续输出。
