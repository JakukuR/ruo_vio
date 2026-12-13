# TUM VI 跨传感器补充检验

固定取官方 [TUM VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) 的 calibrated EuRoC 512×512 导出，按编号前两条有全程动捕真值的 room1、room2。数据及标定由 Schubert 等人提供，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。不重分发图像。两条来自同一房间，只能作为小规模外部检验。

使用 EuRoC 已冻结的 original 和 joint 程序、模型与参数，按 [官方 pinhole-equi-512 标定](https://cvg.cit.tum.de/_media/data/datasets/visual-inertial-dataset/pinhole-equi-512.zip) 替换内外参、IMU 噪声密度、随机游走、时差和采样率。对 T_cam_imu 求逆后写入 t_b_c。保留原版 OpenCV 灰度解码和特征网络输入尺寸，不借助真值初始化，不对室内运动重新设阈值。比较前锁定了两条的配置和顺序。

两版每条依次跑一次，CPU 4–7，顺序互换，可能与 EuRoC 单项消融共享 CPU，计时不用于判断实时性。回放只链接双目与 IMU，校验所有日志和轨迹后统一比较。主指标同 EuRoC，单次 SE(3) 对齐且不改尺度。报告输出覆盖、失跟和分段。任意一版在任意一条出现多段时均记录，不能用剩余成功轨迹的均值声称提升。本组独立汇报，不与 EuRoC 合并。
