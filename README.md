# GS-LIVM 本地研究源码

当前 RMGS-SLAM / GS-LIVM 研究任务的源码快照，导出自提交
`cc7626c3485c401b3008474e8bdbd62506cc7866`。本仓库供跨电脑配置环境、编译和继续开发。

## 内容

- `src/GS-LIVM/`：GS-LIVM / RMGS 风格高斯建图后端。
- `src/FAST-LIVO2/`：配套激光、视觉与 IMU 定位前端。
- `src/livox_ros_driver2/`、`src/rpg_vikit/`：配套驱动与相机工具代码。
- `dependencies/`：依赖版本、Conda 环境 YAML、精确包下载地址和原机系统包记录。
- `prepare_transfer.py`、`build_reference/`：路径适配工具和现场编译参考。
- `third_party/`：保留源码快照的第三方依赖；g3splat 为可选 FFM 模块。

数据集、PLY 模型、模型权重和实际安装的环境不随仓库发布。依赖需要在目标电脑自行下载。

## 安装

详见 **[中文安装与依赖说明](docs/INSTALL_zh.md)**。
参考平台为 x86_64 Ubuntu 20.04 / ROS Noetic，Python 3.9、PyTorch 2.0.1、CUDA 11.8。
不同显卡需要调整 CUDA 编译架构；异机完整安装尚未实测。

不安装 g3splat 时，请在启动参数中设置：

```text
ffm_enabled:=false ffm_worker_enabled:=false
```

这会关闭前馈 FFM 模块，3DGS 主体仍需 PyTorch/CUDA。该配置与原任务开启 FFM 的配置不同。

## 来源与许可证

本仓库包含 GS-LIVM、FAST-LIVO2 等项目的研究改造与配套代码，保留各目录原有许可证和版权说明。
主 GS-LIVM 代码许可证见 [LICENSE](LICENSE)；第三方目录依照各自许可证使用。
原始快照标识和导出文件校验值见 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)。
原任务运行记录保存在本机，本仓库不据此宣称论文复现成功或优于其他方法。
