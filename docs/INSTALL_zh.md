# GS-LIVM 源码与依赖清单

本仓库来自当前任务源码提交 `cc7626c3485c401b3008474e8bdbd62506cc7866`。
包含 GS-LIVM 主体、配套 FAST-LIVO2/vikit 源码、标定、依赖版本清单、路径适配工具和现场编译参考。
未打包 GS-LIVM/g3splat 的实装环境、模型权重、数据集。依赖由目标电脑自行下载。
保留原始源码快照，内含可选 g3splat 模块源码；不会安装或启动它的环境。

## 文件与依赖

| 文件 | 用途 |
| --- | --- |
| `src/GS-LIVM` | 当前任务的 GS-LIVM 主代码 |
| `dependencies/GS-LIVM.yml` | 现场 GS-LIVM Conda 依赖版本；已去掉原机器 prefix |
| `dependencies/GS-LIVM-explicit-linux-64.txt` | 现场 Conda 精确构建版本和下载 URL |
| `dependencies/GS-LIVM-pip-freeze.txt` | Python 包核对记录，部分 file:// 是构建来源，不是可下载地址 |
| `dependencies/ubuntu-packages.tsv` | 原机系统包和版本记录，供查缺；不要整表批量安装 |
| `build_reference/` | 原机实际编译命令、兼容头文件和参考脚本 |
| `config/` | 三场景传感器标定参考，应与实际数据保持一致 |

目标平台为 x86_64 Ubuntu 20.04 / ROS Noetic，可在 WSL2 中配置。
现场 GS-LIVM 环境为 Python 3.9.15、PyTorch 2.0.1、CUDA 11.8；显卡是 RTX 2070 8 GB，编译架构 75。
3DGS 主体仍需要 PyTorch/CUDA，不需要为了关闭 g3splat 而去掉它们。
新电脑显卡是否支持该软件组合需要在目标机器确认；不同 GPU 必须调整编译架构。

主依赖类别：ROS Noetic/catkin、Boost、Eigen、PCL、OpenCV、Ceres、Sophus、TBB、glog/gflags、cnpy、tsl-robin-map、CUDA 和 PyTorch。
Conda 部分以 YAML/显式清单为准；系统 ROS/PCL/OpenCV 等以 Ubuntu 包记录为参考。
源码内保留历史 Sophus 安装副本，`prepare_transfer.py` 使用该副本修正路径；跨 ABI/平台时可能需要自行重编译。
若使用 Livox 驱动，按配套驱动的文档另行下载并安装对应 Livox SDK。

## 自行下载依赖

先在目标电脑准备 Ubuntu 20.04、ROS Noetic、NVIDIA 驱动，以及可用的 Conda/Miniforge 管理器。
`install_basic_system_dependencies.sh` 只安装基础构建工具，不安装 ROS、完整系统依赖或显卡驱动。

在 Linux/WSL 终端进入本目录：

```bash
bash dependencies/install_basic_system_dependencies.sh
conda env create -f dependencies/GS-LIVM.yml
conda activate GS-LIVM
```

如果需要精确复用 Conda 包构建版本，也可以改用以下方式创建环境（两种方式选一种）：

```bash
conda create -n GS-LIVM --file dependencies/GS-LIVM-explicit-linux-64.txt
conda activate GS-LIVM
```

包版本和下载地址均来自现场记录，未逐项验证远端现在是否仍可下载。出现缺包时据名称和版本核对镜像源。
不要直接执行 `pip install -r GS-LIVM-pip-freeze.txt`，其中包含原构建系统的本地路径。

## 编译

先克隆仓库到 Linux/WSL 的 Linux 文件系统，然后在仓库根目录运行：

```bash
python3 prepare_transfer.py .
source /opt/ros/noetic/setup.bash
conda activate GS-LIVM
catkin_make -j3 -DBUILD_GS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=75
source devel/setup.bash
```

上面的 75 对应现场 RTX 2070，请按目标显卡修改。
这是源码的编译入口，异机完整编译尚未实测。现场曾处理 Eigen/PCL 头文件、Torch、Python 和链接库差异。
遇到相同问题时参考 `build_reference/compatibility` 与 `original_build_command.json`。
`original_build_reference.sh` 是原机编译记录，包含旧绝对路径，应按新机器调整后使用。
主源码和配套前端中的历史清理脚本不属于此安装流程。

## 不使用 g3splat 时启动

`livo_rmgs_paper.launch` 中 FFM 默认开启。未安装 g3splat 时，需显式关闭：

```bash
roslaunch gslivm livo_rmgs_paper.launch \
  ffm_enabled:=false ffm_worker_enabled:=false \
  config_file:=/你的路径/传感器配置.yaml \
  bag_path:=/你的路径/数据.bag \
  output_path:=/你的路径/新结果目录
```

此命令是路径模板，需使用与数据格式、话题和标定匹配的配置。若输入是已配准回放，还需按源码 launch 的参数配置图像、点云和里程计话题。
关闭 FFM 后不再运行依赖 g3splat 的前馈补点模块，运行配置与原先开启 FFM 的任务有区别。

创新代码主要修改 `src/GS-LIVM`。本仓库以导出快照建立新的 Git 历史，原始提交号见 SOURCE_PROVENANCE.json。
