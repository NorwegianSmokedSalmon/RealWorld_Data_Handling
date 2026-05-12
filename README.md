# RealWorld Data Handling

这个仓库用于读取和可视化真实采集的机器人 HDF5 数据（包含关节状态、末端位姿、RGB/Depth、点云）。

## 1. Conda 环境配置

项目已提供环境文件：`environment.yml`。

### 1.1 创建环境

```bash
cd /home/lijie/workspace/code/RealWorld_Data_Handling
conda env create -f environment.yml
```

### 1.2 激活环境

```bash
conda activate realworld-data
```

### 1.3 验证依赖安装

```bash
python -c "import h5py, cv2, numpy, matplotlib, yaml; print('ok')"
```

如果输出 `ok`，说明环境可用。

### 1.4 服务器只读目录时的兼容创建方式

如果服务器上的默认 `conda` 缓存目录不可写（报错如 `NoWritablePkgsDirError`），可以改用 `/tmp`：

```bash
mkdir -p /tmp/conda-pkgs /tmp/conda-envs
CONDA_PKGS_DIRS=/tmp/conda-pkgs \
CONDA_ENVS_PATH=/tmp/conda-envs \
conda env create -f environment.yml
```

此时环境解释器路径通常是：`/tmp/conda-envs/realworld-data/bin/python`。

## 2. 相机配置

相机内参写在：

- `Config/camera_intrinsics.yaml`

包含以下信息：

- 图像分辨率：`640 x 480`
- 坐标系：`camera_color_optical_frame`
- 内参：`fx, fy, cx, cy`
- 内参矩阵：`K`
- 畸变模型：`plumb_bob`
- 畸变系数：`D = [0, 0, 0, 0, 0]`

## 3. HDF5 结构查看

轻量结构查看脚本：

- `Test/read_hdf5.py`

运行：

```bash
python Test/read_hdf5.py --h5_path Data/episode0.hdf5
```

## 4. 详细可视化

详细可视化脚本：

- `Visualization/visualize_hdf5.py`

运行示例：

```bash
python Visualization/visualize_hdf5.py \
  --h5_path Data/episode0.hdf5 \
  --config Config/camera_intrinsics.yaml \
  --output_dir Visualization/output \
  --frame_stride 10 \
  --max_preview_frames 6 \
  --save_ply_frames \
  --save_rgb_frames
```

如果 `matplotlib` 提示默认缓存目录不可写，可追加：

```bash
mkdir -p /tmp/mpl
MPLCONFIGDIR=/tmp/mpl python Visualization/visualize_hdf5.py --h5_path Data/episode0.hdf5
```

## 5. 可视化输出内容

脚本会在 `Visualization/output/` 下生成：

- `hdf5_structure.txt`：完整 HDF5 层级结构与 dtype
- `camera_config_used.json`：实际使用的相机配置
- `episode_statistics.json`：各字段统计信息（min/max/mean/std 等）
- `plots/joint_timeseries.png`：14 维关节 action/position/velocity/effort 时序图
- `plots/endpose_timeseries.png`：末端位姿时序图
- `plots/pointcloud_overview.png`：全局点云俯视 + 3D 散点图
- `frames/frame_XXXX_overview.png`：逐帧 `RGB + Depth + 点云俯视 + 基于内参的Depth反投影(X-Z)` 图
- `ply_frames/frame_XXXX.ply`：每帧点云（来自 `pointcloud` 字段）
- `rgb_frames/frame_XXXX.png`：每帧解码后的 RGB 图像

## 6. 常用参数说明

- `--frame_stride`：每隔多少帧取一帧做预览图
- `--max_preview_frames`：最多导出多少帧预览
- `--max_points`：全局点云图中最多绘制点数（用于控制绘图速度）
- `--save_ply_frames`：打开后导出每一帧 PLY 点云
- `--save_rgb_frames`：打开后导出每一帧 RGB PNG
