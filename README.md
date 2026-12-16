# GEAR-CAD

v0.4.5（GEI + EAC） · 多视角 CAD 工作台（Windows 研究原型）

使用 Python 3.12，解压后双击 START.bat 并选择「一键示例」。支持已标定孔板精化、配准深度增孔及独立审核回退。VGGT 照片模式默认输出相对尺度几何观测，不保证任意照片直接生成 CAD。

[安装与输入说明](README.txt) · [另一路线](https://github.com/BLDXW/mechanical-reconstruction-console)

样例为合成数据。权重需另行下载。本项目为独立研究原型。

## Windows CPU 实验记录

在项目目录的命令提示符中运行以下命令。示例输出目录须为新目录。

```bat
START.bat --check
.venv\Scripts\python.exe -m unittest discover
.venv\Scripts\python.exe engine.py demo . results\demo_cpu weights\model.pt 1
```

本地 0.4.5 工作台使用 Python 3.12.16、CadQuery 2.7.0，43 项测试通过。以下为一次运行的三组独立合成实验，未使用 VGGT 权重。

| 实验 | 实测结果 |
| --- | --- |
| 相机束调整（BA） | 重投影误差中位数从 4.319 降至 0.086 像素，P90 从 6.082 降至 0.160 像素 |
| 已标定孔板精化 | 孔口半径 3.407 mm，通过独立审核并导出 `cad/candidate.step` |
| 配准深度增孔 | A 通过，B 因几何冲突回退，修正后通过，导出 `core/3.step` |

PyTorch 2.8.0 CPU 和 VGGT 已通过导入检查。真实照片推理及端到端精度尚未验证。缺少可信尺度和配准时，照片模式仅输出相对尺度观测。
