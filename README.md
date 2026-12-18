# GEAR-CAD v0.4.6

多视角机械零件 CAD 研究原型。当前支持已标定矩形孔板的孔径、孔心精化，以及配准深度图上的直孔新增。

## Windows 快速开始

安装带 Tk 和 py 启动器的 Python 3.12 x64。解压完整仓库，双击根目录 START.bat。首次启动需要联网安装依赖。选择一键示例，检查输出目录的 cad/candidate.step 和 cad/report.json。CPU 示例无需模型权重或 API 密钥。

## 验收机制

GEI 提供孔缘观测，EAC 拟合参数或提出结构修改。候选提交前，在留出视角上比较孔口区域、边缘以及灰度或深度。几何检查或视觉验收失败时保留基准。详见 [评分与限制](CORE/README_046.md)。这是借鉴 VISTA 思路的独立局部实现。合成示例无法证明真实照片精度，照片模式不判定孔是否贯通。

## 复现

在仓库根目录执行以下命令，先运行一次 START.bat 安装依赖。

~~~bat
cd CORE
..\runtime\.venv\Scripts\python.exe -m unittest discover
~~~

CORE/samples/plate 提供已标定的合成照片和 scene.json。深度演示由 run.py 生成。可选 VGGT 模式需在同一环境安装匹配的 torch 和 torchvision，再运行 CORE/VGGT_INSTALL.bat，将 VGGT-1B 权重放在根目录 weights/model.pt。仅提供照片时默认输出相对尺度观测，生成 STEP 还需要配准和受支持的基准模型。

[另一条重建路线](https://github.com/BLDXW/mechanical-reconstruction-console)
