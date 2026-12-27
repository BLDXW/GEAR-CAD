# GEAR-CAD 1.4.2

默认运行 1.4.2。独立对照版位于 baseline132，分别对应 v1.4.2 和 v1.3.2。
Python 3.12 环境安装 Main/requirements.txt。照片模式另需匹配平台的 torch、torchvision、einops、safetensors、huggingface_hub 和 facebookresearch/vggt（a288dd0f14786c93483e45524328726ab7b1b4ce），权重放在 weights/model.pt。离线场景无需下载权重。

Windows 使用根目录 GEAR10.bat，解释器为 runtime/.venv/Scripts/python.exe。Linux 在已激活的 CAD 环境中运行以下命令。

    PY=$(command -v python3)
    "$PY" -c 'import sys,cadquery; print(sys.executable, sys.version, cadquery.__version__)'
    "$PY" Main/gear10.py --version
    GEAR_VERSION=1.3.2 "$PY" Main/gear10.py --version
    "$PY" Main/gear10.py --self-test
    "$PY" -m unittest discover -s Main
    "$PY" -m unittest discover -s baseline132
    "$PY" Main/gear10.py scene.json --cadquery initial.py --out results/replay
    "$PY" Main/gear10.py scene.json --select-views-only --out results/selection

输出目录必须是新路径。Windows PowerShell 可设置 $env:GEAR_VERSION='1.3.2'，设置为 '1.4.2' 恢复默认。BenchCAD 的 Main/benchcad106.py 同样支持该变量。Python 调用请在独立进程中将 Main 或 baseline132 置于模块路径首位，导入 gear_api。refine11.run 与 refine09.run 转发到原生管线。旧 --live 参数不授权付费调用。

1.4.2 接受 4–64 张照片。先留出独立验收视角，再从拟合组选择最多 8 张供 AI 使用（--ai-max-views 允许 4–8，拟合组不足 4 时只用可用组）。全部拟合视角参与精化。CRAFT、直接生成、结构纠错和执行修复均需显式启用。详见 Main/GEAR14_MULTIVIEW.md 和 Main/GEAR142_CLEANUP.md。
