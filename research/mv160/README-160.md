# GEAR-CAD 1.6.0 开发版

基于 1.5.0 的多视角几何精化。默认使用离线原生管线。直接联网生成、执行修复 AI、结构 AI 和 CRAFT 均默认关闭。10 件开发诊断不能替代历史 BenchCAD 106 件成绩。

- [本轮研究报告](research/mv160/REPORT.md) · [数学原理与适用边界](research/mv160/METHODS.md)
- [1.5.0 原始 60 组](research/mv160/archive60.csv) · [事后复算](research/mv160/recomputed.csv) · [1.6.0 本地 60 组](research/mv160/local60.csv)
- [同件视角差值](research/mv160/local_contrasts.csv) · [逐参数块诊断](research/mv160/local_blocks.csv)
- [超算配对包使用说明](delivery/README.md) · [单文件启动器](delivery/GEAR_MV160_START.py)
- [单元测试](research/mv160/tests95.txt) · [离线原生入口检查](research/mv160/entry160.txt) · [配对包检查](research/mv160/release_checks.txt)

## 版本切换

双击 GEAR-1.6.0.bat、GEAR-1.5.0.bat 或 GEAR-1.4.2.bat 指定版本。统一入口 Main/gear10.py 和 Main/benchcad106.py 读取 GEAR_VERSION。当前管线在 Main，历史实现分别位于 baseline150、baseline142。Python 接口在独立进程中把目标版本目录放在 sys.path 首位再 import gear_api。旧的场景标签只作为输入元数据迁移，统一入口不再指向已废弃的版本。

```powershell
Set-Location D:\GEAR-CAD
.\GEAR10.bat --version
.\GEAR10.bat batch --help
.\GEAR10.bat --self-test
```

三版共享 runtime 和本机权重。照片模式还需要 torch、torchvision、einops、safetensors、huggingface_hub、VGGT 与权重，可通过 --weights 指定。多视角诊断使用合成正交相机，未检验真实照片推理。

## 历史档案

1.5.0 的 [研究报告](research/REPORT.md)、[方法](research/METHODS.md)、[复现协议](research/PROTOCOL.md)、[逐件索引](research/CASES.md)、[分层诊断](research/diagnosis66.csv)、[四件回放](research/pilot.csv) 与 [106 件 Token 记录](research/tokens106.csv) 保持原样。
