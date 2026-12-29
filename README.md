# GEAR-CAD 1.5.0

在 1.4.2 原生管线上开发。默认离线，数值精化开启，CRAFT、直接联网生成、执行修复请求和结构 AI 关闭。当前开发结果不能替代正式 BenchCAD 106 件成绩。

- [研究报告与版本差异](research/REPORT.md)
- [数学机制与主动补观测](research/METHODS.md)
- [逐件索引](research/CASES.md) 和 [分层诊断 CSV](research/diagnosis66.csv)
- [离线复现、Batch 与独立实验](research/PROTOCOL.md)
- [测试日志](research/final_tests.txt) 和 [四件开发回放](research/pilot.csv)

## 版本切换

默认使用 Main 下的 1.5.0。双击 GEAR-1.5.0.bat 或 GEAR-1.4.2.bat 启动指定版本，两者共享 runtime 和权重。原版代码保存在 baseline142，对应 v1.4.2 的 Main 目录。历史 1.3.2 仍可用。

统一入口 Main/gear10.py 和 Main/benchcad106.py 都读取 GEAR_VERSION。Python 接口在独立进程中将 Main 或 baseline142 放在 sys.path 首位后 import gear_api，避免跨版本模块混用。补观测接口与离线 batch 子命令仅在新版提供。

```powershell
Set-Location D:\GEAR-CAD
.\GEAR10.bat --version
.\GEAR10.bat batch --help
.\GEAR10.bat --self-test
```

照片模式额外需要原有 torch、torchvision、einops、safetensors、huggingface_hub、VGGT 与权重。工作树没有复制模型，按需用 --weights 指定原有路径。1.4 系列说明文件只描述历史行为。
