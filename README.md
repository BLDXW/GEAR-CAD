# GEAR-CAD ECHO v1.1-dev · 回声

本地实验分支 `lab/echo`，从 1.6.0 工作区源码快照 `12630a2` 派生。主线继续在 `D:\GEAR-CAD`。本目录复用相邻主线的 Python 环境、可选权重和 CRAFT 安装，实验结果单独存放。没有将 ECHO 注册为正式发布版本。

- [实验说明和离线验证](research/echo/REPORT.md)
- [证据与重建逻辑](Main/structural13.py) · [求解与独立验收](Main/direct12.py) · [新增测试](Main/test_echo.py)
- [固定的离线回答示例](research/echo/fit_only_example.json) · [回放输入校验](research/echo/replay_inputs.json)

## v1.1-dev 小更新

ECHO 独立编号，保留原启动方式。新运行的精化报告 gear/report.json 增加 echo_version 和 review_preview。A_after_pose 记录姿态试探后的拟合损失，超过 0.25 标记。B_after_geometry 记录连续精化后、结构提案前的拟合损失，达到 0.07 标记。未运行对应阶段时标记为 null。两个标记仅提示复查，不能解释为三维 IoU，不会新增调用或改变验收。原有 echo_mode 继续表示实际路由。

[双节点设计与下一步](research/echo/NEXT.md) 提出两处检查共用一次全局重建机会。节点 B 以局部矛盾引导整体重读。当前在线路径仍采用上一版逻辑。

## 本地使用

在 PowerShell 里进入本目录，执行以下命令可离线检查入口，并复现弯管案例。后者使用已写好的示范回答，禁止网络，读取相邻项目的 pilot160 缓存。每次创建独立的 results/demo_* 目录。

```powershell
Set-Location D:\GEAR-CAD-ECHO
.\GEAR-ECHO.bat --version
.\GEAR-ECHO.bat --self-test
.\ECHO-REPLAY.bat
```

已有 CAD 的离线试验可以用下面的形式。请指定尚不存在的输出目录。

```powershell
.\GEAR-ECHO.bat scene.json --cadquery initial.py --out results\my_first_run
```

通常只做几何精化。达到复查条件时，目录 gear/echo 保存 request.json、按顺序排列的照片和对照图。偶数号为照片，奇数号为渲染和差异。gear/report.json 的 echo_mode、structural_route_reason 和 events 记录判断过程。可以另起一次运行加入 `--structural-candidate response.json` 离线回放。整体重建必须提供带诊断的 JSON。局部修补也兼容源坐标下的本地 CadQuery 文件。

只有显式指定 `--echo-ai` 或在图形界面确认二次请求时才会授权 ECHO 访问配置的服务，默认服务为 Kimi。该请求可能付费，会发送所选拟合照片、当前参数化 CAD 源码、相机信息和诊断图。首轮直接生成需要单独授权 `--direct`。执行修复和二次读取不能同时开启。CRAFT 默认关闭。不要把 1.6.0 的 `--structural-ai` 当成整体重建授权。

正式验收前请阅读实验说明。原 1.5.0 源码保留在 [历史目录](baseline150/)。
