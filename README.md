# GEAR-CAD ECHO v1.1 · 回声

本地实验分支 `lab/echo`，从 1.6.0 工作区源码快照 `12630a2` 派生。主线继续在 `D:\GEAR-CAD`。本目录复用相邻主线的 Python 环境、可选权重和 CRAFT 安装，实验结果单独存放。没有将 ECHO 注册为正式发布版本。

- [v1.1 研究记录、使用边界与验证](research/echo/V11.md) · [逐件结果](research/echo/v11_cases.csv) · [测试记录](research/echo/v11_tests.txt)
- [初版 ECHO 的离线验证](research/echo/REPORT.md) · [v1.1 设计记录](research/echo/NEXT.md)
- [重读证据](Main/structural13.py) · [几何离散搜索](Main/pattern11.py) · [求解与验收](Main/direct12.py)

## v1.1

一个模型最多请求一次额外的完整 CAD 重建。节点 A 在姿态和两轮参数试探后检查大范围冲突，节点 B 在连续精化停滞后利用局部证据引导整体重读。已能自动表达和验证的规则直线阵列优先走本地几何路径。两个节点默认仅保存复查材料。所有提案先在拟合集上竞争，只有最终候选进入独立验收。程序不会从复查阈值反推真实 IoU。

精化报告中 review_node 表示实际使用的复查节点，echo_mode 表示处理方式，discrete_committed 表示自动离散改型是否提交。review_preview 仅记录筛查值，最终操作见 events 和 refinement_outcome。原有案例回放仍使用已编写的外部回答。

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

通常只做几何精化。达到复查条件时，目录 gear/echo 保存 request.json、按顺序排列的照片和对照图。偶数号为照片，奇数号为渲染和差异。gear/report.json 的 echo_mode、structural_route_reason 和 events 记录判断过程。可以另起一次运行加入 `--structural-candidate response.json` 离线回放。整体重建必须提供带诊断的 JSON。旧式局部补丁仅在节点 B 有局部支持时可兼容回放。

只有显式指定 `--echo-ai` 或在图形界面确认二次请求时才会授权 ECHO 访问配置的服务，默认服务为 Kimi。该请求可能付费，会发送所选拟合照片、当前参数化 CAD 源码、相机信息和诊断图。首轮直接生成需要单独授权 `--direct`。执行修复和二次读取不能同时开启。CRAFT 默认关闭。不要把 1.6.0 的 `--structural-ai` 当成整体重建授权。

正式验收前请阅读实验说明。原 1.5.0 源码保留在 [历史目录](baseline150/)。
