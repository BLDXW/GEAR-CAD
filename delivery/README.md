# ECHO v1.1 与 GEAR 1.6.0 配对实验

只上传 [GEAR_ECHO11.sh](GEAR_ECHO11.sh)，保留 LF 换行。在已分配的计算节点运行

```bash
cd /work/home/bldxw && bash GEAR_ECHO11.sh
```

默认工作目录为 /work/home/bldxw，需有 GEAR_bench_venv/bin/python、BenchCAD106/cases 及 GEAR150_Final/cases。每件初建目录中需有初始源码 initial_code.py 与原始 initial.step。若保存的是包含这两个文件的 1.5.0 报告归档，可设置 GEAR_CACHE 为其 tar.gz 绝对路径。仅包含 record.json 的旧归档不能使用。

脚本默认以自身目录为根，可设置 GEAR_HOME。仅使用该目录下的 GEAR_bench_venv/bin/python 和标准库解包。GEAR_DATA 指向数据集根目录。保留历史缓存名仅为读取固定初建。

加 --check 仅预检，加 --smoke --cases hollow_tube 跑独立短测。正式运行预检后执行十件共 120 组，断点续跑使用原命令及相同环境变量。输出 GEAR_ECHO11_S1/results.zip，短测输出 GEAR_ECHO11_smoke/results.zip。可用 GEAR_OUT 指定独立目录。全程离线，不评估在线 AI 重读收益。

## 比较口径

- 10 件 × 2 版本 × 3 组拟合视角 × 2 预算口径，共 120 行。所有组从同一初始 CAD 开始，固定 256² 合成正交图，128² 主求解，两个独立验收方向为归一化的 (1,−3,−2) 和 (3,1,−1)。base3 的相机是两组五视图的共同前缀。每件仅渲染一次，验收图不入拟合。
- wall 为每组 180 秒原生软预算。准入、导出、评分和内核不可中断调用可能使总墙钟更长。matched 取同件六条轨迹评价数最小值 K，在不超过 K 的最后完整决策点重做原生验收。处于未结束分支时可以回到较早状态。评价按不同网格内容和姿态在全体拟合相机上完成计数，重复缓存不重复计。相机尺度扰动、重复高分辨率渲染不另算新几何，仍影响耗时。回放复用时间调度轨迹，不能解释为独立固定次数重优化。
- 首查 coverage.csv 与 errors.json。cases.csv 保留三维端点、位姿、参数、共同初值全字段诊断、末块条件、回退与成本。matched 的 run_seconds 只计重放，prefix_seconds 为原轨迹到 K 的费用，last_complete_update_checkpoint 为已完成决策点。查看各件 trace.json、snapshot.json、native/report.json 和 diag_*/information.json 可追溯证据。
- paired.csv 和 contrasts.csv 中 echo11-v160 指同件同配置新版减基线，info5-base3 等为同版本视角差。gain 是最终 IoU 减初始 IoU。退化判定容差为 0.0001，严重退化为下降超过 0.05。补充指标含表面 Chamfer、F-score、HD95 和对齐体素指标。10 件重抽样区间只供探索。
- 参考 STEP 仅交给独立渲染与离线评分工作进程。所有拟合和回放冻结后按件评分。默认禁用付费请求，工作进程清理密钥变量并拒绝外部套接字。此设计没有操作系统级文件沙箱。

## 独立验证

使用 --cases 指定未参与本轮调参、具备完整锁定输入的独立样本，另设 GEAR_OUT。开发十件与独立组不能混跑。建议预先冻结其余完整可执行样本的清单，按初始质量和结构类型分层汇总，缺失个案另列。先检验 3/5 相近/5 互补，当前入口不自动运行 4/8/24/49 视角，也不触发 AI 初建。
