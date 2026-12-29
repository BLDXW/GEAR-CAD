> 发布后 D:/GEAR-CAD 默认运行 1.5.0。下文的目录状态为开发快照。1.4.2 可通过根目录 GEAR-1.4.2.bat 启动。

# 离线复现与下一阶段实验

## 基线与冻结

原目录 D:/GEAR-CAD 的 main 和标签 v1.4.2 指向 8b4a51f47c60f54b84754d8d45dadbdac4fa4e5f。未纳入基线的原有 GEAR13_ADMISSION_CHECK.json 保持原状。开发工作树 D:/GEAR-CAD-next 使用 dev/native-15。D:/GEAR106-freeze 下有只读的 GEAR142.zip、原始请求、原始响应、报告压缩包、解包结果、106 份观测目录和 checksums.json。清单覆盖 2332 个文件，清单本身摘要见 [freeze.json](freeze.json)。观测目录仅含视图、掩膜和清单，未复制参考 STEP。原始响应含供应商返回的推理信息，仅本地保存，不随源码交付包分发。

可复现的是输入快照、原生源码、报告和可核对的评分器。报告的 source_fingerprint 原样登记，缺少计算该值时完整的超算工作目录，未宣称环境逐字节相同。Windows 内核、网格划分和线程调度可造成差异。运行日志均保留。开发环境没有另行安装依赖。

在 PowerShell 运行以下只读核验和离线诊断。诊断目录使用新路径，十件回放的 NDJSON 采用逐行追加。初始代码只作为文本交给解释器，不从案例目录导入模块。

```powershell
Set-Location D:\GEAR-CAD-next\Main
$py='D:\GEAR-CAD\runtime\.venv\Scripts\python.exe'
$f='D:\GEAR106-freeze'
$d=Join-Path $env:TEMP ("gear-check-"+[guid]::NewGuid())
New-Item -ItemType Directory $d
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -X utf8 gear10.py --version
& $py -X utf8 -m unittest discover -s . -v
& $py -X utf8 offline_diagnosis.py $f "$f\observations" $d
& $py -X utf8 offline_tables.py "$f\reports" $d
& $py -X utf8 replay_failed.py "$f\reports" "$d\verified-replay.ndjson"
& $py -X utf8 offline_visibility.py "$f\reports" "$f\observations" "$d\visibility.csv" l_bracket rect_frame t_pipe_fitting battery_holder hex_standoff u_channel ball_knob hollow_tube connecting_rod washer
& $py -X utf8 offline_design.py $f l_bracket_000433_s20260507
```

offline_design.py 仅打印单件的候选参数列表，不执行。无代码 ID 返回空列表。每次通过 gear10.py 使用一行 argv 加独立 --out，即可复现实验设计。四件诊断例外使用 --benchcad --cadquery、40 秒且未传初始 STEP，结果位于 results/pilot2。与正式对照分开。offline_factorial.py 和 offline_pilot_score.py 是后处理脚本，只有在候选完全冻结后才允许给它们提供含参考几何的原数据集。两者均不被推理模块导入。

## Kimi 技术核对与离线补跑

[Kimi K3.1 Pro 官方说明](https://platform.kimi.com/docs/guide/kimi-k3-1-pro-quickstart)说明思考始终开启，顶层 reasoning_effort 可取 low、high、max，默认 max。[Chat Completions 参数](https://platform.kimi.com/docs/api/chat)公开 max_completion_tokens、finish_reason 与 response_format。可使用 text、json_object 或 json_schema。没有核实到独立的推理硬上限、强制预留正文 Token 或本型号关闭思考的选项。不能把提示词、low 或结构约束当成必定完成的保证。严格 Schema 仅约束返回形式，CAD 合法性仍由本地解释器判断。Batch 使用 [官方逐行请求与 custom_id 回配协议](https://platform.kimi.com/docs/guide/use-batch-api)，尚未付费验证 Schema 与 Batch 的具体组合。

直接生成默认仍为 CadQuery。在线入口只有明确 --direct 才会触发初建，普通 Kimi 直接模式默认 low、总上限 12000，可显式配置 GEAR_REASONING_EFFORT 和 GEAR_MAX_OUTPUT。CRAFT 保留独立显式开关。四张照片时三拟合一验收，生成共享第四张并记录 audit_visible_to_ai。更多照片时先留出，再从拟合组选择 4–8 张，全部拟合图进入优化。底层 select_views 仍严格按 fit 过滤。直接生成与以下离线 Batch 计划的预算互相独立，账本不会自动限制其他程序发起的请求。

离线计划采用 low，普通文本为默认，--structured 时只允许一个 code 字符串。新试验的第 0 级 8192 为探索档，第 1 级 12000 强调压缩重复特征，第 2 级 16000 优先可执行主体，不再自动升级。历史 high 截断直接从第 1 级开始。保留原四图合图和相机说明。下列命令只生成本地 JSONL，完全不读取密钥、不上传、不执行生成结果。

```powershell
& $py -X utf8 gear10.py batch "$f\requests.jsonl" --prior "$f\outputs.jsonl" --budget 360000 --max-calls 30 --structured --out "$d\batch"
& $py -X utf8 gear10.py batch "$f\requests.jsonl" --prior "$f\outputs.jsonl" --budget 360000 --max-calls 30 --structured --out "$d\batch"
```

本次实际试排 30 条，重复调用新增 0 条。用 --ids 后接一个或多个原始 ID 可限定失败子集，成功 ID、未知 ID 拒绝。导入后续真实或模拟回执需在同账本、同输入和同协议下加 --responses 文件路径。按新 custom_id 回配原 stem，支持乱序、部分返回和重复导入，冲突回执拒绝。未回执的 pending 项不重复发出。只有明确截断或输出格式失败可再试，网络错误、异常终止、无历史记录均保留待查。成功文本以 .cadquery.txt 保存，仅完成语法和 result 赋值初检，必须通过原生受限解释器。原十件有代码的解析失败无需再次消耗生成预算。

SQLite 事务按整次请求上限累计预留，所有重试也占调用数。预算和调用数不足则不新增。预算是账本内 completion 的上界，不含输入、计费差异或外部重复上传。下一档需显式扩大账本上限，实际支出未发生。缺失的分片可按哈希恢复，篡改、代码版本或请求源改变拒绝续用。禁止把同一分片重复上传。当前交付无提交和轮询功能。

## 独立实验预注册建议

1. **锁定与隔离。** 正式运行前固定源码、环境、线程数、超时、容差、相机协议、视角拆分与候选哈希策略。推理端仅挂载输入源码、可用初始 STEP 和照片。移除密钥，不挂载 reference、历史得分、诊断 CSV 和离线输出。评分进程只在所有实验臂冻结之后开启。固定失败分母并记录无代码、执行失败、无权提交与算法回退。
2. **拆开准入与精化。** 首先比较 76 份冻结代码在原版和新版的安全执行、等价证书、图覆盖、字段锁与耗时。原 66 件使用完全相同的源码和初始 STEP 配对。新增可执行件另列准入扩展组。30 件无代码在冻结全体口径仍记失败，不把补跑收益混进数值精化。所有对照禁用结构 AI 和执行修复 AI。
3. **姿态与参数。** 对同件比较固定、仅姿态、仅形状、联合四臂，使用同一 180 秒软预算，再对联合臂加 60 秒。主效应为两个开关各自边际差的均值，交互为联合减仅姿态减仅形状加固定。冻结网格分解只是端点估计，搜索路径效应由实际四臂测量。
4. **隔离各瓶颈。** 下一阶段用配对单因素对照。①字段限制用 editable_fields 限制为两版共有语义字段，对照扩展集合，未知映射单列。②同几何仅切换 legacy_ortho_depth，记录可见面、内边和定位。③同一候选比较原门、轮廓带、高分辨率扰动三个版本，在离线冻结后统计误拒正增益和漏接负增益。④保持同样的 CAD 构建次数，分别对照字段顺序、按同源分块、按局部归因排序、重复剖面与单次剖面，另报同墙钟结果。⑤从平坦/多峰剖面预先分层，比较联合方向和有限剖面，记录越界和拓扑拒绝。⑥单独对相机施加预先固定的 0.5°、1° 扰动，保持模型、目标图和验收相机不变，测相机投影的稳定性。上述细分消融部分需在隔离实验分支加入开关，当前没有运行。
5. **增加视角的可证伪实验。** 四图协议仅有两条无向投影轴。轮换四种验收拆分时每次从初值重新开始，不跨折选最优。独立实拍或预先采集的多视角集固定 AI 输入和外部留出，比较等数量随机、方向覆盖、信息增益、全部可用拟合图。比较新增可达方向的实测秩、最弱特征值、局部残差下降和单位时间真实增益。禁止从 GT 渲染补图反馈求解。没有额外观测时仅报告建议，不宣称已解决不可观测性。
6. **统计。** 报全 106、原 66、扩展组的官方 IoU64、符号胜平负、退化超过 0.05 的比例、初值高于 0.9 的误改率、对齐近似指标、p50/p90 墙钟、内核构建次数、视图渲染次数与超时率。预设持平阈值 0.0001。按件配对 bootstrap 10000 次给 95% 区间，固定随机种子并对多重次要指标作校正。先比较退化率和准确率，再讨论速度。当前 106 件已用于诊断，属于回归集。另留未经本次研究接触的独立零件或家族作外部验证。
7. **未来有授权才验证生成。** 单独冻结新的请求协议，分层抽样后在同图、同 prompt、同总上限下比较 high 与 low，再逐一比较 8192/12000、紧凑提示和 Schema，最后对同类失败评估分级重试。指标为零正文率、每个可执行实体总 Token、语法通过率、有效单体率及质量，失败和重试全部计费。仅补 30 件无法估计全体 low 对质量的净影响。本阶段不实施。
