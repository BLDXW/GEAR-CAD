# GEAR-CAD 1.1 Preview

面向多视角图像的可编辑 CAD 重建与确定性几何审核。当前预览版在 GEAR 1.0 的 CRAFT 初建、VGGT 相机配准、CadQuery STEP 执行和审核基础上，引入动态参数权限、分组误差归因和连续几何精化。保留旧版机制供对照实验。

## Windows 快速开始

安装带 Tk 和 py 启动器的 Python 3.12 x64，解压完整仓库，双击根目录 `START.bat`。首次运行将创建 `runtime/.venv` 并安装基础依赖。选择 1 可离线验证旧版合成数据流程，不需要权重或 API 密钥。

| 模式 | 输入 | 准备工作 |
|---|---|---|
| 1 离线自检 | 自动生成合成孔板 | 基础环境 |
| 2 已标定工程 | 相机、掩码、初值 JSON | 旧版场景仍按原版方式处理 |
| 3 照片与本地初值 | 4 至 20 张照片和 `plan.json` 或 `initial.json` | VGGT；默认自适应连续精化 |
| 4 照片与 CRAFT 初建 | 照片目录 | VGGT、CRAFT、模型 API |
| 5 旧版兼容 AI 纠错 | 同模式 4 | 原 1.0 数值及 AI 纠错流程 |

结果在 `Main/results/gear10_时间戳/gear`。`report.json` 记录参数权限、归因、拟合和留出审核；`initial.step`、`candidate.step`、`result.step`（适用时）区分不同阶段。`accept` 通过审核，`rollback`、`no_improvement`、`unsupported` 保留初值。`final_score` 是拟合目标的评分，不是三维 IoU。

## 可选配置

- 照片模式：安装匹配的 torch 和 torchvision，再运行 `Main/VGGT_INSTALL.bat`。下载 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt) 到 `weights/model.pt`，遵循上游许可。
- 在线初建：将 [CRAFT 源码](https://github.com/idealab-isu/CRAFT) 解压到 `CRAFT-main`（包含 `pipeline/app.py`），安装 `Main/requirements-craft.txt`。桥接原生 JSON 规划接口，禁用可选知识库，由 CadQuery 执行实体。上游接口变化可能需要适配。
- 默认模型接口为 Kimi K3.1 Pro，使用 `MOONSHOT_API_KEY`，也可显式选 `--provider openai` 使用官方 OpenAI 端点和 `OPENAI_API_KEY`。确保服务所在地、账户和模型可用。图形入口可临时输入密钥，切勿上传密钥、请求文件或私人图片。在线拟合视图会发送给对应模型服务，可能产生费用。

```bat
runtime\.venv\Scripts\python.exe -m pip install -r Main\requirements-craft.txt
runtime\.venv\Scripts\python.exe Main\gear_api_check.py --help
```

## 1.1 原生连续精化

- 仅以已有最长基体 X 尺寸作为尺度规范；真实绝对长度仍需独立测量。基体比例与局部贯穿孔分别归因，贯穿切削深度随父节点关系更新。
- 已知正交相机时可直接从可信、未裁切的外轮廓支撑求基体比例。采用 GEI 证据来源及相关组权重、条件信息投影和 SVD 控制可编辑子空间；未充分辨识的父节点方向进入局部干扰空间。估计相机模式不默认可信。
- EAC 事务记录冻结的候选、留出视图独立验收和回退，保护外轮廓与边缘指标。当前尚未接通通用 EAC 离散结构改动宿主。
- `--legacy-refine` 保留 1.0；历史已标定场景未指定新版模式时仍走旧版。`--live` 是旧版 AI 纠错兼容模式，不冒充新版归因能力。

已知相机的 BenchCAD 单样本复验：准备官方 256×256 四张正交图像及 masks，路径 `pilot/photos/view0.png` 至 `view3.png`，`pilot/photos/masks/view0.png` 等。`--initial` 为已经生成的 GEAR `initial.json`。前 3 图作拟合，第 4 图作独立审核；不额外调用模型。可选 `--benchcad-source` 指向官方 [BenchCAD](https://github.com/BenchCAD/BenchCAD-main) 源码根目录，随后仅在审核之后评估 `pilot/reference/truth.step`，需额外安装 trimesh。此三拟合一审核流程并不是原论文的同条件四视图端到端基准。

```bat
runtime\.venv\Scripts\python.exe Main\gear10.py --version
runtime\.venv\Scripts\python.exe Main\gear10.py --self-test
runtime\.venv\Scripts\python.exe Main\gear10.py pilot --benchcad --initial pilot\initial.json --out results\benchcad_pilot
cd Main
..\runtime\.venv\Scripts\python.exe -m unittest discover
```

## 限制

1.1 自适应连续宿主严格限于最长边为 X 的矩形基体和最多 8 个互不相交、合法的垂直贯穿圆孔。未支持拓扑、盲孔、旋转孔、槽与一般复杂 CSG 会输出未修改初值，报告 `unsupported`，可显式选择原版兼容模式。真实照片的相机误差、通用特征对应、结构级 AI 数学协同及广泛数据集的端到端表现仍需验证。预览版本不宣称达到最终论文结论。

[旧版验收机制](Main/README_046.md) · [另一条重建路线](https://github.com/BLDXW/mechanical-reconstruction-console)
