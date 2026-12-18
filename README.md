# GEAR-CAD 1.0 Preview

从多视角图像和参数化初值生成可审核的 STEP 模型。支持长方体、圆柱、平移及能展开为单一实体的并集和差集。

## Windows 快速开始

安装带 Tk 和 py 启动器的 Python 3.12 x64，解压完整仓库，双击根目录 START.bat。首次运行会创建 runtime/.venv 并联网安装基础依赖。选择 1 可离线验证合成数据流程，无需模型权重或 API 密钥。

| 模式 | 输入 | 准备工作 |
|---|---|---|
| 1 离线自检 | 自动生成合成孔板 | 基础环境 |
| 2 已标定工程 | 含相机、掩码、初值的工程 JSON | 可直接选择模式 1 输出的 input/scene.json |
| 3 照片与本地初值 | 4 至 20 张照片和 plan.json 或 initial.json | VGGT |
| 4 照片与 CRAFT 初建 | 照片目录 | VGGT、CRAFT 和 OpenAI API 密钥 |
| 5 初建与按需纠错 | 同模式 4 | 数值搜索停滞时最多三轮纠错 |

结果保存在 Main/results/gear10_时间戳/gear。先读 report.json，再使用 result.step。accept 表示通过审核，rollback、baseline 和 no_improvement 都保留初值。final_score 是拟合视角均分，独立审核分数在 audit 字段中。

## 可选配置

- 照片模式需要在 runtime/.venv 安装匹配的 torch 和 torchvision，再运行 Main/VGGT_INSTALL.bat。下载 [VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt) 到 weights/model.pt。请遵循上游许可。
- 在线初建需把 [CRAFT 源码](https://github.com/idealab-isu/CRAFT) 解压到根目录 CRAFT-main，确认存在 CRAFT-main/pipeline/app.py。运行下面的安装命令。桥接调用上游 JSON 规划接口，禁用可选知识库，由 CadQuery 构建实体。上游接口变化可能需要适配。
- 在线模式默认使用 GPT-6.3 Astra。可设置 OPENAI_API_KEY 或通过图形入口临时输入。拟合照片会发送给模型服务，纠错还会发送预测图、参数和评分，可能产生费用。不要提交密钥、请求文件或私人照片。

~~~bat
runtime\.venv\Scripts\python.exe -m pip install -r Main\requirements-craft.txt
~~~

## 复现与限制

在仓库根目录打开命令提示符，执行以下命令。旧版孔板工作台在环境初始化后可通过 Main/START_046.bat 打开。

~~~bat
START.bat --self-test
cd Main
..\runtime\.venv\Scripts\python.exe -m unittest discover
~~~

合成自检覆盖前景掩码、已知变换配准、孔径精化、审核和 STEP 回读。照片集成测试模拟 VGGT 和在线模型输出。真实照片端到端精度、在线生成质量尚未验证。照片模式下审核相机需要联合估计，缺少已知尺寸时尺度依赖初值。

[详细参数](Main/GEAR10说明.txt) · [旧版验收机制](Main/README_046.md) · [另一条重建路线](https://github.com/BLDXW/mechanical-reconstruction-console)
