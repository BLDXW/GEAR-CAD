GEAR-CAD 0.4.5    Windows 研究工作台

第一步  安装 Python 3.12 x64，保留 Tcl/Tk、pip 和 py 启动器。
https://www.python.org/downloads/release/python-31210/
解压到可写目录如 D:\GEI45，双击 START.bat。首次创建 .venv 并联网安装依赖。勿在 ZIP 内运行。装好后选择一键示例，点开始运行。打开结果查看 cad/candidate.step、core/3.step 和 SQLite 历史。每次运行单独建目录，日志在目录旁。窗口结束表示任务退出，是否接受请看日志。STEP 可用 FreeCAD 打开。

离线模式
1 一键示例使用三组独立合成数据，依次验证 BA、孔板照片精化和新增特征回退。
2 已标定孔板选择 samples/plate/scene.json。输入去畸变照片和基准双孔板，K、R、t 采用世界到相机坐标，长度 mm。至少两组拟合和一组独立审核。已知参考孔 B，A 为目标。输出仅精化 A 的中心与半径，孔型沿用输入。照片必须能看见孔口，不能凭圆形图案判定贯穿。
3 度量深度选择 samples/depth/depth.json。数组为平面配准后的向下深度，单位 mm，行列对应 y,x，scale 为像素/mm。板面 0，盲孔底为实测深度，通孔必须观测到板后已知背景，缺测用 NaN。ROI 为中心 x,y 和搜索半径。只处理独立竖直圆孔。每个目标要有不同拟合与审核数据。accepted_features.step 只含通过的特征，检查日志中是否有跳过项。

选装 VGGT
先跑 START.bat。打开项目目录的 PowerShell，进入环境
.\.venv\Scripts\Activate.ps1
如 PowerShell 禁止激活，不必改系统策略。将 PyTorch 官网安装命令中的 pip 或 pip3 换成 .\.venv\Scripts\python.exe -m pip 即可。
https://pytorch.org/get-started/locally/
安装匹配 Windows、Python 和显卡驱动的 torch 与 torchvision。双击 VGGT_INSTALL.bat，安装附加依赖与固定版本 VGGT 源码。网络不便时下载源码 ZIP，在上述环境用 python -m pip install --no-deps 文件路径 安装，并手动安装 bat 中列出的附加包。
https://github.com/facebookresearch/vggt/archive/a288dd0f14786c93483e45524328726ab7b1b4ce.zip
下载 https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
放入 weights/model.pt 或在窗口选择。程序核对 SHA256。建议先用 3 至 5 张有重叠的清晰照片，仅放拟合照片，审核图放在别的子目录。
照片模式先保存 observations.npz 和 gei.json。若勾选 BA，轨迹不足或验证失败保留原相机，成功则输出 ba.npz 和 gei_ba.json。原始深度未因 BA 重训。无尺度的深度不可直接当作度量深度输入。
如需自动接到孔板精化，在照片目录放 project.json，格式参考 samples/plate/scene.json。fit 的 image 须为目录中的文件名，audit 图片用子目录相对路径，审核 K,R,t 必须独立标定。另加 alignment 对象，包含正数 scale、3×3 旋转 Q 和三维 offset，定义 X_vggt = scale Q X_CAD + offset，须对应最终使用的相机。程序用预测值替代拟合相机参数并保留独立审核相机。不得在未经验证情况下把 trusted_calibration 设为 true。没有可信配准时只提取观测。闭环只使用相机和图像，VGGT 相对深度未获切孔权限。
本版没有集成通用大模型初始 CAD 生成，默认不调用外部 AI。其他零件、自动配准和照片到任意 CAD 尚未实现。Windows CPU 合成示例已通过，真实 VGGT 权重推理尚未验证。测试命令 python -m unittest -q。命令行示例 python engine.py demo . output . 1
GitHub 版本使用 generate_samples.py 在本地生成合成样例。首次双击 START.bat 自动运行，也可以手动运行 python generate_samples.py。

在项目目录运行 START.bat --check 可检查基础依赖并验证 CadQuery 建模，缺少依赖时会尝试安装。检查成功后退出，不启动窗口。
迁移目录后，若旧解释器无法启动且本地保留了 .tools/bin/uv.exe 和 .runtime 下带补丁版本号的 CPython 3.12，启动脚本会尝试就地重建虚拟环境启动器。上述工具不随源码分发。旧的 pip.exe 等命令可能仍指向原目录，请使用 .venv\Scripts\python.exe -m pip。若缺少本地运行时，请先将 .venv 改名备份，再用 Python 3.12 重新启动并按需安装 VGGT。
