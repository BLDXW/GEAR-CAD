# GEAR-CAD 0.4.6

Windows: CORE/LOCAL.bat or CORE/START.bat. Python: ../runtime/.venv/Scripts/python.exe. VGGT: ../weights/model.pt. Results: CORE/results.

本版独立实现局部验收。照片流程要求标定、已知矩形板、从上方可见且内外亮度有反差的圆孔。GEI 提供孔缘观测和可辨识性检查，EAC 先拟合参数，再在提交前比较两个版本。按原孔固定 129×129 正视区域，中心及外围中值归一化，阈值 0.5 分割。比较孔口 IoU、双向距离边缘相似度、灰度一致性，默认权重 0.45、0.35、0.20。深度新增孔流程使用同一评分形式，以归一化深度替代灰度。照片不判断孔是否贯通。

平均增益须大于 0.001，单视角降幅不得超过 0.005，同时保留原几何门槛。参数尚未经过实拍调优。照片 report.json 中 vista.passes 依次记录基准和候选。深度结果 vista 按组列出 before 和 after。无候选时可能没有评分。反光、遮挡、局部低反差可能导致拒绝或误判。

常规测试 python -m unittest discover。当前受限环境中 verify_local.py 仅在测试进程内改用工作区随机临时目录，供合成数据测试。
