"""离线评测体系（M2）。

全部指标由确定性程序计算，不调用任何模型：
- 检索质量：Hit@k / MRR / nDCG@k（在 parent 小节级，ground truth 来自人工定位符）
- 生成质量：key_points 覆盖率（答案完整性）+ 闸门忠实度断言结果
- 闸门质量：should_answer × 实际拒答 的混淆矩阵与 P/R/F1
- 阈值扫描：输出拒答阈值权衡曲线，为阈值标定提供数据依据
- badcase 归因：retrieval_miss / rank_failure / generation_gap / guardrail_error
- A/B 对照：两份报告的逐指标 diff 与逐题判定翻转
"""
