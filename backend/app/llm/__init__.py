"""可选的在线模型增强层（M4）。

本包所有组件都是离线内核的可选增强：
- 未配置 API Key 时，系统自动回退到 HashingEmbedder / ExtractiveGenerator
- 在线调用失败时同样降级，保证断网、无 Key 仍能完整运行
- 密钥只从环境变量 / 本地 .env 读取，不写入代码、不提交仓库
"""
