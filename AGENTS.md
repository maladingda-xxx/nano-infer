# NanoInfer 开发约定

NanoInfer 面向消费级 NVIDIA GPU。核心推理逐步迁移至 C++17 / CUDA，矩阵乘可用 cuBLAS，PyTorch 用于参考、验证和原型。首个模型为 Qwen/Qwen2.5-0.5B-Instruct。模型配置和张量以实际 config.json 与 Safetensors 为准。初期以 FP32 验证正确性，以 FP16 推理，敏感归约按需使用 FP32 累加。

## 开发流程

- 先阅读当前阶段文档和已有代码。遵循 [Constitution](specs/constitution.md) 与 [Master Roadmap](specs/roadmap.md)。仓库已有 Spec Kit 配置时沿用，否则用现有 Markdown 规格。未经授权勿运行安装脚本。
- 每阶段先写 Specification、Plan、Tasks 和验收条件，再实现、验证并记录进度。阶段依次推进，当前任务范围以用户授权为准。
- 保留用户已有文件与修改。禁止未经授权删除文件、推送、发布 Release 或修改 Git 历史。勿提交密钥、权重和大型产物。遇到 WSL GPU 问题先记录证据，勿安装 Linux NVIDIA 驱动或擅自调整系统配置。
- 数据所有权清晰，优先 RAII、明确边界、输入校验和 CUDA 错误检查。GPU 架构通过 CMake 参数配置。随着阶段推进引入依赖和目录。
- 每次代码变更执行相关测试。报告实际命令、结果和阻塞。禁止跳过失败测试完成阶段、降低验证标准或硬编码结果。
- 借鉴开源实现时记录来源并遵守许可证。禁止将复制的大型引擎实现当作本项目实现。重要设计记录理由、局限和考虑过的替代方案。

## 教学与报告

每个新模块先讲职责、工程动机、缺失后果、架构位置、现有方案、当前选择、数学和硬件基础、局限、验证与性能评估。CUDA 内核进一步讲线程映射、warp、存储与访存、同步与竞争、复杂度、瓶颈假设和优化方向。公开接口、标识符、提交消息和主要 API 文档用英文，关键算法可用中文注释。

每次开发任务以中文报告 Task Summary、Technical Principles、Implementation、Changed Files、Verification、Performance、Knowledge Check（2–4 题）、Remaining Issues、Next Step。
