# 代码与数据来源

- 训练框架使用 [Jittor](https://github.com/Jittor/jittor) 1.3.11.0 和 [JittorGeometric](https://github.com/AlgRUC/JittorGeometric/tree/ff7d8ffac7bf3d95cc1962e091c52dc5737492d4) 2.0.0。完整版本见 [requirements.txt](requirements.txt)。
- [CRAFT](Models/CRAFT/) 基于 JittorGeometric 的实现，保留上游 [Apache License 2.0](Models/CRAFT/LICENSE.txt)。本项目适配了 Windows 时间投影与 PReLU、课程数据加载、时序历史、断点保存、批量评测与资源测量。[八组基线脚本](scripts/archive/) 直接使用 JittorGeometric 的 CRAFT 模型及数据加载器。
- [Windows 准备脚本](scripts/prepare_windows.py) 基于本机已安装的 Jittor 生成项目内兼容副本。编译缓存保留在本地。
- EdgeBank 使用有向历史边集合。CoCitationMemory、CoCitationCount 与 CoCRAFT 共用本项目的时序共引实现。
- 交互数据和测试候选取自[课程数据集](https://huggingface.co/datasets/hyworrywart/GML_Homework_Datasets_25-26/tree/main)，由使用者根据课程与数据提供方的要求单独下载。
