# 代码与数据来源

## 数据

E. Alpaydin and C. Kaynak (1998). *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49

官方页：https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

2026-10-26 定向核对数据说明、官方文件及 CC BY 4.0 标记。下载脚本保存确切文件 SHA-256；数据不存入代码仓库。训练 3823、测试 1797，官方测试来自不同书写者。内部验证划分不宣称按书写者隔离。

## 已有算法

- Arslan Chaudhry, Marcus Rohrbach, Mohamed Elhoseiny, Thalaiyasingam Ajanthan, Puneet K. Dokania, Philip H. S. Torr, Marc'Aurelio Ranzato. *On Tiny Episodic Memories in Continual Learning*. arXiv:1902.10486v4, 2019. https://arxiv.org/abs/1902.10486
- Diederik P. Kingma and Jimmy Ba. *Adam: A Method for Stochastic Optimization*. arXiv:1412.6980, 2014/2015. https://arxiv.org/abs/1412.6980
- Jeffrey S. Vitter. *Random Sampling with a Reservoir*. ACM TOMS, 11(1):37–57, 1985. https://doi.org/10.1145/3147.3165

经验回放、Adam 和蓄水池采样均为已有方法。本项目以教学用 NumPy 代码独立实现，没有复制论文仓库代码；不把新的数据集、协议或结果写成原论文复现。原论文单遍设置与此处每任务 20 轮不同。

## 选题启发和辅助工具

参考用户本地 VisAi 关于“保留哪些历史信息、如何写入、预算怎样计量”的问题框架，未复制其代码或报告。监督分类训练期回放不等同于 VLM 推理期记忆，不能用本实验支持大模型幻觉等结论。

选题细化、代码、检查与运行由 Codex AI 辅助完成。用户仍需理解、核对并按课程政策披露。NumPy、Matplotlib、Pillow 为依赖，不冒称自写库。实验前固定协议，保留所有指定运行；结果、报告和提交材料保存在本地，不上传此代码仓库。
