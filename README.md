# 固定记忆预算下的类别增量学习

让一个手写数字分类器依次学习五组数字，每组两个。新一组到来时，从缓存中抽取旧样本一起训练，再用同一个十分类模型测试它还记得多少旧数字。数据来自 UCI Optdigits，模型用 NumPy 实现。

实验比较无回放、重复当前批、FIFO、蓄水池采样、按类别均衡保留和离线联合训练。随机缓存设为 20、100 或 500 条。主实验跑 8 个配置，每个配置使用 5 个种子。另外两种任务顺序各跑 3 个配置，合计 70 次训练。参数和任务顺序见 [实验配置](configs/protocol.json)。

## 运行实验

建议使用 Python 3.12。以下命令可在项目目录下用 PowerShell 执行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_data.py
python experiment.py --suite all
python analyze.py
```

想先试跑一轮，可以用 `python experiment.py --suite smoke`。主实验和任务顺序对照也可以用 `--suite main` 和 `--suite robustness` 分开运行。运行测试用 `python -m unittest discover -s tests -v`。

训练记录和模型权重会写入 `results/`。分析脚本从这个目录读取结果，在 `output/` 生成表格和图。最终准确率对五组数字等权平均。遗忘量按前四个任务的历史最高准确率与最终准确率之差计算，再取平均。

## 代码入口

- `experiment.py` 实现模型、缓存策略、训练和阶段评估。
- `download_data.py` 下载 UCI 数据并记录文件校验值。
- `analyze.py` 检查运行记录，汇总指标并绘图。
- `tests/test_experiment.py` 检查梯度、数据划分、缓存和指标计算。

[数据与方法来源](sources.md)
