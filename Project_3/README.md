# CIFAR-10 图像分类实验

在实验目录的 PowerShell 中运行。可以沿用已经装好 torch 和 torchvision 的 Python。
如果缺少绘图库，执行 `python -m pip install matplotlib`。

```powershell
python train.py --models baseline improved_fixed improved
```

首次运行会将 CIFAR-10 下载到 `data/`。
默认自动选择设备，每组最多训练 25 轮。CPU 上可以先运行一轮检查流程，另存输出：

```powershell
python train.py --epochs 1 --models baseline improved_fixed improved --output results_quick
```

## 实验设置

固定随机种子，从官方训练集划分 45,000 张训练图和 5,000 张验证图。训练时使用随机裁剪和水平翻转，验证和测试使用确定性的预处理。三组共用划分和预处理，使用交叉熵损失和 AdamW。

| 参数 | 实验 |
| --- | --- |
| `baseline` | 每个特征提取块使用一层卷积，固定学习率 |
| `improved_fixed` | 每块增加一层卷积，并加入 BatchNorm 和 Dropout，固定学习率 |
| `improved` | 同一个改进 CNN，加入学习率调度和早停 |

学习率调度监控验证损失。保存验证准确率最高的权重，准确率相同时取验证损失较低的权重。早停按同一准则判断是否改善，默认耐心值为 7 轮。最终使用官方 10,000 张测试图评估。

## 输出与报告

- `results/config.json` 记录运行参数。每组的 `best.pt` 保存最佳权重。
- `training.png` 展示训练和验证损失、准确率以及学习率。原始记录保存在 `history.json`。
- `confusion.png` 展示混淆矩阵，行是真实类别，列是预测类别。各类准确率和总准确率保存在 `metrics.json`，重新运行三组实验后，汇总结果会写入 `comparison.json`。JSON 中准确率用 0 到 1 的小数表示。
- `errors.png` 展示常见误分类的样本。写报告时结合图像中的主体、背景、遮挡或分辨率分析具体错误，相关样本编号和类别组合计数可在 `metrics.json` 中查找。

报告中可用 `baseline` 与 `improved_fixed` 比较 CNN 结构改动，用 `improved_fixed` 与 `improved` 比较调度与早停的组合效果。
