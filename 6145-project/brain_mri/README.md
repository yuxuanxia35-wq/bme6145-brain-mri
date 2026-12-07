# 脑部 MRI 四分类 · 医学图像诊断支持系统课程项目

用同一组二维 MRI 切片对比 BaselineMLP 与 BrainTumorCNN。训练、评估和推理均从命令行运行，也可在 Notebook 中调用。输出类别由数据目录扫描得到。本机扫描结果依次为 `glioma`、`meningioma`、`notumor`、`pituitary`。本工程仅供教学，单张切片的 softmax 分数未经临床校准。

## 1　Windows 本地快速开始

解压整个工程，在含 `app.py` 的 `brain_mri` 目录打开 PowerShell。使用 64 位 Python，建议在独立虚拟环境中安装，以免系统 Anaconda 与 pip 软件包混用时发生 OpenMP 冲突。以下命令无需激活环境，也无需更改 PowerShell 执行策略。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = ".\.venv\Scripts\python.exe"
& $py -c "import torch; print(torch.__version__, 'CUDA available =', torch.cuda.is_available())"
```

项目直接依赖 torch、numpy、Pillow、matplotlib。图像变换由 Pillow 与 PyTorch 实现，分类指标从混淆矩阵计算，无需 torchvision、scikit-learn、Jupyter 或外部模型下载。若要使用 NVIDIA GPU，在安装 requirements 前先按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)选择适配系统、驱动和 Python 的 CUDA 版，使用同一虚拟环境的 Python 安装。检测不到 CUDA 时会使用 CPU。

**先用附带权重预测一张本机图片。** 不需要重新训练，也不需要移动 `D:\6145-data`。

```powershell
& $py app.py predict --checkpoint .\example_run\cnn\best.pth --input "D:\6145-data\Testing\glioma\Te-gl_1.jpg"
```

这张示例图的目录标签为 glioma。随附 CNN 在本机把它预测为 notumor，最大分数约为 0.969。这个可复核的误判说明高模型分数不能当作排除肿瘤的依据。

**训练两种模型并独立复评。** 以下以首次使用的空目录 `outputs` 为例。

```powershell
& $py app.py train --model both --data-dir "D:\6145-data" --output-dir outputs
& $py app.py evaluate --checkpoint .\outputs\cnn\best.pth --data-dir "D:\6145-data" --split test
& $py app.py predict --checkpoint .\outputs\cnn\best.pth --input "D:\6145-data\Testing\glioma" --batch-size 32 --json-out .\outputs\batch_predictions.json
```

`--model mlp` 或 `--model cnn` 可用于单模型实验。想先检查训练流程可设 `--epochs 1`。省略 `--data-dir` 时默认读取 `Path(r"D:\6145-data")`。输出目录已有内容时会在其中新建带时间戳的实验子目录；后续命令请将 `outputs` 换成训练日志打印的实际实验路径。更多选项见 `app.py train --help`。

## 改进实验 · 重现脑膜瘤误判对比

原 CNN 在 396 张目录标签为 `meningioma` 的保留测试图像中识别出 143 张，并将 106 张判为 `notumor`。本轮从头训练相同的 CNN，加大真实 `meningioma` 样本对交叉熵的贡献，并延长训练。想先查看结果，可打开[验证与测试对比表](improved_cnn/comparison/comparison.csv)、[各项指标汇总](improved_cnn/comparison/comparison.json)、[重点指标图](improved_cnn/comparison/comparison.png)或[各类别表现图](improved_cnn/comparison/class_metrics.png)。

**完整复现命令**　在工程目录使用前面的 `$py`，在新的实验目录保存这次复跑。

```powershell
& $py app.py improve --baseline-dir example_run --data-dir "D:\6145-data" --output-dir runs/reproduce_improved --epochs 12 --lr 0.001 --class-weighting none --target-class meningioma --target-weight 1.75 --mistaken-as notumor --num-workers 0
```

保留整个 `example_run` 以便核验基线权重、类别和划分清单。程序复用其训练、验证和测试样本，沿用 128×128 灰度、种子 42、batch 32 和 Dropout 0.25。此次训练有两项变动，训练预算从 5 轮改为 12 轮，且损失权重从全 1 改为仅 `meningioma` 为 1.75。模型仍按验证宏 F1 选轮次，平分时取较低验证损失。该对比不能单独估计延长训练与类别加权各自贡献了多少。

| 选项 | 含义与默认行为 |
|---|---|
| `--class-weighting` | `none` 是每类基础权重为 1。`balanced` 用训练集清理和划分后的计数计算 `N / (K × n_k)`，`N` 为训练图像数，`K` 为类别数，`n_k` 为第 k 类训练图像数。 |
| `--target-class`、`--target-weight` | 在基础权重上乘以指定目标类别的系数。普通 `train` 默认 1，`improve` 默认为 `meningioma` 的 1.75。设为 1 即可取消额外加权。 |
| `--epochs`、`--lr` | 可更改训练轮数和 Adam 学习率。`improve` 默认 12 轮、0.001。验证与测试始终报告普通交叉熵，便于和基线比较。 |
| `--augment`、`--rotation-degrees` | 本轮未使用增强。开启后训练图像默认随机旋转 ±8°，可以用 `--rotation-degrees 5` 缩小范围。 |
| `--brightness-jitter`、`--contrast-jitter`、`--hflip-prob` | 仅在开启增强后生效，三项默认均为 0。前两项填 0.05 表示对应系数随机取 0.95 至 1.05。若左右侧、文字标记或扫描方向可能含有任务信息，保持水平翻转关闭。 |
| `--mistaken-as` | 指定需统计的误判去向，默认为 `notumor`。仅改变统计口径。 |

输出目录内的 `config.json` 记录版本和参数，`split.json` 记录样本清单，`cnn/` 保存模型与逐轮历史，`comparison/` 保存基线与改进 CNN 的对照。指定非空目录时会另建带时间戳的子目录，按日志给出的实际路径取结果。

对比表含验证集与测试集的准确率、宏 F1、各类精确率/召回率/F1、目标类召回与目标误判。误判比例的分母是该集**全部真实目标类图像**，所以基线为 106/396 = 26.77%。比例以 0–1 保存，`delta` 为改进值减基线值，乘 100 得到百分点变化。后续消融实验可固定 12 轮，只改变目标权重并检查验证集误判和精确率。此保留测试集的基线错误已用于提出本轮问题，因此结果属于图像级探索性比较，尚未确认患者级隔离，仅适用于课程实验。

配对结果保存在 [target_transitions.csv](improved_cnn/comparison/target_transitions.csv)。该表固定真实标签为 meningioma，行是基线预测，列是改进模型预测，便于核对原先 106 张误判样本的去向。

## 2　数据与实验协议

支持以下布局。类别名称可以不同，但同一任务必须恰好有四个非空标签目录，各划分的标签名（含大小写）必须一致。

```text
6145-data/                      或  6145-data/
  Training/                           glioma/...
    glioma/...                        meningioma/...
    meningioma/...                    notumor/...
    notumor/...                       pituitary/...
    pituitary/...
  Testing/
    同样的四个类别目录
```

- 也识别 `train/test`、可选的 `val` 或 `validation`。没有显式验证集时，只在训练来源内按类别、随机种子划出约 20%。仅有单层标签目录时不产生独立测试指标，`evaluate --split auto` 会评估验证集。
- 支持单帧 JPG/JPEG、PNG、BMP、TIFF 和 WebP。文件夹标签是监督信号，程序不从文件名猜测标签。缺少数据路径、无标签、类别目录为空、分组标签不一致、图像无法解码或某类有效样本不足时会带原因终止。DICOM、NIfTI、体数据及高位深原始强度需在本工程外完成统一的切片与灰度转换。
- 对每张图做方向校正、转灰度、双线性缩放，再对缩放后的像素做 SHA-256 分组。相同输入若有不同标签则整组排除；同标签仅保留一个，优先测试、其次验证、最后训练。排除清单保存在 `split.json`，不会删除或修改原图。该方法不能排除同患者的不同切片或近重复图。
- 输入默认是 `[N,1,128,128]`，线性映射至 `[-1,1]`。仅训练集打乱。`--augment` 开启训练增强，默认采用 ±8° 内随机旋转；旋转、亮度、对比度与水平翻转概率均可调整。两种模型重新建立相同划分、相同初始乱序种子的 DataLoader。
- 每轮训练使用 `train()`、梯度反传与 Adam 更新；验证和测试使用 `eval()` 与 `torch.inference_mode()`。按验证宏 F1 最大保存权重，平局时取较小验证损失，重载后再计算最终指标。准确率和 F1 等在 JSON 中均为 0–1。
- 默认参数为灰度、128×128、batch 32、学习率 0.001、10 轮、seed 42、workers 0。可覆盖 `--image-size H W`、`--channels 1|3`、`--batch-size`、`--lr`、`--epochs`、`--seed`、`--num-workers`、`--val-fraction`、`--output-dir`。随机种子有助复现，跨硬件或软件版本不保证逐位相同。

## 3　Notebook 与 Google Colab

[打开 Colab 快速入门](colab_quickstart.ipynb)。把工程和获准在云端使用的脱敏数据放入 Drive，在 Colab 选择可用的 GPU 运行时，修改首个配置单元中的 `PROJECT` 与 `DATA` 后依次执行。Notebook 会挂载 Drive、安装依赖，并将结果保存在 Drive 的新实验目录。设备取决于运行时，详见 [Colab 官方说明](https://research.google.com/colaboratory/faq.html)。

在本地 Jupyter 中先切到工程根目录，并确保内核已安装依赖。以下三种单图用法选一种即可。

```python
from predict import predict_image, predict_images
from pathlib import Path
ckpt = Path("example_run/cnn/best.pth")
img = Path(r"D:\6145-data\Testing\glioma\Te-gl_1.jpg")
result = predict_image(ckpt, img)
print(result["predicted_class"], result["confidence"], result["probabilities"])
# 一批结果，每个文件一条记录
# records = predict_images(ckpt, img.parent, batch_size=16)
```

```python
%run app.py predict --checkpoint "{ckpt}" --input "{img}"
```

```python
import sys
!"{sys.executable}" app.py predict --checkpoint "{ckpt}" --input "{img}"
```

预测输出含 `path`、`predicted_class`、`confidence`、`probabilities`。最大概率即置信度。推理只需同一工程的 `best.pth`。复评则需原始数据和 `split.json`；迁移整套实验目录可以保留其相对位置，也可用 `--manifest` 显式指定清单。程序会检查清单摘要并复核当前数据的相对路径、模型输入和划分，防止静默更换测试集。

## 4　从代码找到报告所需的证据

| 文件 | 用途 |
|---|---|
| `config.py`、`dataset.py` | 默认参数、设备、种子、输入检查、划分和预处理 |
| `models.py` | MLP 展平维度默认为 16,384；CNN 用自适应平均池化得到 1,024 维分类头输入 |
| `train_eval.py`、`visualize.py` | 共用训练循环、各类精确率/召回率/F1、损失与准确率曲线、混淆矩阵、样本预测图 |
| `app.py`、`predict.py` | 训练/复评/推理入口及可直接导入的预测函数 |
| `compare_runs.py`、`improved_cnn/` | 复核同集结果并计算前后差值，保存本轮配置、权重和指标 |
| `example_run/` | 在本机真实数据上各训练 5 轮的完整示例，含可直接加载的最佳权重 |
| `REPORT_OUTLINE.md` | 中文五步报告，含实测结果、课程材料对应位置、局限和改进实验 |
| `tests/test_improvement.py` | 检查反比权重、训练损失的跨批次聚合、无权重评估、增强与随机种子 |
| `tests/test_project.py` | 小型人工像素矩阵检查路径、缺失标签、坏图、划分迁移、模型输入与指标计算；不用于评估 MRI 性能 |

常规 `train` 在实验根目录生成 `config.json`、`split.json` 和 `comparison.json`。模型子目录含 `best.pth`、`history.json/csv`、`learning_curves.png`、`summary.json`，以及每个评估集的 `*_metrics.json`、`*_confusion.png`、`*_samples.png`。混淆矩阵按行列出真实类别，按列列出预测类别。样本图是各类选取的少量示例。对外分享前请检查图片及路径信息。

本机在 Windows 11 / CPU 上完成真实数据训练、权重复评、单图及 400 张图像的批量推理。Windows 10 和 Colab 未作实机运行验证。Colab Notebook 已通过格式与代码检查。请保留原始 split.json，避免文本工具转换换行符而改变其文件摘要。

在工程目录运行回归测试。

```powershell
& $py -m unittest discover -s tests -v
```
