# 复现铜价区间预测

## 安装研究环境

从仓库根目录运行。历史实验使用 Python 3.12.7。先用 Python 3.12 创建并激活虚拟环境，再安装固定版本的研究与测试依赖。

```bash
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 或 Linux 使用 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
```

PyTorch 可以在 CPU 上执行全部阶段。原实验的神经网络使用 PyTorch 2.6.0、CUDA 12.4。训练程序自动选择可用的 CUDA 设备。

另行使用数据采集脚本时，运行 `python -m pip install -e ".[collection]"` 安装采集依赖。

## 用合成数据运行

```bash
python -B scripts/smoke_features.py
python -B scripts/smoke_forward.py
python -B -m pytest -q tests/test_width_quantiles.py tests/test_width_calibration_freshness.py
```

第一条命令生成 320 个工作日的合成行情与库存，打印单个样本的 10 × 20 输入和两个端点标签的形状。第二条命令用随机张量运行模型，打印四个样本各自的上下界输出形状。两组测试覆盖分位数损失、时间切分、未来标签隔离、宽度分支梯度和校准样本成熟时间。

## 准备授权行情

日线 CSV 需要包含以下六列。程序从本地读取文件，只使用截至 2025-11-18 的行情。

| 列名 | 内容 |
| --- | --- |
| `date` | 交易日期，格式为 YYYY-MM-DD，按日期递增，每日一行 |
| `open`、`high`、`low`、`close` | 同一 LME 铜价格序列的开盘、最高、最低和收盘价，口径一致 |
| `volume` | 对应交易日的成交量 |

预测起点从 2015-01-05 到 2025-11-17，共 2,749 个。首个起点之前还需要至少 20 个交易日，用来构造回看窗口和前收盘价。最后一个标签使用 2025-11-18 行情。复现原数值需要采用相同交易日历、行情定义和修订版本。持仓量通道在本次比较中固定为零。

将下方参数替换为自己的 CSV 路径。准备程序在新检出的仓库内生成所有上游输入，包括训练数组、原始数据前缀、时间切分和 CNN 配置。

```bash
python scripts/prepare_interval_inputs.py --csv "path/to/LME Copper.csv"
python scripts/reproduce_ridge.py --input-dir outputs/experiments/width_quantile_20261018
```

第二条命令在五个原始候选值中选择 Ridge 正则强度，同时计算 20 日滚动均值。程序输出六折和合并评价的 CSV 表。原行情上的半长 MAE 分别为 0.281551 和 0.302224 个百分点，相关系数分别为 0.513535 和 0.393701。下节的统一比较将 Ridge 正则强度扩展到七个候选值，并使用与其他传统模型一致的目标标准化方法。

## 运行六模型比较

```bash
python scripts/run_interval_model_benchmark.py prepare
python scripts/run_interval_model_benchmark.py classical
python scripts/run_interval_model_benchmark.py neural
python scripts/run_interval_model_benchmark.py summarize
python scripts/run_interval_model_benchmark.py audit
```

`prepare` 从行情重新构造输入、核对缓存并检查六折边界。`classical` 拟合 Ridge、SVR、随机森林和 XGBoost。`neural` 训练 MLP 与 CNN。两个训练阶段逐折保存进度，中途退出后可重跑对应命令。`summarize` 汇总逐日预测、分折指标与配对区间。`audit` 重载模型并复算评价指标。

结果写入 `outputs/experiments/interval_model_benchmark_20261028/`。`summary.csv` 给出 1,200 个评价日的合并结果，`fold_metrics.csv` 按时期列出结果，`paired_mae_intervals.csv` 给出 MAE 差值的分块置信区间。MAE 的单位是收益率百分点，相关系数为 Pearson 相关系数。原实验的参数网格和五个随机种子见[六模型配置](../configs/interval_model_benchmark_20261028.json)。

## 复算四组交易与方向实验

六模型比较结束后，在同一目录依次运行下列命令。第一步沿用前面从 CSV 生成的输入与切分，训练原五参数 Ridge、五种子 CNN 和宽度分位数模型，逐折保存系数与预测。第二步把原 Ridge 预测加入六模型比较，并核对两个网格在重叠正则系数上的选择。

```bash
python scripts/run_width_quantile_experiment.py train
python scripts/include_original_ridge_anchor.py
python scripts/run_width_trading_20261030.py
python scripts/run_direction_alignment_20261030.py
python scripts/analyze_b25_trade_selection.py
```

第三步回放四组策略。S0 在每个非零方向信号日入场，S1、S2、S3 使用 20 日历史均值、五参数 Ridge、五种子 CNN 预测的半长筛选交易日期。A 面板的入场条件为预测收盘收益与预测区间中心之差的绝对值小于等于预测半长。B 面板将这一距离除以半长，在每折的 126 个校准日设定 25%、50% 或 75% 参与预算，再按该阈值评价 200 日。每日收益取次日开盘至收盘收益乘以方向和仓位，扣除按仓位计的往返成本，主情景为 5 基点。每日净收益按交易日顺序复利，空仓日取零。[四组策略配置](../configs/width_trading_20261030.json)

第四步的固定筛选比较逐日保持交易日期和仓位一致，将决定多空的预测目标从收盘至收盘收益改为次日开盘至收盘收益。第五步复算固定筛选、25% 预算下各宽度策略与常量宽度的配对区间。[方向实验配置](../configs/direction_alignment_20261030.json)

| 在 `outputs/experiments/` 下生成的文件 | 对应的公开表 |
| --- | --- |
| `width_trading_20261030/summary.csv`、`statistical_tests.csv` | [交易汇总](../results/trading.csv)、[交易收益差](../results/trading_intervals.csv) |
| `direction_alignment_20261030/summary.csv`、`statistical_tests.csv` | [方向汇总](../results/direction.csv)、[50% 预算方向比较](../results/direction_intervals.csv) |
| `b25_trade_selection_20261108/paired_intervals.csv` | [25% 预算宽度比较](../results/direction_intervals.csv) |

公开交易汇总选用共同 Ridge 中心、固定名义仓位、5 基点成本。在 `width_trading_20261030/summary.csv` 中筛选 `center_variant == "center"`、`risk_scaled == False`、`cost_bps == 5`。公开方向汇总取 `direction_alignment_20261030/summary.csv` 中 `gate == "fixed"`、`cost_bps == 5` 的相应预算和策略。两个实验的 `daily_ledger.csv.gz` 记录每个情景的逐日方向、仓位、费用和净收益，可在本地逐笔对账。
