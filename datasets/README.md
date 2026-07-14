# 数据集准备

## CLUENER2020

从官方仓库下载 `train.json`、`dev.json`、`test.json`，放入
`datasets/raw/cluener/`，再运行 README 中的 `prepare` 命令。转换器会把原数据的
闭区间 `[start, end]` 转成项目统一的左闭右开区间 `[start, end)`。

官方来源：https://github.com/CLUEbenchmark/CLUENER2020

## DuIE 2.0

将 `train_data.json`、`dev_data.json`、`test_data.json` 放入
`datasets/raw/duie/` 后运行转换命令。首版只保留 `object` 中仅含 `@value` 的普通
SPO；复杂值会被跳过，并应在实验报告中记录过滤数量。

## sample

`sample/` 是用于测试代码路径的人工微型数据，不能用于报告模型效果或进行科研结论。
