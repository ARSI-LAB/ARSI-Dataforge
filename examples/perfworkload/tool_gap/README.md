# 工具等待数据包生成指南

模型发起工具调用后，需要等工具返回结果才能继续推理。本场景比较开启和关闭缓存保留提示时，模型恢复推理的缓存命中量和首 token 延迟（TTFT）。

## 生成数据包

请先按[生成总览](../README.md)安装 DataForge，准备 Harbor 仓库和分词器。将下方命令中的 `/path/to/harbor` 替换为本地 Harbor 仓库路径，在 DataDesigner 仓库根目录执行。

```bash
bash examples/perfworkload/tool_gap/prepare.sh \
  --repo /path/to/harbor --output outputs/tool_gap
```

## 用例参数

默认生成 180 个用例，每个用例使用一个不同的 SWE-bench Verified 问题。请确保所选 Harbor 提交中至少包含 180 个问题。脚本默认读取 `HEAD`，也可通过 `--revision` 指定其他提交。

| 参数 | 取值 | 含义 |
|---|---|---|
| tools | 2、4、8 | 每轮并行调用的工具数 |
| gap | 2、6、12、20、45 秒 | 各工具的计划等待时长 |
| round | 1、2、4 | 调用轮数 |
| result | 1k、8k、32k、38k | 每轮所有工具返回的正文总预算，1k 表示 1,000 token |

以 `tools4.gap12s.round2.result8k` 为例，模型执行两轮工具调用。每轮并行调用 4 个工具，每个工具等待 12 秒，返回的正文预算为 2,000 token。由于工具并行执行，单轮计划等待时间为 12 秒。

生成器从问题描述中截取文本。原文不足时，生成器会重复使用原文，使每轮返回的正文总量达到预算的 95% 至 100%。模型实际接收的输入还包括问题描述、工具定义、对话历史和消息模板。

## 查看数据包

在 `coverage.json` 中查看用例来源和文本长度，在 `workloads/` 中查看用例定义。用例的 `metadata.source` 字段记录原始问题及其所属仓库。工具定义和返回正文分别存放在 `tools/` 和 `resources/` 中，请保留完整的目录结构。

## 从单个问题生成数据包

如果只需处理一个问题，可将 `--instance-dir` 指向包含 `tests/config.json` 的任务目录。此时脚本直接读取本地文件，`--output` 指定的是作业配置文件。再使用 `build` 构建数据包，并通过 `verify` 校验。

```bash
bash examples/perfworkload/tool_gap/prepare.sh \
  --instance-dir /path/to/instance --output outputs/tool_gap_job.json
dataforge workload build --config outputs/tool_gap_job.json --output outputs/tool_gap_single
dataforge workload verify --package outputs/tool_gap_single --deep
```

如需自行定义工具和返回内容，请参阅[作业配置示例](job.json)。

## 运行实验

在 [AscendAgent-Benchmark](https://gitcode.com/Ascend/AscendAgent-Benchmark) 仓库中，参照 `agent-hints_perfworkloads/tool_gap/README.md` 运行实验并查看报告。用 `--package` 指定包含 `env.json` 的数据包目录，用 `--case` 指定用例 ID。

旧版 `workloads/tool_gap/` 数据包请使用原版本校验，或重新生成后再执行深度校验。当前版本将用例平铺在 `workloads/` 下。
