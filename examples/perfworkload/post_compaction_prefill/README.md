# 压缩后预热数据包生成指南

上下文压缩完成后，推理服务可以利用暂停时间提前处理下一轮输入。本场景在暂停时长相同的条件下，比较预热与直接等待两种方式对续跑缓存命中量和首 token 延迟（TTFT）的影响。

## 生成数据包

请先按[生成总览](../README.md)安装 DataForge，准备 Harbor 仓库和分词器。将下方命令中的 `/path/to/harbor` 替换为本地 Harbor 仓库路径，在 DataDesigner 仓库根目录执行。

```bash
bash examples/perfworkload/post_compaction_prefill/prepare.sh \
  --repo /path/to/harbor --output outputs/post_compaction_prefill
```

## 用例参数

默认生成 108 个用例，覆盖下表中四个维度的全部组合。

| 参数 | 取值 | 含义 |
|---|---|---|
| `budget` | 32k、64k、128k、256k | 压缩前的上下文预算，1k 表示 1,000 token |
| `obsolete` | 25、50、75 | 过期内容占上下文的百分比，按 token 数计算 |
| `seg` | 4、16、64 | 上下文划分的段数 |
| 内容形态 | `chat_history`、`workspace_docs`、`mixed` | 对话历史、工作区文档或两者混合 |

例如，`budget32k.obsolete25.seg16.mixed` 表示上下文预算为 32,000 token，包含 16 段对话和文档，过期内容约占 25%。由于各段长度可以不同，过期内容不一定恰好占 4 段。

## 查看数据包

在 `coverage.json` 中查看参数组合的覆盖情况，再从 `workloads/` 中选择用例。文件名去掉 `.json` 后即为用例 ID。自定义预算不能被 1,000 整除时，文件名使用完整的 token 数。过期比例可包含小数。

## 自定义生成范围

首次验证生成流程时，可使用[小规模配置](job.json)生成 5 个用例。将 `input.harbor_repo` 设置为本地 Harbor 仓库的绝对路径。`tokenizer_file` 和 `tokenizer_config` 使用相对于作业配置文件的路径。

```bash
dataforge workload build --config examples/perfworkload/post_compaction_prefill/job.json \
  --output outputs/post_compaction_prefill_small
dataforge workload verify --package outputs/post_compaction_prefill_small --deep
```

如需调整预算、过期比例、段数或内容形态，请参照[全量配置](job-full-grid.json)中的 `grid` 字段。

## 运行实验

在 [AscendAgent-Benchmark](https://gitcode.com/Ascend/AscendAgent-Benchmark) 仓库中，参照 `agent-hints_perfworkloads/post_compaction_prefill/README.md` 运行实验并查看报告。用 `--package` 指定包含 `env.json` 的数据包目录，用 `--case` 指定用例 ID。
