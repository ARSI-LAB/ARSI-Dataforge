# 生成工具等待数据包

这个场景用于比较关闭和开启缓存保留提示时，工具返回后的缓存命中和首 token 延迟。安装 DataForge 并准备素材和 tokenizer，见[生成总览](../README.md)。

在 DataDesigner 根目录执行：

```bash
bash examples/perfworkload/tool_gap/prepare.sh \
  --repo /path/to/harbor-datasets --count 1 --output ./outputs/tool-gap
```

- `--count 1` 适合快速验证，省略时默认选取 64 个任务。可加 `--long-resume` 生成长续跑版本。
- 数据集根目录中的 `index.json` 列出各数据包及其 `workload_id`。单个数据包以 `env.json` 为入口。
- 单条 Harbor 记录可通过 `--instance-dir <目录> --output <job.json>` 生成作业配置，再执行 `dataforge workload build --config <job.json> --output <新包目录>`。[示例配置](job.json)

端到端运行和报告说明见 [AscendAgent-Benchmark 快速入门](https://gitcode.com/uto/AscendAgent-Benchmark/tree/feat/agent-hints-upstream/agent-hints_perfworkloads)。运行时可用 `--package` 指向生成的数据集或数据包。
