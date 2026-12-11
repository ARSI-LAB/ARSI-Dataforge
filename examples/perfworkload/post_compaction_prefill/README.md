# 生成压缩后预热数据包

这个场景用于比较上下文压缩之后，提前计算续跑输入能带来多少缓存命中和首 token 延迟变化。安装 DataForge 并准备素材和 tokenizer，见[生成总览](../README.md)。

在 DataDesigner 根目录执行：

```bash
bash examples/perfworkload/post_compaction_prefill/prepare.sh \
  --repo /path/to/harbor-datasets --output ./outputs/post-compaction
```

- 默认生成并深度校验 **5 个用例**。追加 `--full-grid` 并指定新输出目录，可生成 **108 个网格用例**。
- 输出目录中的 `env.json` 是包清单，`coverage.json` 记录网格覆盖。到 `workloads/post_compaction_prefill/` 查找用例，JSON 文件名去掉扩展名即为用例 ID。
- 自定义网格时，参考[默认配置](job.json)和[全量配置](job-full-grid.json)，按实际环境填写素材路径后执行 `dataforge workload build --config <job.json> --output <新包目录>`。

端到端运行和报告说明见 [AscendAgent-Benchmark 快速入门](https://gitcode.com/uto/AscendAgent-Benchmark/tree/feat/agent-hints-upstream/agent-hints_perfworkloads)。运行时可用 `--package` 指向生成的包目录（包含 `env.json`）。
