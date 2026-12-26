# 多会话定向驱逐数据包生成指南

当多个会话共享缓存时，新请求可能占用空闲会话原本使用的缓存空间。本场景比较其他会话压缩后，主动清理旧缓存和保留旧缓存两种方式对目标会话恢复推理的影响。默认生成 32 个用例，所选 Harbor 提交需包含至少 12 个不同的 SWE-bench Verified 问题。

## 生成数据包

请先按[生成总览](../README.md)安装 DataForge，准备 Harbor 仓库和分词器。将下方命令中的 `/path/to/harbor` 替换为本地 Harbor 仓库路径，在 DataDesigner 仓库根目录执行。

```bash
bash examples/perfworkload/multi_session_cache_eviction/prepare.sh --repo /path/to/harbor --output outputs/multi_session_cache_eviction
```

## 用例参数

每个用例先建立一组初始会话，再引入新的会话增加缓存压力。下表列出各组新增的会话数。列标题中的 token 数表示每个新增会话的正文预算。

| 初始会话数 | low（32,000 token） | high（50,000 token） |
|---|---:|---:|
| 3 | 8 | 5 |
| 5 | 6 | 4 |
| 6 | 5 | 4 |
| 8 | 4 | 4 |

每种组合都包含四种目标会话正文预算，分别为 2,048、4,096、8,192 和 16,384 token。每个待压缩会话的正文预算为 21,504 token。宿主提示和消息模板会增加实际输入长度。

## 解读用例

以 `init5.pressure6.target8192.low` 为例，执行顺序如下。

1. 按 Q5 至 Q1 的顺序建立 5 个会话。目标会话 Q5 的正文预算为 8,192 token。首次请求完成后，Q5 保持空闲。
2. 依次压缩 Q1 至 Q4。开启组请求推理服务清理这 4 个会话的旧缓存，关闭组不发送清理请求。
3. 依次向 6 个新会话 Q6 至 Q11 发送请求，每个会话的正文预算为 32,000 token。
4. 在 Q5 中继续提问，比较两组的缓存命中量和首 token 延迟（TTFT）。

## 查看数据包

从 `coverage.json` 中选择用例 ID，在 `workloads/` 中打开同名 JSON 文件。`structure` 中的 `fill`、`compact` 和 `pressure` 分别记录初始请求、压缩操作和新增请求的会话顺序。每个会话使用不同的 SWE-bench Verified 问题。

## 运行实验

在 [AscendAgent-Benchmark](https://gitcode.com/Ascend/AscendAgent-Benchmark) 仓库中，参照 `agent-hints_perfworkloads/multi_session_cache_eviction/README.md` 运行实验并查看报告。用 `--package` 指定包含 `env.json` 的数据包目录，用 `--case` 指定用例 ID。

相同的请求量在不同缓存容量下可能产生不同的驱逐效果。可在 Benchmark 中根据实际环境校准压力，并单独保存校准配置，无需重新生成数据包。
