# 父子会话 KV 保留优先级数据包生成指南

父会话等待子任务返回时，子会话的新请求会占用缓存。本场景比较提高父会话的 KV 缓存保留优先级前后，父会话恢复推理时的缓存命中量、首 token 延迟（TTFT）和完整任务耗时。

## 生成数据包

请先按[生成总览](../README.md)安装 DataForge。在 DataDesigner 仓库根目录执行以下命令，下载 Qwen3-4B-Instruct-2507 的分词器并核对 SHA-256，无需下载模型权重。

```bash
mkdir -p outputs
curl -fL --retry 3 -o outputs/tokenizer.json \
  https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json
echo 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  outputs/tokenizer.json' | sha256sum -c -
```

确认摘要校验通过后，使用原始文件生成数据包。重新格式化 JSON 会改变文件摘要。

```bash
bash examples/perfworkload/subagent_cache_priority/prepare.sh \
  --tokenizer outputs/tokenizer.json --output outputs/subagent_cache_priority
```

## 用例参数

| 参数 | 取值 |
|---|---|
| 父会话恢复次数 | 1、3 |
| 父会话每次输出的 token 数 | 128、256、512 |
| 子会话每次输出的 token 数 | 16、32、64 |

以上参数组成 18 种配置，每种配置生成 3 份等长输入，共 54 个用例。输入取自 SWE-bench Verified 的 500 条问题记录。三份样本分别使用互不重叠的问题集合。同一编号的样本在不同输出长度下使用相同的输入，便于比较。默认随机种子为 `20261222`，相同参数和分词器可重建相同输入。

## 解读用例

以 `resume3.parent256.child64.sample02` 为例，父会话恢复 3 次，每次推理输出 256 个 token，子会话每次推理输出 64 个 token，使用第 2 份输入。

1. 父会话先读入 40,960 个 token 的正文。
2. 每批新建 5 个子会话。B 至 E 各读入 3,072 个 token，A 读入 4,096 个 token 并先结束。
3. 父会话追加 1,024 个 token 恢复推理。随后 B 至 E 各追加 512 个 token，再推理一次并结束。
4. 依次完成 3 批子任务后，父会话再追加 1,024 个 token 做最终汇总。

单次恢复用例只执行 1 批子任务，父会话恢复时追加 4,096 个 token，最终汇总时追加 2,048 个 token。以上正文长度不含角色前缀和聊天模板。

## 查看数据包

从 `coverage.json` 中选择用例 ID，在 `workloads/` 中打开同名 JSON 文件。`steps` 按请求顺序记录会话标识（`role`）、批次（`wave`）、执行阶段（`stage`）和输出长度（`output`）。

每步的 `content_ref` 指向一份正文资源。去掉 `sha256:` 前缀后，即可在 `resources/<摘要>.json` 中找到对应文件。相同的正文和来源只保存一份。

- `content` 保存任务说明、问题编号和问题描述。最后一条描述可能按 token 预算截取。
- `source_ids` 按顺序记录 SWE-bench Verified 问题编号。可通过 `generation/subagent_cache_priority.json` 中的 `source.resource` 找到原始问题快照。

回放时将步骤中的 `prefix` 与资源中的 `content` 直接拼接。`input_tokens` 为拼接后的 token 数。推理服务统计的完整输入还包括聊天模板和已有会话历史。

## 运行实验

在 [AscendAgent-Benchmark](https://gitcode.com/Ascend/AscendAgent-Benchmark) 仓库中，参照 `agent-hints_perfworkloads/subagent_cache_priority/README.md` 运行实验并查看报告。用 `--package` 指定包含 `env.json` 的数据包目录，用 `--case` 指定用例 ID。

两组实验共用同一份数据包。Benchmark 将对照组的父子会话均设为 `Normal`，实验组仅将父会话设为 `High`，无需为两组分别生成数据包。
