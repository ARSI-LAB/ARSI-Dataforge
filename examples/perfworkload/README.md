# Agent Hint 数据包生成指南

Agent Hint 让应用向推理服务提供与会话和缓存管理有关的提示。下列环境包提供可复现的工作负载，用于观察缓存保留和预热对续跑的影响。

DataDesigner 负责生成和校验数据包。AscendAgent-Benchmark 存放已发布的数据包，提供端到端运行和报告。生成数据包只需本地素材和 tokenizer。

| 场景 | 用途 |
|---|---|
| [工具等待](tool_gap/README.md) | 比较 Hint 关闭和开启时，等待工具返回后的缓存命中和首 token 延迟。 |
| [多会话定向驱逐](multi_session_cache_eviction/README.md) | 比较缓存压力下目标会话的缓存命中量和首 token 延迟。 |
| [压缩后预热](post_compaction_prefill/README.md) | 在压缩后使用相同的暂停时长，比较直接等待和期间预热两组的续跑缓存命中及首 token 延迟。 |
| [父子会话 KV 保留优先级](subagent_cache_priority/README.md) | 比较子会话争用缓存时，提高父会话的保留优先级对恢复推理和完整任务耗时的影响。 |

## 环境准备

### 安装 DataForge

以下命令适用于 Linux 或 WSL 的 Bash 环境。请使用 Python 3.10 或更高版本，在 DataDesigner 仓库根目录执行。

```bash
python -m pip install -e '.[perfworkload]'
```

### 准备 SWE-bench Verified 数据

父子会话 KV 保留优先级使用内置的问题快照，无需准备 Harbor 仓库。

其他三个场景需要准备一份本地 Harbor Git 仓库，确保所选提交包含 `datasets/swebench-verified/`。生成脚本默认读取当前提交（`HEAD`），不包含工作区中尚未提交的修改。

如需复现某次生成结果，可通过 `--revision` 指定提交，也可以在作业配置中设置 `input.revision`。两种方式均支持分支名、标签和提交哈希。使用 Harbor 快照生成的压缩后预热包将实际提交哈希写入 `generation/` 目录。旧版工具等待集合将提交哈希记录在集合根目录的 `index.json` 中，集合内的包由显式用例生成，没有 `generation/` 目录。

### 准备分词器

父子会话 KV 保留优先级使用 Qwen3-4B-Instruct-2507 的 `tokenizer.json`，通过 `--tokenizer` 指定文件。无需下载模型权重。

其他三个场景共用[分词器配置](tokenizer/tokenizer-profile.json)。以下命令将对应版本的 Qwen2.5 分词器下载到配置指定的目录。

```bash
tokenizer_dir=examples/perfworkload/tokenizer/qwen2.5
base=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a354
mkdir -p "$tokenizer_dir"
curl -fL "$base/tokenizer.json" -o "$tokenizer_dir/tokenizer.json" &&
  curl -fL "$base/tokenizer_config.json" -o "$tokenizer_dir/tokenizer_config.json"
```

如需使用其他分词器配置，请在生成命令中通过 `--tokenizer-job` 指定配置文件路径。

## 生成数据包

请按上表中的场景指南运行对应的 `prepare.sh`。需要 Harbor 的场景用 `--repo` 指向本地仓库。请为 `--output` 指定尚不存在的目录。

## 校验数据包

对单个数据包执行深度校验时，请指定包含 `env.json` 的目录。若输出为集合，请选择集合内的具体数据包。

```bash
dataforge workload verify --package /path/to/package --deep
```

校验时会检查文件清单。请将测试脚本和实验报告保存在数据包目录之外，避免因目录中含有清单以外的文件而导致校验失败。

## 选择用例并运行实验

| 文件或目录 | 内容 |
|---|---|
| `env.json` | 场景名称、用例数、随机种子、文件清单及校验摘要 |
| `coverage.json` | 各场景的参数覆盖情况 |
| `workloads/` | 用例定义，每个用例对应一个 JSON 文件 |
| `generation/` | 重建用例所需的种子记录和生成配置 |
| `resources/`、`tokenizers/` | 用例引用的正文和分词器资源 |

根据 `coverage.json` 确认参数覆盖情况，再从 `workloads/` 中选择用例。文件名去掉 `.json` 后即为用例 ID。在 Benchmark 中运行实验时，将 `--package` 设为包含 `env.json` 的数据包目录，将 `--case` 设为该用例 ID。

如需修改生成逻辑或新增场景，请参阅[模块分工与回归测试](../../data_designer/pipelines/perfworkload/README.md)。
