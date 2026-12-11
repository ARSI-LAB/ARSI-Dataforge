# Agent Hint 数据包生成指南

Agent Hint 让应用向推理服务提供与会话和缓存管理有关的提示。下列环境包提供可复现的工作负载，用于观察缓存保留和预热对续跑的影响。

DataDesigner 负责生成和校验数据包。AscendAgent-Benchmark 存放已发布的数据包，提供端到端运行和报告。生成数据包只需本地素材和 tokenizer。

| 场景 | 用途 |
|---|---|
| [工具等待](tool_gap/README.md) | 比较 Hint 关闭和开启时，等待工具返回后的缓存命中和首 token 延迟。 |
| [压缩后预热](post_compaction_prefill/README.md) | 在压缩后使用相同的暂停时长，比较直接等待和期间预热两组的续跑缓存命中及首 token 延迟。 |

## 环境准备

在 Linux 或 WSL 的 Bash 中进入 DataDesigner 仓库根目录，安装 DataForge。

```bash
python -m pip install -e '.[perfworkload]'
```

下面两个生成脚本以 Harbor 仓库中的 SWE-bench Verified 任务为种子数据。请准备包含该数据集的本地 Harbor Git 检出。脚本默认读取 DataForge 指定的 Git 提交，也可用 `--revision` 选择同一仓库中包含该数据集的其他提交。下载固定版本的 Qwen2.5 tokenizer：

```bash
tokenizer_dir=examples/perfworkload/tokenizer/qwen2.5
base=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a354
mkdir -p "$tokenizer_dir"
curl -fL "$base/tokenizer.json" -o "$tokenizer_dir/tokenizer.json" &&
  curl -fL "$base/tokenizer_config.json" -o "$tokenizer_dir/tokenizer_config.json"
```

两个生成脚本默认读取[仓内 tokenizer 配置](tokenizer/tokenizer-profile.json)，也可传入 `--tokenizer-job` 指定配置。按场景指南选择生成规模，并指定尚不存在的输出路径。
