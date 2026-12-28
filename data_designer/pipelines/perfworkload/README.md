# Agent Hint 数据包生成模块

本模块负责生成和校验 Agent Hint 数据包。本文介绍各模块的职责，以及新增场景和验证改动的方法。生成数据包的操作步骤见[使用指南](../../../examples/perfworkload/README.md)。

## 公共模块

- [prepare.py](prepare.py) 解析生成参数，准备作业配置，在临时目录构建并深度校验数据包。
- [api.py](api.py) 通过 `_SCENARIOS` 选择场景，写入文件清单和摘要，读取数据包时检查完整性。
- [_common.py](_common.py) 提供公共字段检查和 JSON 读写。
- [swebench_seed_data.py](swebench_seed_data.py) 解析 Harbor Git 提交，读取和校验问题记录。
- [tokenization.py](tokenization.py) 加载分词器并校验资源摘要。

## 父子会话 KV 保留优先级

[生成器](subagent_cache_priority/subagent_cache_priority.py) 按[参数配置](subagent_cache_priority/profile.py)生成 54 个用例。[校验模块](subagent_cache_priority/validation.py)检查父子会话的执行顺序、输入长度和参数覆盖范围。此场景使用随包提供的 SWE-bench Verified 问题快照。

## 新增场景

1. 创建以场景名命名的 Python 包。在同名模块中实现用例生成逻辑，在 `validation.py` 中实现结构校验和确定性重建。
2. 在 `__init__.py` 中导出场景标识 `SCENARIO`、运行方式 `REALIZATION`、所需能力 `CAPABILITIES`，以及构建函数 `build_files` 和校验函数 `verify`。
3. 在 `api.py` 的 `_SCENARIOS` 中注册场景。生成命令会从该注册表读取可用场景。

如果全量生成需要额外的默认参数，请导出 `PREPARE_OPTIONS`。如果支持从单个任务目录生成作业，请导出 `build_job`。

## 回归测试

按使用指南安装依赖后，在仓库根目录运行 `python -m unittest discover -s tests/perfworkload`。
对比生成结果时，请固定 Harbor 提交、分词器、随机种子和参数网格。校验时请使用与数据包目录布局匹配的版本。
