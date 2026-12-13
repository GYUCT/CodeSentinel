# CodeSentinel

面向后端故障诊断与代码审计的 Python 智能体。用 LangGraph 编排诊断循环，通过只读工具收集证据，结合知识库检索和独立的目标评估器生成结论。FastAPI 提供普通请求和 SSE 流式接口。

## 离线验证

在仓库根目录使用 Python 3.11 或更高版本和 Git。建议先创建并激活虚拟环境。安装依赖后，以下测试和评测无需模型密钥。

```bash
python -m pip install -e .
python -m pytest -q -m "not integration" -o log_cli=false
python eval/run_e1_three_stage_benchmark.py --mode offline
```

离线评测用 25 道题对比三个阶段，包含故障注入。结果用于验证流程，不能代表真实模型表现。评测报告写入 `eval/reports/`，运行轨迹保存在 `.runtime_data/`。

## 启动本地服务

复制 `.env.example` 为 `.env`，在本地填写 `LLM_API_KEY`，将 `TARGET_REPO_ROOT` 指向获准诊断的代码目录。使用外部模型时，请先确认允许向服务商提交诊断请求和相关代码片段。

默认使用内存检索与本地向量模式。启用 PostgreSQL 前，请准备带 pgvector 的数据库并检查 [初始化脚本](src/codesentinel/db/schema.sql)。按需填写 `PG_DSN` 和 `REDIS_URL`。建议使用独立测试环境。

```bash
python -m uvicorn codesentinel.api.app:app --host 127.0.0.1 --port 8000
```

启动后打开 [交互式接口文档](http://127.0.0.1:8000/docs)。可先用 `GET /health` 检查服务，再向 `POST /api/v1/sessions/diagnose` 提交请求。

```json
{"mode":"FAULT_DIAGNOSIS","prompt":"Redis Stream 出现消息积压，需要先检查哪些证据？"}
```

## 代码导航

- [诊断图](src/codesentinel/graph/) 与 [执行约束](src/codesentinel/harness/) 负责工具调用、失败熔断、上下文压缩、目标评估和追踪。
- [检索](src/codesentinel/rag/) 和 [诊断工具](src/codesentinel/mcp/) 配合 [知识库](knowledge_base/) 与 [排障技能](skills/) 使用。
- [运行时](src/codesentinel/runtime/) 管理后台任务与可恢复工作流。[API](src/codesentinel/api/) 提供诊断、轨迹查询和代码审计入口。
- [测试](tests/) 与 [评测](eval/) 包含离线用例、集成测试及对比实验。集成测试需要单独配置外部服务。

请将凭据、原始日志、运行轨迹和评测报告保留在本地。
