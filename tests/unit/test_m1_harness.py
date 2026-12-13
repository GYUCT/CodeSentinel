"""M1 纯离线白盒验收；仅在此文件使用 Fake LLM，不调用外部模型或后端服务。"""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
import pytest

from codesentinel.harness import (
    ChatClientProtocol, HookBus, SPAWN_TOOL_NAMES, SkillLoader, SubagentRunner,
    TodoItem, TodoManager, build_default_security_hooks,
    execute_tool_call_with_hooks, execute_tool_calls_with_hooks,
    make_path_sandbox_hook, make_readonly_sql_hook, make_shell_security_hook,
    validate_readonly_sql, validate_shell_command, validate_workspace_path,
)
from codesentinel.harness.subagent import _prepare_assistant
from codesentinel.llm.client import ChatResult, DeepSeekChatClient


pytestmark = pytest.mark.offline


def _call(name: str, arguments: Any = None, call_id: str = "original-id") -> dict[str, Any]:
    """构造原生 OpenAI 工具调用，字符串参数直接保留以覆盖畸形 JSON。"""
    return {
        "id": call_id, "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(
                {} if arguments is None else arguments
            ),
        },
    }


def _schema(name: str) -> dict[str, Any]:
    """提供真实形状的函数 schema；不在生产目录放置任何替身。"""
    return {"type": "function", "function": {
        "name": name, "description": "离线工具",
        "parameters": {"type": "object", "properties": {}},
    }}


def _reply(content: str | None, calls: list[dict[str, Any]] | None = None) -> ChatResult:
    """复用 M0 ChatResult 结构，并故意保留空列表以验证历史清理。"""
    return {
        "assistant": {"role": "assistant", "content": content, "tool_calls": calls or []},
        "finish_reason": "tool_calls" if calls else "stop",
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def _echo(arguments: dict[str, Any]) -> str:
    """离线 handler 返回输入文本，用真实执行分发校验配对而非伪造执行器结果。"""
    return str(arguments.get("value", "ok"))


class ScriptedChatClient:
    """只供 tests/unit 的有序 Fake LLM，完整复刻 M0 协议并保存请求快照。"""

    def __init__(self, replies: list[ChatResult]) -> None:
        """复制预设结果和独立请求日志，避免测试之间共享消息对象。"""
        self.replies = deepcopy(replies)
        self.requests: list[dict[str, Any]] = []

    async def chat_with_tools(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """保存请求后逐条返回；脚本耗尽即失败，防止无限循环被测试悄悄掩盖。"""
        self.requests.append(deepcopy({
            "messages": messages, "tools": tools, "temperature": temperature,
            "max_tokens": max_tokens, "response_format": response_format,
        }))
        if not self.replies:
            raise AssertionError("Fake LLM 脚本已耗尽")
        return self.replies.pop(0)


async def test_pre_tool_short_circuit_and_original_id(caplog: pytest.LogCaptureFixture) -> None:
    """拒绝后 handler 与后续前置钩子均零次执行，结果必须原样保留 ID 和拒绝格式。"""
    visited: list[str] = []
    bus = HookBus()

    def allow(**kwargs: Any) -> None:
        """记录第一个同步钩子。"""
        visited.append("allow")

    async def deny(**kwargs: Any) -> str:
        """异步钩子返回可审计拒绝理由。"""
        visited.append("deny")
        return "禁止危险操作"

    def never(**kwargs: Any) -> None:
        """短路之后禁止到达此钩子。"""
        raise AssertionError("短路失效")

    def handler(args: dict[str, Any]) -> str:
        """被拦截工具绝不能执行。"""
        raise AssertionError("被拦截的 handler 被执行")

    bus.register("PreToolUse", allow)
    bus.register("PreToolUse", deny, name="policy")
    bus.register("PreToolUse", never)
    output = await execute_tool_call_with_hooks(
        _call("shell", {"command": "rm -rf x"}, "id-kept-001"), {"shell": handler}, bus
    )
    assert output == {
        "role": "tool", "tool_call_id": "id-kept-001", "content": "[BLOCKED] 禁止危险操作",
    }
    assert visited == ["allow", "deny"]
    event = next(json.loads(record.message) for record in caplog.records
                 if "hook.pre_tool_blocked" in record.message)
    assert event["hook_name"] == "policy"
    assert event["tool_call_id"] == "id-kept-001"


@pytest.mark.parametrize("event", ["UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"])
async def test_hook_events_sync_async_order(event: Any) -> None:
    """四个阶段均兼容同步/异步钩子，并保持注册顺序与非空结果收集。"""
    order: list[str] = []
    bus = HookBus()

    def first(**kwargs: Any) -> str:
        """同步返回提示文本。"""
        order.append("first")
        return "a"

    async def second(**kwargs: Any) -> str:
        """异步返回提示文本。"""
        order.append("second")
        return "b"

    def empty(**kwargs: Any) -> str:
        """空字符串不进入提示集合。"""
        order.append("empty")
        return ""

    bus.register(event, first, name="one")
    bus.register(event, second, name="two")
    bus.register(event, empty, name="three")
    assert bus.list_hooks(event) == ["one", "two", "three"]
    exposed = bus.list_hooks(event)
    exposed.clear()
    assert await bus.emit(event, sample=True) == ["a", "b"]
    assert order == ["first", "second", "empty"]


@pytest.mark.parametrize("arguments", ["{bad", "[]", "null", "42", '"text"', {"not": "json-text"}])
async def test_bad_json_always_returns_original_tool_id(arguments: Any) -> None:
    """JSON 语法错、非对象及非文本 arguments 都回填一次，绝不执行 handler。"""
    call = _call("echo", call_id="bad-json")
    call["function"]["arguments"] = arguments
    output = await execute_tool_call_with_hooks(call, {"echo": _echo}, HookBus())
    assert output["role"] == "tool"
    assert output["tool_call_id"] == "bad-json"
    assert output["content"].startswith("[ERROR]")


async def test_mixed_batch_pairing_and_post_error_metadata() -> None:
    """同批解析失败、未知工具、拒绝、异常与成功全部按序回填，PostToolUse 保留错误与耗时。"""
    bus = HookBus()
    posts: list[dict[str, Any]] = []

    def policy(**kwargs: Any) -> str | None:
        """只拒绝 block，保留其他实际执行路径。"""
        return "policy" if kwargs["tool_name"] == "block" else None

    def post(**kwargs: Any) -> None:
        """保存后置执行元数据。"""
        posts.append(kwargs)

    def fail(args: dict[str, Any]) -> str:
        """模拟真实工具代码抛出的普通运行时异常。"""
        raise RuntimeError("真实 handler 异常")

    async def success(args: dict[str, Any]) -> str:
        """验证异步 handler 的输出被真正 await。"""
        return "async-ok"

    bus.register("PreToolUse", policy)
    bus.register("PostToolUse", post)
    calls = [
        _call("echo", "{", "parse"), _call("missing", {}, "unknown"),
        _call("block", {}, "blocked"), _call("fail", {}, "failed"),
        _call("async", {}, "async"), _call("echo", {"value": "sync-ok"}, "sync"),
    ]
    context = {"session_id": "offline"}
    outputs = await execute_tool_calls_with_hooks(
        calls, {"echo": _echo, "block": _echo, "fail": fail, "async": success}, bus, context
    )
    assert [result["tool_call_id"] for result in outputs] == [call["id"] for call in calls]
    assert all(result["role"] == "tool" for result in outputs)
    assert [result["content"].split()[0] for result in outputs] == [
        "[ERROR]", "[ERROR]", "[BLOCKED]", "[ERROR]", "async-ok", "sync-ok",
    ]
    assert [event["tool_call_id"] for event in posts] == ["failed", "async", "sync"]
    assert [event["is_error"] for event in posts] == [True, False, False]
    assert all(isinstance(event["duration_ms"], float) and event["duration_ms"] >= 0 for event in posts)
    assert all(event["context"] is context for event in posts)
    assert posts[0]["output"] == outputs[3]["content"]


async def test_hook_exceptions_are_fail_closed_and_do_not_destroy_results() -> None:
    """前置异常从严拒绝；后置异常不覆盖工具结果且不阻碍后续审计钩子。"""
    visited: list[str] = []

    def broken(**kwargs: Any) -> None:
        """抛出策略或埋点异常。"""
        raise RuntimeError("hook-broken")

    def healthy(**kwargs: Any) -> None:
        """后续埋点仍必须收到通知。"""
        visited.append("post")

    bus = HookBus()
    bus.register("PreToolUse", broken)
    rejected = await execute_tool_call_with_hooks(_call("echo"), {"echo": _echo}, bus)
    assert rejected["content"].startswith("[BLOCKED]")
    assert rejected["tool_call_id"] == "original-id"
    bus = HookBus()
    bus.register("PostToolUse", broken)
    bus.register("PostToolUse", healthy)
    accepted = await execute_tool_call_with_hooks(_call("echo"), {"echo": _echo}, bus)
    assert accepted["content"] == "ok"
    assert visited == ["post"]


@pytest.mark.parametrize("command", [
    "echo ok && rm -rf /tmp/x", "ls; rm -rf .", "echo $(rm -rf /)",
    "echo " + chr(96) + "rm -rf /" + chr(96),
    "git status | xargs rm", "git push --force", "echo hi > secret.txt",
    "echo hi >> secret.txt", "cat <(ls)", "ls\r rm -rf x",
    "echo 'unterminated", 'echo "unterminated', "echo ok\n/bin/rm -rf x",
    "git branch new-branch", "git branch -D victim", "git branch --list --delete victim",
    "git diff --output=secret.txt", "git diff --out=secret.txt", "git -c alias.status=push status",
    "git grep --open-files-in-pager pattern", "git grep --open-files=bad pattern", "echo $DANGEROUS", "r^m /q x",
])
def test_shell_bypasses_blocked(command: str) -> None:
    """复合段、替换、重定向、未闭合引号和只读 git 名称下的写操作均拒绝。"""
    assert validate_shell_command(command) is not None


@pytest.mark.parametrize("executable", [
    "rm", "rmdir", "del", "erase", "rd", "mkfs", "dd", "shutdown", "reboot",
    "halt", "poweroff", "kill", "killall", "pkill", "chmod", "chown", "sudo", "su",
    "mv", "cp", "tee", "curl", "wget", "nc", "ncat", "ssh", "scp", "python",
    "python3", "powershell", "pwsh", "cmd", "bash", "sh", "xargs",
    "/bin/rm", "RM.EXE", "python3.12", "mkfs.ext4",
])
def test_shell_forbidden_executables(executable: str) -> None:
    """完整覆盖施工单黑名单及常见路径/后缀，不能只拦截几个示例字符串。"""
    assert validate_shell_command(f"echo safe && {executable} arg") is not None


@pytest.mark.parametrize("command", [
    "git status", "git diff --stat", "git --no-pager log -3", "git show HEAD",
    "git branch", "git branch --list feature/*", "git branch --contains HEAD",
    "ls -la", "echo safe && git rev-parse HEAD",
])
def test_shell_readonly_commands_allowed(command: str) -> None:
    """普通只读子命令通过；守卫不会真的启动任何 Shell。"""
    assert validate_shell_command(command) is None


@pytest.mark.parametrize("sql", [
    "SELECT 1; DROP TABLE orders;", "/* safe */ DELETE FROM orders",
    "-- safe\nUPDATE orders SET status = 1", "EXPLAIN DELETE FROM orders",
    "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
    "SELECT * INTO tmp FROM orders", "SELECT * FROM orders FOR UPDATE",
    "SELECT * FROM orders FOR SHARE", "SELECT * FROM orders FOR NO KEY UPDATE",
    "SELECT * FROM orders FOR KEY SHARE", "SELECT * FROM orders FOR /* safe */ SHARE",
    "SELECT 1;;", "SELECT 'unterminated", "SELECT 1 /* unterminated",
    "SELECT 1 /*!50000 INTO OUTFILE 'secret' */",
    "SELECT 1 /*M! INTO OUTFILE 'secret' */",
    "SELECT 1 /* outer /* inner */ INTO OUTFILE 'secret' */",
    "SELECT $$ unsafe; DROP $$", "SELECT 'a\\'; DROP TABLE orders; --'",
])
def test_sql_writes_locks_and_ambiguous_lexing_blocked(sql: str) -> None:
    """扫描全语句而非只看开头，并阻断所有行锁、执行性注释及歧义转义。"""
    assert validate_readonly_sql(sql) is not None


@pytest.mark.parametrize("keyword", [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "GRANT", "REVOKE",
    "COPY", "CREATE", "REPLACE", "MERGE", "CALL", "EXEC", "EXECUTE", "VACUUM",
    "LOCK", "SET", "INTO",
])
def test_sql_forbidden_words_scanned_after_readonly_prefix(keyword: str) -> None:
    """白名单前缀不能掩盖后续写/锁关键字，大小写与换行不改变拦截。"""
    assert validate_readonly_sql(f"EXPLAIN /* prefix */\n{keyword.lower()} orders") is not None


@pytest.mark.parametrize("sql", [
    "SELECT id FROM orders WHERE remark = '-- safe; not drop'",
    "SELECT 'it''s -- safe; not DROP', id FROM orders;",
    "SELECT '/* DELETE */; FOR SHARE', id FROM orders",
    "EXPLAIN (FORMAT JSON) SELECT * FROM orders",
    "EXPLAIN FORMAT=JSON SELECT * FROM orders",
    "/* safe */ SELECT 1; -- trailing ; DROP inside comment",
    "WITH recent AS (SELECT id FROM orders) SELECT * FROM recent",
    "SELECT updated_at, shareholder FROM orders", "SHOW INDEX FROM orders",
    "DESCRIBE orders", "DESC orders", 'SELECT "DROP", "semi;colon" FROM orders',
])
def test_sql_strings_comments_and_readonly_queries_allowed(sql: str) -> None:
    """字符串中的注释符/分号/关键词均是数据；双写单引号不能破坏词法状态。"""
    assert validate_readonly_sql(sql) is None


@pytest.mark.parametrize("path", [
    "../outside.txt", "", "x\x00y", ".env", ".env.local", ".ENV.production",
    "server.key", "TLS.PEM", "client.p12", ".env:stream",
])
def test_workspace_sensitive_and_traversal_paths_blocked(path: str, tmp_path: Path) -> None:
    """空路径、穿越、凭据与 Windows ADS 均拒绝，不需要真正读取敏感内容。"""
    root = tmp_path / "workspace"
    root.mkdir()
    assert validate_workspace_path(path, root) is not None


def test_workspace_actual_paths_and_absolute_escape(tmp_path: Path) -> None:
    """在真实临时目录上解析文件与绝对路径，允许模板且拒绝沙箱外文件。"""
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "readme.md").write_text("real file", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    assert validate_workspace_path(str(outside), root) is not None
    for path in ("src/readme.md", ".env.example", ".env.sample", ".env.template"):
        assert validate_workspace_path(path, root) is None
    assert validate_workspace_path(str(root / "src" / "readme.md"), root) is None


def test_workspace_real_symlink_or_windows_junction_escape(tmp_path: Path) -> None:
    """使用实际目录链接验证 resolve 包含关系；Windows 无符号链接权限时用真实 junction。"""
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside", encoding="utf-8")
    link = root / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            check=True, capture_output=True, text=True,
        )
    assert (link / "secret.txt").exists()
    assert validate_workspace_path("escape/secret.txt", root) is not None


async def test_guard_factories_check_all_fields_and_missing_arguments(tmp_path: Path) -> None:
    """自动识别参数字段；同时传安全/危险字段不能逃过任一守卫。"""
    bus = build_default_security_hooks(tmp_path)
    assert bus.list_hooks("PreToolUse") == ["shell_security", "readonly_sql", "path_sandbox"]
    for name, arguments in [
        ("other", {"command": "git status", "cmd": "rm -rf x"}),
        ("other", {"sql": "SELECT 1", "query": "SELECT 1 FOR SHARE"}),
        ("other", {"path": ".env.example", "file_path": "../outside"}),
        ("shell", {}), ("query_sql", {}),
        ("other", {"command": None}), ("other", {"sql": []}), ("other", {"path": 5}),
    ]:
        decision = await bus.emit_pre_tool_use(name, arguments, "all-fields")
        assert decision.blocked
    assert not (await bus.emit_pre_tool_use("other", {"value": 1}, "unrelated")).blocked
    custom = HookBus()
    custom.register("PreToolUse", make_shell_security_hook({"custom_shell"}))
    custom.register("PreToolUse", make_readonly_sql_hook({"custom_sql"}))
    custom.register("PreToolUse", make_path_sandbox_hook(tmp_path, ("source",)))
    assert (await custom.emit_pre_tool_use("custom_shell", {}, "a")).blocked
    assert (await custom.emit_pre_tool_use("custom_sql", {}, "b")).blocked
    assert (await custom.emit_pre_tool_use("other", {"source": ".env"}, "c")).blocked


def test_protocol_signature_exactly_matches_m0() -> None:
    """包括默认值、所有参数类型与 ChatResult 返回类型，协议不能退化为不兼容简写。"""
    expected = inspect.signature(DeepSeekChatClient.chat_with_tools)
    assert inspect.signature(ChatClientProtocol.chat_with_tools) == expected
    assert inspect.signature(ScriptedChatClient.chat_with_tools) == expected


@pytest.mark.parametrize("calls", [[], None])
def test_empty_tool_calls_removed_without_mutating_source(calls: Any) -> None:
    """M0 的空调用字段必须在写入子历史前清除，原返回对象保持原状。"""
    original = {"role": "assistant", "content": "done", "tool_calls": calls}
    prepared = _prepare_assistant(original)
    assert "tool_calls" not in prepared
    assert "tool_calls" in original


async def test_subagent_isolation_filtering_and_inherited_security(tmp_path: Path) -> None:
    """子 Agent 不持有父历史；派生工具双池剥离，高危 SQL 继承父策略且同 ID 回填。"""
    parent_messages = [{"role": "user", "content": "父任务"}, {"role": "assistant", "content": "父结论"}]
    original_parent = deepcopy(parent_messages)
    handler_calls: list[str] = []
    policy_contexts: list[dict[str, Any]] = []

    def dangerous_handler(args: dict[str, Any]) -> str:
        """真正执行到此处就代表安全继承失效。"""
        handler_calls.append("sql")
        return "unsafe"

    def record_context(**kwargs: Any) -> None:
        """父级自定义钩子也必须在子循环中保留。"""
        policy_contexts.append(kwargs["context"])

    names = ["query_sql", *sorted(SPAWN_TOOL_NAMES), "mcp__delegate_subagent"]
    schemas = [_schema(name) for name in names]
    handlers = {name: dangerous_handler for name in names}
    client = ScriptedChatClient([
        _reply(None, [_call("query_sql", {"sql": "SELECT * FROM orders FOR SHARE"}, "child-sql")]),
        _reply("未执行锁行 SQL；已保留拒绝证据。"),
        _reply("第二次独立任务完成。"),
    ])
    bus = build_default_security_hooks(tmp_path)
    bus.register("PreToolUse", record_context, name="parent_observer")
    runner = SubagentRunner(client, bus, schemas, handlers, max_turns=3, blocked_tool_names=frozenset())
    assert set(runner._tool_handlers) == {"query_sql"}
    assert [schema["function"]["name"] for schema in runner._tool_schemas] == ["query_sql"]
    assert runner._hook_bus is bus
    # 调用方随后修改 schema，不得复活已剥离的派生入口。
    schemas[0]["function"]["name"] = "spawn_subagent"
    assert runner._tool_schemas[0]["function"]["name"] == "query_sql"
    result = await runner.run("只调查子任务", context={"session_id": "parent"})
    assert result.content.startswith("未执行")
    assert result.turns_used == 2 and not result.hit_max_turns
    assert result.tool_calls_executed == 1
    assert (result.prompt_tokens, result.completion_tokens) == (14, 6)
    assert handler_calls == []
    assert parent_messages == original_parent
    assert all("父任务" not in json.dumps(request["messages"], ensure_ascii=False) for request in client.requests)
    tool_message = client.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "child-sql"
    assert tool_message["content"].startswith("[BLOCKED]")
    assert all([schema["function"]["name"] for schema in request["tools"]] == ["query_sql"]
               for request in client.requests)
    await runner.run("全新子任务", context={"session_id": "parent"})
    assert len(client.requests[2]["messages"]) == 2
    assert client.requests[2]["messages"][-1]["content"] == "全新子任务"
    # SQL 守卫短路后自定义钩子不会执行；另起安全子任务验证自定义父策略实际继承。
    safe_client = ScriptedChatClient([
        _reply(None, [_call("echo", {"value": "evidence"}, "safe")]), _reply("done"),
    ])
    await SubagentRunner(safe_client, bus, [_schema("echo")], {"echo": _echo}).run(
        "安全调查", context={"session_id": "parent"}
    )
    assert policy_contexts == [{"session_id": "parent"}]


async def test_hallucinated_spawn_cannot_bypass_filtered_handlers(tmp_path: Path) -> None:
    """即使 Fake LLM 无视 schema 强行派生，未知工具错误仍配对回填且不调用被剥离 handler。"""
    client = ScriptedChatClient([
        _reply(None, [_call("spawn_subagent", {}, "forbidden-spawn")]), _reply("cannot spawn"),
    ])
    runner = SubagentRunner(
        client, build_default_security_hooks(tmp_path),
        [_schema("spawn_subagent")], {"spawn_subagent": _echo},
    )
    result = await runner.run("task")
    assert result.turns_used == 2
    assert client.requests[0]["tools"] == []
    output = client.requests[1]["messages"][-1]
    assert output["tool_call_id"] == "forbidden-spawn" and "[ERROR]" in output["content"]


async def test_subagent_turn_limit_and_parent_summary_as_one_tool(tmp_path: Path) -> None:
    """持续工具循环严格封顶；父执行器只接收浓缩文字形成单条 tool 消息。"""
    client = ScriptedChatClient([
        _reply("调查中", [_call("echo", {}, "child-1")]),
        _reply(None, [_call("echo", {}, "child-2")]),
    ])
    bus = build_default_security_hooks(tmp_path)
    runner = SubagentRunner(client, bus, [_schema("echo")], {"echo": _echo}, max_turns=2)

    async def delegate(args: dict[str, Any]) -> str:
        """将子任务结果压成父工具的一条文本返回，不返回子历史。"""
        result = await runner.run(args["task"])
        assert result.hit_max_turns and result.turns_used == 2
        assert result.tool_calls_executed == 2
        assert (result.prompt_tokens, result.completion_tokens) == (14, 6)
        return result.content

    parent_output = await execute_tool_calls_with_hooks(
        [_call("spawn_subagent", {"task": "investigate"}, "parent-id")],
        {"spawn_subagent": delegate}, bus,
    )
    assert len(parent_output) == 1
    assert parent_output[0]["tool_call_id"] == "parent-id"
    assert parent_output[0]["content"].startswith("[MAX_TURNS]")
    assert "调查中" in parent_output[0]["content"]
    assert len(client.requests) == 2


@pytest.mark.parametrize("max_turns", [0, -1, True])
def test_subagent_rejects_invalid_turn_cap(max_turns: Any) -> None:
    """不能通过无效轮数配置解除有限循环。"""
    with pytest.raises(ValueError):
        SubagentRunner(ScriptedChatClient([]), HookBus(), [], {}, max_turns=max_turns)


def test_real_sop_catalog_and_load() -> None:
    """读取仓库中真实两份 SOP，目录仅有元数据，正文按白名单名称即时加载。"""
    skills_dir = Path(__file__).resolve().parents[2] / "skills"
    loader = SkillLoader(skills_dir)
    assert [meta.name for meta in loader.list_skills()] == ["mysql-slow-sql", "redis-stream-backlog"]
    catalog = loader.get_catalog_prompt()
    assert "mysql-slow-sql" in catalog and "redis-stream-backlog" in catalog
    assert "固定调查范围" not in catalog
    assert "XPENDING orders-stream order-group - + 20" not in catalog
    mysql = loader.load_skill("mysql-slow-sql")
    redis = loader.load_skill("redis-stream-backlog")
    assert "EXPLAIN FORMAT=JSON" in mysql and "最左前缀" in mysql and "回表" in mysql
    assert "XPENDING orders-stream order-group - + 20" in redis and "死信" in redis
    rejected = loader.load_skill("../.env")
    assert rejected.startswith("[ERROR]") and "mysql-slow-sql" in rejected


def test_skill_scan_does_not_read_body_and_load_reflects_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """禁止扫描时调用 read_text；更新正文后按需加载应看到新版本而非常驻旧正文。"""
    skill = tmp_path / "sample" / "SKILL.md"
    skill.parent.mkdir()
    header = "---\nname: sample\ndescription: one sentence\ntags: [test]\n---\n"
    skill.write_text(header + "OLD_BODY\n" * 10000, encoding="utf-8")

    def forbid_full_read(*args: Any, **kwargs: Any) -> str:
        """扫描阶段完整读取正文会让测试立即失败。"""
        raise AssertionError("扫描不应 read_text")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", forbid_full_read)
        loader = SkillLoader(tmp_path)
        assert "OLD_BODY" not in loader.get_catalog_prompt()
        assert loader.load_skill("../.env").startswith("[ERROR]")
    assert set(vars(loader)) == {"_root", "_index"}
    skill.write_text(header + "NEW_BODY", encoding="utf-8")
    assert loader.load_skill("sample").endswith("NEW_BODY")


@pytest.mark.parametrize("header", [
    "no frontmatter", "---\nname: test\n",
    "---\nname: ../escape\ndescription: x\n---\n",
    "---\nname: test\ndescription: x\ntags: wrong\n---\n",
    "---\nname: test\ndescription: [not, string]\n---\n",
    "---\nname: test\ndescription: [broken\n---\n",
])
def test_skill_invalid_metadata_fails_closed(header: str, tmp_path: Path) -> None:
    """非法或未闭合元数据不能混入索引，更不能被 YAML 任意构造器执行。"""
    path = tmp_path / "sample" / "SKILL.md"
    path.parent.mkdir()
    path.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError):
        SkillLoader(tmp_path)


def test_skill_duplicate_names_rejected(tmp_path: Path) -> None:
    """不按扫描顺序静默覆盖同名技能。"""
    for directory in ("one", "two"):
        path = tmp_path / directory / "SKILL.md"
        path.parent.mkdir()
        path.write_text("---\nname: same\ndescription: same\n---\nbody", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        SkillLoader(tmp_path)


def test_todo_invariant_and_failed_update_is_atomic() -> None:
    """多个进行中条目必须拒绝；失败不清除旧任务或其提醒计数。"""
    manager = TodoManager()
    manager.update_todos([TodoItem("1", "调查 SQL", "in_progress")])
    manager.tick_turn()
    before = manager.render_summary()
    with pytest.raises(ValueError, match="in_progress"):
        manager.update_todos([
            TodoItem("1", "调查", "in_progress"), TodoItem("2", "归纳", "in_progress"),
        ])
    assert manager.render_summary() == before
    assert manager.turns_since_update == 1


def test_todo_nudge_timing_reset_and_mutable_aliases() -> None:
    """正好三轮出现顺风车提醒；已完成项不进入提醒，输入/返回对象不能旁路破坏不变式。"""
    manager = TodoManager()
    original = TodoItem("1", "处理中", "in_progress")
    returned = manager.update_todos([
        original, {"id": "2", "title": "等待权限", "status": "blocked"},
        {"id": "3", "title": "已经完成", "status": "completed"},
    ])
    original.title = "外部污染"
    returned[0].status = "completed"
    assert "外部污染" not in manager.render_summary()
    assert "in_progress" in manager.render_summary()
    assert manager.has_incomplete()
    assert manager.build_nudge_if_needed() is None
    for turn in (1, 2):
        assert manager.tick_turn() == turn
        assert manager.build_nudge_if_needed() is None
    assert manager.tick_turn() == 3
    nudge = manager.build_nudge_if_needed()
    assert nudge is not None and "处理中" in nudge and "等待权限" in nudge
    assert "已经完成" not in nudge
    manager.update_todos([{"id": "1", "title": "已更新", "status": "pending"}])
    assert manager.turns_since_update == 0 and manager.build_nudge_if_needed() is None
    manager.update_todos([TodoItem("1", "完成", "completed")])
    for _ in range(4):
        manager.tick_turn()
    assert not manager.has_incomplete()
    assert manager.build_nudge_if_needed() is None
    manager.update_todos([])
    assert manager.render_summary() == "（暂无任务）"


@pytest.mark.parametrize("items", [
    [{"id": "", "title": "x"}], [{"id": "1", "title": ""}],
    [{"id": "1", "title": "x"}, {"id": "1", "title": "y"}],
    [{"id": "1", "title": "x", "status": "unknown"}],
    [{"id": "1", "title": "x", "note": None}], [{"id": "1"}],
    [{"id": "1", "title": "x", "extra": "bad"}],
])
def test_todo_invalid_data_rejected(items: Any) -> None:
    """空/重复 ID、非法状态和缺失字段均在提交前拒绝。"""
    with pytest.raises(ValueError):
        TodoManager().update_todos(items)


def test_todo_capacity_and_constructor_limits() -> None:
    """条目上限和提醒间隔不能被零/负数配置关闭。"""
    with pytest.raises(ValueError):
        TodoManager(max_items=1).update_todos([TodoItem("1", "a"), TodoItem("2", "b")])
    for kwargs in ({"max_items": 0}, {"nudge_interval_turns": 0}, {"max_items": True}):
        with pytest.raises(ValueError):
            TodoManager(**kwargs)
