"""Dụng cụ dùng chung cho test: nạp module agent với DB giả và LLM chạy theo kịch bản."""
import importlib
import sys
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage


def import_agent_modules(fake_db: bool = True):
    """Import src.agent.tools và src.agent.agent.

    tools.py kết nối Neo4j/Qdrant ngay lúc import, nên với fake_db=True hai class này được thay bằng
    MagicMock trước khi import. Module đã nạp ở chế độ khác (thật/giả) thì được nạp lại.
    """
    import src.database.neo4j_graph_db as neo4j_module
    import src.database.qdrant as qdrant_module

    loaded = sys.modules.get("src.agent.tools")
    if loaded is not None and isinstance(loaded.neo4j_connector, MagicMock) == fake_db:
        return loaded, importlib.import_module("src.agent.agent")

    if fake_db:
        with patch.object(neo4j_module, "Neo4j", MagicMock), \
             patch.object(qdrant_module, "QdrantVectorStore", MagicMock):
            tools = importlib.reload(loaded) if loaded else importlib.import_module("src.agent.tools")
    else:
        tools = importlib.reload(loaded) if loaded else importlib.import_module("src.agent.tools")

    # agent.py giữ tham chiếu tới các tool lúc import, nên phải nạp lại theo
    agent = sys.modules.get("src.agent.agent")
    agent = importlib.reload(agent) if agent else importlib.import_module("src.agent.agent")
    return tools, agent


class FakeLLM:
    """Thay ChatGoogleGenerativeAI: trả kết quả theo kịch bản cho từng loại lời gọi và ghi lại mọi prompt.

    Kịch bản gồm các hàng đợi: routes (Route), plans (Plan), grades (Grade) và answers (text cho
    Responder/Summarizer). Phần tử là Exception thì lời gọi đó ném lỗi.
    """

    def __init__(self, routes=(), plans=(), grades=(), answers=()):
        self.queues = {"Route": list(routes), "Plan": list(plans), "Grade": list(grades), "text": list(answers)}
        self.prompts = []  # (loại lời gọi, prompt)

    def with_structured_output(self, schema):
        llm = self

        class _Structured:
            def invoke(self, prompt):
                return llm._next(schema.__name__, prompt)

        return _Structured()

    def invoke(self, prompt):
        return AIMessage(content=self._next("text", prompt))

    def _next(self, kind, prompt):
        self.prompts.append((kind, prompt))
        queue = self.queues[kind]
        if not queue:
            raise AssertionError(f"LLM bị gọi '{kind}' nhiều hơn kịch bản")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def prompts_of(self, kind):
        return [prompt for k, prompt in self.prompts if k == kind]

    def remaining(self):
        return {kind: queue for kind, queue in self.queues.items() if queue}


class FakeTool:
    """Tool giả cho Executor: ghi lại tham số và trả kết quả cố định (hoặc ném lỗi)."""

    def __init__(self, result="", error=None):
        self.result = result
        self.error = error
        self.calls = []

    def run(self, arg):
        self.calls.append(arg)
        if self.error:
            raise self.error
        return self.result


def make_agent(llm: FakeLLM, **tool_results):
    """Tạo RAGAgentSystem dùng FakeLLM; mỗi tool là FakeTool, kết quả lấy từ tool_results."""
    _, agent_module = import_agent_modules(fake_db=True)
    with patch.object(agent_module, "ChatGoogleGenerativeAI", return_value=llm):
        agent = agent_module.RAGAgentSystem()
    agent.tools = {name: FakeTool(tool_results.get(name, "")) for name in agent.tools}
    return agent
