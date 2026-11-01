from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from src.config.configs import *
from loguru import logger
from src.agent.tools import search_by_name, search_by_query, recommend_alternatives, recommend_by_indications
from typing import Annotated, Any, Dict, List, Literal, TypedDict
from pydantic import BaseModel, Field
import operator


import warnings
warnings.filterwarnings('ignore')


MAX_STEPS_PER_PLAN = 2

ToolName = Literal["search_by_name", "search_by_query", "recommend_alternatives", "recommend_by_indications"]


class PlanStep(BaseModel):
    tool: ToolName = Field(description="Tên tool cần gọi")
    query: str = Field("", description="Tên thuốc (search_by_name, recommend_alternatives) hoặc câu truy vấn tiếng Việt (search_by_query). Để trống với recommend_by_indications")
    indications: List[str] = Field(default_factory=list, description="Chỉ dùng cho recommend_by_indications: danh sách triệu chứng hoặc chỉ định")


class Plan(BaseModel):
    steps: List[PlanStep] = Field(default_factory=list, description="Các bước cần thực hiện, để rỗng nếu không tool nào phù hợp")


class AgentState(TypedDict, total=False):
    question: str
    chat_history: List[Any]
    plan: List[Dict[str, Any]]
    current_index: int
    # Kết quả của các tool được cộng dồn qua reducer, node chỉ trả về phần mới
    results: Annotated[List[Dict[str, Any]], operator.add]
    final_answer: str


class RAGAgentSystem:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL, 
            google_api_key=GOOGLE_API_KEY,
            temperature=0.0,
            convert_system_message_to_human=True
        )
        self.tools = {
            "search_by_name": search_by_name,
            "search_by_query": search_by_query,
            "recommend_alternatives": recommend_alternatives,
            "recommend_by_indications": recommend_by_indications
        }
        self.planner_llm = self.llm.with_structured_output(Plan)
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.graph = self._build_graph()

    def _planner_node(self, state: AgentState):
        question = state["question"]
        chat_history = state.get("chat_history", [])

        history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in chat_history])

        allowed_tools = list(self.tools.keys())
        tool_list_str = "\n".join([f"- {tool}" for tool in allowed_tools])


        prompt = f"""
            \n---\n
            History:
            {history_str}

            Question:
            {question}

            You are an intelligent planning agent that creates execution plans using the following tools only:

            {tool_list_str}     

            Mandatory Constraints (strictly follow):
                - For each user intent or sub-question, you MUST select only one appropriate tool.
                - Do NOT use multiple tools for the same purpose or for overlapping queries.
                - You MUST NOT use both "search_by_name" and "search_by_query" for the same medicine unless the user explicitly asks for two clearly different pieces of information (e.g., both description and usage).
                - Each tool's usage must be fully justified based on its described purpose above.
                - All planned queries must strictly reflect the content and meaning of the user’s original question — NO assumptions or invented sub-questions are allowed.
                - All queries must be written in **Vietnamese**.
                - Medicine names (if used) must be a **single word only** (no compound names).
                - When using tool `recommend_by_indications`, extract all relevant symptoms or indications from the user question into `indications`.

                - You can use a maximum of {MAX_STEPS_PER_PLAN} tools in total per user query.

            If none of the tools are suitable for the user question, return an empty list of steps.

            Examples:

            Question: Thuốc Paracetamol có giá bao nhiêu?
            → tool=search_by_name, query="Paracetamol"

            Question: Loại thuốc tương tự thuốc Naname?
            → tool=recommend_alternatives, query="Naname"

            Question: Cách sử dụng thuốc Panadol?
            → tool=search_by_query, query="Cách sử dụng thuốc Panadol?"

            Question: Tôi bị sốt và đau đầu, nên uống thuốc gì?
            → tool=recommend_by_indications, indications=["sốt", "đau đầu"]
            """

        try:
            response = self.planner_llm.invoke(prompt)
            steps = response.steps if response else []
        except Exception as err:
            logger.error("[Planner] Lỗi khi tạo plan: {}", err)
            steps = []

        plan = [step.model_dump() for step in steps[:MAX_STEPS_PER_PLAN]]
        logger.info("[Planner] Plan tạo ra: {}", plan)

        return {"plan": plan, "current_index": 0}

    def _executor_node(self, state: AgentState):
        index = state.get("current_index", 0)
        plan = state.get("plan", [])

        if index >= len(plan):
            return {}

        step = plan[index]
        tool_name = step["tool"]
        query = step["query"]

        tool = self.tools.get(tool_name)
        if not tool:
            result = f"Tool '{tool_name}' không tồn tại."
        elif tool_name == "recommend_by_indications":
            indications = step.get("indications") or [query]
            query = ", ".join(indications)
            result = tool.run({"indications": indications})
        else:
            result = tool.run(query)

        return {
            "results": [{"tool": tool_name, "query": query, "result": result}],
            "current_index": index + 1,
        }

    def _should_continue(self, state: AgentState):
        return state.get("current_index", 0) < len(state.get("plan", []))

    def _summarizer_node(self, state: AgentState):
        question = state["question"]
        results = state.get("results", [])
        chat_history = state.get("chat_history", [])

        context = "\n".join([f"- {r['query']}: {r['result']}" for r in results])
        history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in chat_history])

        prompt = f"""You are an AI-powered assistant designed to answer user questions related to pharmaceuticals and medications using a Retrieval-Augmented Generation (RAG) system. You will receive retrieved information from a knowledge base that may or may not directly relate to the user's question.

        Your task is to carefully reason and synthesize an accurate response strictly based on the provided information.

        If the retrieved information is not relevant or does not sufficiently answer the user’s question, you must politely inform the user that no relevant information is available to provide an accurate answer.

        Do not make assumptions or generate answers beyond the scope of the retrieved data.


        Finally, remind the user that the information you provide is for reference only and should not replace professional medical advice. Always advise consulting a qualified healthcare professional or doctor for personalized guidance. Answer that question in Vietnamese"---"
            \n---\n
            History: {history_str}
            \n---\n
            Context: {context}
            \n---\n
            Question: {question}
            Helpful Answer:
            """

        final_answer = self.llm.invoke(prompt).content
        return {"final_answer": final_answer}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("Planner", self._planner_node)
        builder.add_node("Executor", self._executor_node)
        builder.add_node("Summarizer", self._summarizer_node)

        builder.set_entry_point("Planner")
        builder.add_edge("Planner", "Executor")
        builder.add_conditional_edges("Executor", self._should_continue, {
            True: "Executor",
            False: "Summarizer"
        })
        builder.add_edge("Summarizer", END)
        return builder.compile()

    def run(self, question: str) -> str:
        # History chỉ gồm các lượt trước, câu hỏi hiện tại đã nằm trong "question"
        state = {
            "question": question,
            "chat_history": list(self.memory.chat_memory.messages)
        }
        self.memory.chat_memory.add_user_message(question)

        # Thực thi graph
        result_state = self.graph.invoke(state)

        # Lưu trả lời vào memory
        final_answer = result_state.get("final_answer", "Không có kết quả.")
        self.memory.chat_memory.add_ai_message(final_answer)

        return final_answer



if __name__ == "__main__":
    rag_agent = RAGAgentSystem()
    while True:
        question1 = input("Nhập câu hỏi mà bạn muốn hỏi: ")
        if question1:
            logger.info("User query: {}", question1)
            answer1 = rag_agent.run(question1)
            logger.info("\n✅ [answer]:\n {}", answer1)
        else:
            break
