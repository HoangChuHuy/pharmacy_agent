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


Intent = Literal["medicine", "chitchat", "out_of_scope", "emergency"]


class Route(BaseModel):
    intent: Intent = Field(description="Loại câu hỏi của người dùng")


EMERGENCY_MESSAGE = (
    "⚠️ Các dấu hiệu bạn mô tả có thể là tình trạng khẩn cấp. "
    "Vui lòng gọi ngay cấp cứu 115 hoặc đến cơ sở y tế gần nhất, "
    "và không tự ý dùng thêm thuốc trong lúc chờ hỗ trợ. "
    "Nếu có thể, hãy nhờ người thân ở bên cạnh bạn."
)


def format_history(chat_history: List[Any]) -> str:
    return "\n".join([f"{msg.type}: {msg.content}" for msg in chat_history])


class AgentState(TypedDict, total=False):
    question: str
    chat_history: List[Any]
    intent: str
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
        self.router_llm = self.llm.with_structured_output(Route)
        self.planner_llm = self.llm.with_structured_output(Plan)
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.graph = self._build_graph()

    def _router_node(self, state: AgentState):
        question = state["question"]
        history_str = format_history(state.get("chat_history", []))

        prompt = f"""
            You are the router of a Vietnamese pharmacy assistant. Classify the user's latest question into exactly one intent:

            - medicine: questions about medicines (price, usage, dosage, side effects, ingredients, storage, alternatives),
              common symptoms where the user wants a medicine suggestion, or follow-up questions about a medicine mentioned in the history.
            - chitchat: greetings, thanks, small talk, or asking what the assistant can do.
            - out_of_scope: anything unrelated to medicines or health.
            - emergency: signs of a life-threatening situation, e.g. difficulty breathing, severe chest pain, seizures,
              loss of consciousness, overdose or poisoning, severe allergic reaction (swollen lips/throat), heavy bleeding,
              or intent to self-harm.

            History:
            {history_str}

            Question:
            {question}
            """

        try:
            response = self.router_llm.invoke(prompt)
            intent = response.intent if response else "medicine"
        except Exception as err:
            logger.error("[Router] Lỗi khi phân loại câu hỏi: {}", err)
            intent = "medicine"

        logger.info("[Router] Intent: {}", intent)
        return {"intent": intent}

    def _route_by_intent(self, state: AgentState):
        return "Planner" if state.get("intent", "medicine") == "medicine" else "Responder"

    def _responder_node(self, state: AgentState):
        intent = state.get("intent")
        if intent == "emergency":
            return {"final_answer": EMERGENCY_MESSAGE}

        if intent == "chitchat":
            instruction = (
                "Reply naturally and briefly to the user. If relevant, introduce what you can help with: "
                "looking up medicine prices, usage, dosage, side effects, ingredients, suggesting alternative "
                "medicines, and suggesting medicines for common symptoms."
            )
        else:
            instruction = (
                "The question is outside your scope. Politely explain that you only support questions about "
                "medicines and give one short example of a question you can answer."
            )

        prompt = f"""
            You are a friendly Vietnamese pharmacy assistant. {instruction}
            Answer in Vietnamese.

            History:
            {format_history(state.get("chat_history", []))}

            Question:
            {state["question"]}
            """
        return {"final_answer": self.llm.invoke(prompt).content}

    def _planner_node(self, state: AgentState):
        question = state["question"]
        history_str = format_history(state.get("chat_history", []))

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

        context = "\n".join([f"- {r['query']}: {r['result']}" for r in results])
        history_str = format_history(state.get("chat_history", []))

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
        builder.add_node("Router", self._router_node)
        builder.add_node("Responder", self._responder_node)
        builder.add_node("Planner", self._planner_node)
        builder.add_node("Executor", self._executor_node)
        builder.add_node("Summarizer", self._summarizer_node)

        builder.set_entry_point("Router")
        builder.add_conditional_edges("Router", self._route_by_intent, {
            "Planner": "Planner",
            "Responder": "Responder"
        })
        builder.add_edge("Responder", END)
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
