"""Hội thoại với RAGAgentSystem: LLM chạy theo kịch bản, tool và DB là đồ giả.

Mỗi test dựng một đoạn chat và kiểm tra luồng Router → Planner → Executor → Grader → Summarizer.
"""
import json
import unittest

from tests.helpers import FakeLLM, FakeTool, import_agent_modules, make_agent


tools_module, agent_module = import_agent_modules(fake_db=True)
Route, Plan, PlanStep, Grade = agent_module.Route, agent_module.Plan, agent_module.PlanStep, agent_module.Grade


def plan(*steps):
    return Plan(steps=[PlanStep(**step) for step in steps])


class ChatTestCase(unittest.TestCase):
    def assertScriptDone(self, llm):
        self.assertEqual(llm.remaining(), {}, "LLM chưa được gọi hết kịch bản")

    def history(self, agent):
        return [(m.type, m.content) for m in agent.memory.chat_memory.messages]


class MedicineQuestionTest(ChatTestCase):
    def test_price_question_end_to_end_with_real_tool(self):
        # Dùng tool thật search_by_name, chỉ Neo4j là giả
        tools_module.neo4j_connector.reset_mock(return_value=True, side_effect=True)
        tools_module.neo4j_connector.find_medicine_regex.return_value = [
            {"id": "1", "name": "paracetamol 500mg", "metadata": json.dumps({"price": "15.000đ"})}]
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "Paracetamol"})],
            grades=[Grade(sufficient=True)],
            answers=["Paracetamol 500mg có giá 15.000đ. Thông tin chỉ mang tính tham khảo."],
        )
        agent = make_agent(llm)
        agent.tools["search_by_name"] = tools_module.search_by_name

        answer = agent.run("Thuốc Paracetamol giá bao nhiêu?")

        self.assertEqual(answer, "Paracetamol 500mg có giá 15.000đ. Thông tin chỉ mang tính tham khảo.")
        tools_module.neo4j_connector.find_medicine_regex.assert_called_once_with("Paracetamol")
        summary_prompt = llm.prompts_of("text")[0]
        self.assertIn("price : 15.000đ", summary_prompt)
        self.assertIn("Question: Thuốc Paracetamol giá bao nhiêu?", summary_prompt)
        self.assertEqual(self.history(agent), [("human", "Thuốc Paracetamol giá bao nhiêu?"),
                                               ("ai", answer)])
        self.assertScriptDone(llm)

    def test_usage_question_uses_vector_search(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_query", "query": "Cách sử dụng thuốc Panadol?"})],
            grades=[Grade(sufficient=True)],
            answers=["Uống Panadol sau ăn."],
        )
        agent = make_agent(llm, search_by_query="Panadol uống sau khi ăn, ngày 2-3 lần.")

        answer = agent.run("Cách sử dụng thuốc Panadol?")

        self.assertEqual(answer, "Uống Panadol sau ăn.")
        self.assertEqual(agent.tools["search_by_query"].calls, ["Cách sử dụng thuốc Panadol?"])
        self.assertIn("ngày 2-3 lần", llm.prompts_of("Grade")[0])
        self.assertIn("ngày 2-3 lần", llm.prompts_of("text")[0])
        self.assertScriptDone(llm)

    def test_symptoms_use_recommend_by_indications(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "recommend_by_indications", "indications": ["sốt", "đau đầu"]})],
            grades=[Grade(sufficient=True)],
            answers=["Bạn có thể tham khảo Panadol."],
        )
        agent = make_agent(llm, recommend_by_indications="Tên: panadol Miêu tả ngắn: Hạ sốt")

        agent.run("Tôi bị sốt và đau đầu, nên uống thuốc gì?")

        self.assertEqual(agent.tools["recommend_by_indications"].calls, [{"indications": ["sốt", "đau đầu"]}])
        self.assertIn("- sốt, đau đầu: Tên: panadol", llm.prompts_of("text")[0])
        self.assertScriptDone(llm)

    def test_alternatives_question(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "recommend_alternatives", "query": "Panadol"})],
            grades=[Grade(sufficient=True)],
            answers=["Có thể thay bằng Efferalgan."],
        )
        agent = make_agent(llm, recommend_alternatives="Tên: efferalgan")

        self.assertEqual(agent.run("Thuốc nào thay được Panadol?"), "Có thể thay bằng Efferalgan.")
        self.assertEqual(agent.tools["recommend_alternatives"].calls, ["Panadol"])

    def test_plan_is_capped_at_max_steps(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "A"},
                        {"tool": "search_by_name", "query": "B"},
                        {"tool": "search_by_name", "query": "C"})],
            grades=[Grade(sufficient=True)],
            answers=["ok"],
        )
        agent = make_agent(llm, search_by_name="kết quả")

        agent.run("So sánh A, B và C")

        self.assertEqual(agent.tools["search_by_name"].calls, ["A", "B"][:agent_module.MAX_STEPS_PER_PLAN])


class ReplanTest(ChatTestCase):
    def test_empty_results_trigger_replan_without_repeating_steps(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[
                plan({"tool": "search_by_name", "query": "Panadol Extra"}),
                # Bước đầu bị lặp lại phải bị bỏ, chỉ chạy bước mới
                plan({"tool": "search_by_name", "query": "Panadol Extra"},
                     {"tool": "search_by_query", "query": "Thông tin thuốc Panadol Extra"}),
            ],
            answers=["Panadol Extra chứa paracetamol và cafein."],
        )
        agent = make_agent(llm, search_by_name="", search_by_query="Panadol Extra: paracetamol, cafein")

        answer = agent.run("Panadol Extra là thuốc gì?")

        self.assertEqual(answer, "Panadol Extra chứa paracetamol và cafein.")
        self.assertEqual(agent.tools["search_by_name"].calls, ["Panadol Extra"])
        self.assertEqual(agent.tools["search_by_query"].calls, ["Thông tin thuốc Panadol Extra"])
        replan_prompt = llm.prompts_of("Plan")[1]
        self.assertIn("Previous attempts", replan_prompt)
        self.assertIn("(không có kết quả)", replan_prompt)
        # Tất cả kết quả rỗng thì không tốn lời gọi Grader; vòng 2 là vòng cuối nên cũng không chấm
        self.assertEqual(llm.prompts_of("Grade"), [])
        self.assertScriptDone(llm)

    def test_grader_feedback_is_passed_to_planner(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "Panadol"}),
                   plan({"tool": "search_by_query", "query": "Tác dụng phụ của Panadol"})],
            grades=[Grade(sufficient=False, feedback="Thiếu thông tin tác dụng phụ")],
            answers=["Panadol có thể gây buồn nôn."],
        )
        agent = make_agent(llm, search_by_name="panadol giá 10.000đ", search_by_query="Có thể gây buồn nôn")

        agent.run("Panadol giá bao nhiêu và có tác dụng phụ gì?")

        self.assertIn("Thiếu thông tin tác dụng phụ", llm.prompts_of("Plan")[1])
        self.assertIn("Có thể gây buồn nôn", llm.prompts_of("text")[0])
        self.assertScriptDone(llm)


class NonMedicineTest(ChatTestCase):
    def test_emergency_skips_tools_and_llm(self):
        llm = FakeLLM(routes=[Route(intent="emergency")])
        agent = make_agent(llm)

        answer = agent.run("Tôi đau ngực dữ dội và khó thở")

        self.assertEqual(answer, agent_module.EMERGENCY_MESSAGE)
        self.assertIn("115", answer)
        self.assertTrue(all(not tool.calls for tool in agent.tools.values()))
        self.assertEqual(llm.prompts_of("text"), [])
        self.assertScriptDone(llm)

    def test_chitchat_and_out_of_scope_go_to_responder(self):
        for intent, question, keyword in [("chitchat", "Xin chào", "introduce what you can help with"),
                                          ("out_of_scope", "Thời tiết hôm nay thế nào?", "outside your scope")]:
            with self.subTest(intent=intent):
                llm = FakeLLM(routes=[Route(intent=intent)], answers=["Trả lời ngắn"])
                agent = make_agent(llm)

                self.assertEqual(agent.run(question), "Trả lời ngắn")
                prompt = llm.prompts_of("text")[0]
                self.assertIn(keyword, prompt)
                self.assertIn(question, prompt)
                self.assertEqual(llm.prompts_of("Plan"), [])
                self.assertScriptDone(llm)


class ConversationMemoryTest(ChatTestCase):
    def test_multi_turn_history_without_duplicate_question(self):
        # B5: câu hỏi hiện tại chỉ xuất hiện một lần trong prompt, lịch sử chỉ gồm các lượt trước
        llm = FakeLLM(
            routes=[Route(intent="chitchat"), Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "Panadol"})],
            grades=[Grade(sufficient=True)],
            answers=["Chào bạn, tôi có thể giúp tra cứu thuốc.", "Panadol giá 10.000đ."],
        )
        agent = make_agent(llm, search_by_name="panadol price : 10.000đ")

        agent.run("Xin chào")
        agent.run("Panadol giá bao nhiêu?")

        router_prompt = llm.prompts_of("Route")[1]
        self.assertIn("human: Xin chào", router_prompt)
        self.assertIn("ai: Chào bạn, tôi có thể giúp tra cứu thuốc.", router_prompt)
        self.assertEqual(router_prompt.count("Panadol giá bao nhiêu?"), 1)
        self.assertEqual(llm.prompts_of("text")[1].count("Panadol giá bao nhiêu?"), 1)
        self.assertEqual(self.history(agent), [
            ("human", "Xin chào"), ("ai", "Chào bạn, tôi có thể giúp tra cứu thuốc."),
            ("human", "Panadol giá bao nhiêu?"), ("ai", "Panadol giá 10.000đ."),
        ])
        self.assertScriptDone(llm)

    def test_failed_turn_is_not_saved(self):
        llm = FakeLLM(routes=[Route(intent="medicine")], plans=[Plan()],
                      answers=[RuntimeError("LLM quá tải")])
        agent = make_agent(llm)

        with self.assertRaises(RuntimeError):
            agent.run("Panadol giá bao nhiêu?")
        self.assertEqual(self.history(agent), [])

    def test_clear_memory_starts_new_conversation(self):
        llm = FakeLLM(routes=[Route(intent="chitchat")] * 2, answers=["Chào bạn"] * 2)
        agent = make_agent(llm)

        agent.run("Xin chào")
        agent.memory.clear()  # nút Reset trong main.py
        agent.run("Bạn là ai?")

        self.assertNotIn("Xin chào", llm.prompts_of("Route")[1])
        self.assertEqual(len(self.history(agent)), 2)


class RobustnessTest(ChatTestCase):
    def test_braces_in_question_and_history(self):
        # B4: prompt từng bị .format() lần nữa nên "{" "}" trong câu hỏi làm KeyError
        question = "Thuốc {Panadol} dùng cho {x} được không? {}"
        llm = FakeLLM(
            routes=[Route(intent="medicine"), Route(intent="medicine")],
            plans=[Plan(), Plan()],
            answers=["Trả lời {a}", "Trả lời 2"],
        )
        agent = make_agent(llm)

        agent.run(question)
        agent.run("Còn {liều dùng}?")

        self.assertIn(question, llm.prompts_of("text")[0])
        self.assertIn("ai: Trả lời {a}", llm.prompts_of("Route")[1])

    def test_router_error_falls_back_to_medicine(self):
        llm = FakeLLM(routes=[RuntimeError("timeout")], plans=[Plan()], answers=["Không có thông tin."])
        agent = make_agent(llm)

        self.assertEqual(agent.run("Panadol?"), "Không có thông tin.")
        self.assertEqual(len(llm.prompts_of("Plan")), 1)

    def test_planner_error_goes_straight_to_summarizer(self):
        # B6: Planner lỗi không làm hỏng cả request
        llm = FakeLLM(routes=[Route(intent="medicine")], plans=[ValueError("sai định dạng")],
                      answers=["Xin lỗi, tôi chưa tìm được thông tin."])
        agent = make_agent(llm)

        self.assertEqual(agent.run("Panadol?"), "Xin lỗi, tôi chưa tìm được thông tin.")
        self.assertTrue(all(not tool.calls for tool in agent.tools.values()))
        self.assertEqual(llm.prompts_of("Grade"), [])

    def test_tool_error_is_treated_as_empty_result(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "Panadol"}), Plan()],
            answers=["Hiện không tra cứu được."],
        )
        agent = make_agent(llm)
        agent.tools["search_by_name"] = FakeTool(error=ConnectionError("Neo4j không phản hồi"))

        self.assertEqual(agent.run("Panadol giá bao nhiêu?"), "Hiện không tra cứu được.")
        self.assertEqual(agent.tools["search_by_name"].calls, ["Panadol"])
        self.assertScriptDone(llm)

    def test_grader_error_counts_as_sufficient(self):
        llm = FakeLLM(
            routes=[Route(intent="medicine")],
            plans=[plan({"tool": "search_by_name", "query": "Panadol"})],
            grades=[RuntimeError("timeout")],
            answers=["Panadol giá 10.000đ."],
        )
        agent = make_agent(llm, search_by_name="panadol 10.000đ")

        self.assertEqual(agent.run("Panadol giá bao nhiêu?"), "Panadol giá 10.000đ.")
        self.assertEqual(len(llm.prompts_of("Plan")), 1)


if __name__ == "__main__":
    unittest.main()
