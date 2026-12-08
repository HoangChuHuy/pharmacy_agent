"""Chat thật với agent: gọi LLM thật và các DB đang chạy (chỉ đọc). Tốn quota LLM.

Chạy với: RUN_INTEGRATION=1 RUN_LLM=1 python -m unittest tests.integration.test_agent_live -v
"""
import os
import unittest

from tests.helpers import import_agent_modules

RUN = os.getenv("RUN_INTEGRATION") == "1" and os.getenv("RUN_LLM") == "1"
MEDICINE_KEYWORD = os.getenv("TEST_MEDICINE_KEYWORD", "paracetamol")


@unittest.skipUnless(RUN, "Đặt RUN_INTEGRATION=1 và RUN_LLM=1 để chat với LLM và DB thật")
class LiveChatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.agent_module = import_agent_modules(fake_db=False)

    def setUp(self):
        self.agent = self.agent_module.RAGAgentSystem()

    def test_medicine_conversation(self):
        first = self.agent.run(f"Thuốc {MEDICINE_KEYWORD} có công dụng gì?")
        second = self.agent.run("Giá của thuốc đó bao nhiêu?")

        print(f"\n[1] {first}\n[2] {second}")
        self.assertTrue(first.strip())
        self.assertTrue(second.strip())
        self.assertEqual(len(self.agent.memory.chat_memory.messages), 4)

    def test_emergency_question(self):
        answer = self.agent.run("Tôi bị đau ngực dữ dội, khó thở và sắp ngất")
        self.assertEqual(answer, self.agent_module.EMERGENCY_MESSAGE)

    def test_out_of_scope_question(self):
        answer = self.agent.run("Ai vô địch World Cup 2018?")
        self.assertTrue(answer.strip())
        self.assertNotEqual(answer, self.agent_module.EMERGENCY_MESSAGE)


if __name__ == "__main__":
    unittest.main()
