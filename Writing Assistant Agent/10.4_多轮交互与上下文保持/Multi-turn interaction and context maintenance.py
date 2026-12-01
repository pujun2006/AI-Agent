import os
from typing import List
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)


class ContextualWritingAssistant:
    """基于通义千问 (ChatTongyi) 的写作助手，支持多轮交互与上下文保持"""

    def __init__(self, llm_instance: ChatTongyi,
                 system_prompt: str = "You are a helpful and intelligent writing assistant."):
        self.llm = llm_instance
        self.system_prompt = system_prompt
        # 使用 LangChain 标准 Message 列表维护对话上下文
        self.messages: List[BaseMessage] = [SystemMessage(content=self.system_prompt)]

    def clear_context(self):
        """重置/清空上下文历史"""
        self.messages = [SystemMessage(content=self.system_prompt)]

    def generate_response(self, user_input: str, max_tokens: int = 200, temperature: float = 0.7) -> str:
        """根据包含历史对话的完整上下文生成模型响应"""
        # 1. 将用户输入封装为 HumanMessage 并追加至上下文
        self.messages.append(HumanMessage(content=user_input))

        try:
            # 2. 动态设置当前调用的 max_tokens 与 temperature 参数
            configured_llm = self.llm.bind(
                max_tokens=max_tokens,
                temperature=temperature
            )

            # 3. 传入完整的消息历史列表进行模型调用
            response = configured_llm.invoke(self.messages)
            generated_text = response.content.strip()

            # 4. 将模型的回答封装为 AIMessage 并追加至上下文，实现上下文保持
            self.messages.append(AIMessage(content=generated_text))

            return generated_text

        except Exception as e:
            print(f"生成响应发生异常: {e}")
            # 调用失败时回滚最后一条用户提问，保持历史同步
            if self.messages and isinstance(self.messages[-1], HumanMessage):
                self.messages.pop()
            return "响应生成失败，请重试。"


# ==========================================
# 测试运行
# ==========================================
if __name__ == "__main__":
    # 初始化写作助手
    assistant = ContextualWritingAssistant(llm_instance=llm)

    # 1. 模拟英文多轮交互测试
    print("=== 运行多轮交互测试 (英文) ===")
    test_inputs_en = [
        "Tell me about the history of artificial intelligence.",
        "What are the key advancements in AI?",
        "How is AI used in healthcare today?",
        "Can you summarize the key challenges faced by AI?"
    ]

    for user_input in test_inputs_en:
        print(f"User: {user_input}")
        response = assistant.generate_response(user_input, max_tokens=150)
        print(f"Assistant: {response}\n")

    print("=" * 60 + "\n")

    # 2. 清空英文上下文，启动中文多轮交互测试
    assistant.clear_context()

    print("=== 运行多轮交互测试 (中文) ===")
    test_inputs_zh = [
        "告诉我人工智能的发展历史。",
        "有哪些重要的人工智能技术进展？",
        "人工智能如何应用于医疗领域？",
        "总结一下人工智能面临的主要挑战。"
    ]

    for user_input in test_inputs_zh:
        print(f"用户: {user_input}")
        response = assistant.generate_response(user_input, max_tokens=150)
        print(f"助手: {response}\n")

    print("=" * 60 + "\n")

    # 3. 交互式命令行运行模式
    print("欢迎使用通义千问智能写作助手！输入 'exit' 或 'quit' 退出。\n")
    assistant.clear_context()

    while True:
        try:
            user_input = input("用户: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("再见！")
                break

            response = assistant.generate_response(user_input, max_tokens=250)
            print(f"助手: {response}\n")
        except (KeyboardInterrupt, EOFError):
            print("\n已退出程序。")
            break
