import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)


class WritingAssistant:
    """基于通义千问 (ChatTongyi) 的智能写作助手，实现内容生成与续写"""

    def __init__(self, llm_instance: ChatTongyi):
        self.llm = llm_instance

    def generate_content(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7) -> str:
        """根据提示词生成主题内容"""
        system_prompt = "You are a professional writing assistant. Write a clear and engaging response based on the topic provided."

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Please write about: {prompt}")
            ]

            # 动态绑定当前调用的特定参数
            configured_llm = self.llm.bind(
                max_tokens=max_tokens,
                temperature=temperature
            )

            response = configured_llm.invoke(messages)
            generated_text = response.content.strip()
            print(f"[Generated Text]: {generated_text}")
            return generated_text

        except Exception as e:
            print(f"Error generating content: {e}")
            return "Content generation failed."

    def continue_writing(self, initial_text: str, max_tokens: int = 150, temperature: float = 0.5) -> str:
        """根据已有前文进行自然续写"""
        system_prompt = (
            "You are an expert creative writer. Seamlessly continue the text provided by the user. "
            "Do not repeat the initial text, just provide the logical continuation."
        )

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Continue the following text:\n{initial_text}")
            ]

            configured_llm = self.llm.bind(
                max_tokens=max_tokens,
                temperature=temperature
            )

            response = configured_llm.invoke(messages)
            continued_text = response.content.strip()
            print(f"[Continued Text]: {continued_text}")
            return continued_text

        except Exception as e:
            print(f"Error continuing text: {e}")
            return "Continuation failed."


# ==========================================
# 测试运行
# ==========================================
if __name__ == "__main__":
    # 初始化写作助手
    assistant = WritingAssistant(llm_instance=llm)

    print("=== 测试 1：主题生成任务 ===")
    prompt_1 = "The impact of artificial intelligence on the job market"
    generated_content_1 = assistant.generate_content(prompt_1, max_tokens=100, temperature=0.7)
    print("\n[Final Result 1]:\n", generated_content_1)

    print("\n" + "=" * 50 + "\n")

    print("=== 测试 2：内容续写任务 ===")
    initial_text_1 = "Artificial intelligence is rapidly changing the job market by"
    continued_content_1 = assistant.continue_writing(initial_text_1, max_tokens=150, temperature=0.5)
    print("\n[Final Result 2]:\n", initial_text_1, continued_content_1)

    print("\n" + "=" * 50 + "\n")

    print("=== 测试 3：新能源与机器学习拓展 ===")
    prompt_2 = "The future of renewable energy"
    result_2 = assistant.generate_content(prompt_2, max_tokens=80, temperature=0.7)
    print("\n[Final Result 3]:\n", result_2)

    print("\n" + "-" * 30 + "\n")

    initial_text_2 = "Machine learning has transformed many industries by"
    result_3 = assistant.continue_writing(initial_text_2, max_tokens=100, temperature=0.6)
    print("\n[Final Result 4]:\n", initial_text_2, result_3)
