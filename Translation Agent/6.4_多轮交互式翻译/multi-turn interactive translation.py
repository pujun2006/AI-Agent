import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()


class TranslationAgent:
    """基于通义千问的智能翻译系统，支持上下文指代消解、内置自动重试与多轮反馈优化。"""

    def __init__(self, max_history_turns: int = 5, max_retries: int = 3):
        self.max_history_turns = max_history_turns

        # 1. 初始化通义千问模型客户端
        base_llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
            temperature=0.2  # 翻译任务推荐设为较低值 (0.1~0.3)，保证精准稳定
        )

        # 2. 使用 LangChain 内置重试机制，替代手写的 for 循环与 time.sleep
        self.llm = base_llm.with_retry(
            stop_after_attempt=max_retries,
            wait_exponential_jitter=True
        )

        # 3. 对话上下文历史 (保存 LangChain Message 对象)
        self.conversation_history = []

        # 4. 构建支持上下文与指代消解的 Chat Prompt 模板
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""你是一个专业的多语言翻译专家。

【翻译规范】
1. 仔细阅读上下文历史。遇到指代词（如 it, this, these 等），结合前文进行【指代消解】，在译文中直接写出具体实体，避免模糊的“它”或“这些”。
2. 若用户提出修改要求（如调整措辞、风格或修正错误），请结合上一轮的翻译进行针对性修改与优化。
3. 语言表达符合目标语言的习惯，准确流畅。
4. 仅输出最终的翻译结果，不要输出任何解释、分析或多余符号。"""),
            MessagesPlaceholder(variable_name="history"),
            ("user", "请结合上面的上下文，将以下内容准确翻译或优化为 [{target_lang}]：\n\n{user_input}")
        ])

        # 5. 声明 LCEL 链
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _get_trimmed_history(self):
        """截取最近 N 轮对话历史，防止 Token 溢出"""
        return self.conversation_history[-(self.max_history_turns * 2):]

    def translate(self, user_input: str, target_language: str = "zh") -> str:
        """执行翻译操作，内置容错重试机制与历史记录追溯"""
        try:
            # 执行 LCEL 链调用
            translated_text = self.chain.invoke({
                "history": self._get_trimmed_history(),
                "target_lang": target_language,
                "user_input": user_input
            }).strip()

            # 成功后将交互记录更新至历史
            self.conversation_history.append(HumanMessage(content=user_input))
            self.conversation_history.append(AIMessage(content=translated_text))

            return translated_text

        except Exception as e:
            print(f"❌ 翻译失败 (已自动重试): {str(e)}")
            return "翻译服务暂时不可用，请稍后重试。"

    def feedback_loop(self, initial_input: str, target_language: str = "zh"):
        """支持用户多轮反馈与翻译优化的交互循环。"""
        current_input = initial_input

        print(f"\n🎯 原始待译文本: {initial_input}")

        while True:
            translation = self.translate(current_input, target_language)
            print(f"\n🤖 AI 翻译结果:\n{translation}\n")

            feedback = input("是否对当前翻译满意？(输入 'y' 结束，或输入修改意见/补充要求): ").strip()

            if feedback.lower() == 'y' or not feedback:
                print("✅ 翻译完成并已确认。")
                break

            # 将用户的修改要求（例如：“请将技术风格调整得更严谨一些” 或 “把‘优势’换成‘红利’”）作为下一轮输入
            current_input = f"请根据以下意见优化上面的译文：{feedback}"


# ================= 运行主程序 =================
def main():
    agent = TranslationAgent(max_history_turns=5, max_retries=3)

    print("================ 欢迎使用智能翻译助手 ================")
    initial_text = "What are the key benefits of 5G technology?"

    # 启动交互反馈循环
    agent.feedback_loop(initial_text, target_language="zh")


if __name__ == "__main__":
    main()
