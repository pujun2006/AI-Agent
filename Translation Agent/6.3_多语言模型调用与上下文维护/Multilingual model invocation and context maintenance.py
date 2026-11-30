# import os
# from dotenv import load_dotenv
# from langchain_community.chat_models import ChatTongyi
# from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_core.output_parsers import StrOutputParser
#
# # 1. 加载环境变量 (.env)
# load_dotenv()
#
#
# class TranslationAgent:
#     """基于通义千问的翻译智能体，支持多轮对话中的上下文保持与连贯翻译。"""
#
#     def __init__(self, max_history_turns: int = 5):
#         # 初始化通义千问模型客户端
#         self.llm = ChatTongyi(
#             model=os.getenv("LLM_MODEL_ID", "qwen-max"),
#             dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
#             temperature=0.3  # 翻译场景建议设置在 0.1~0.3 保证翻译稳定准确
#         )
#         # 上下文记忆管理 (存储 LangChain Message 对象)
#         self.conversation_history = []
#         self.max_history_turns = max_history_turns
#
#         # 构建支持动态历史上下文的 Chat Prompt 模板
# #         self.prompt = ChatPromptTemplate.from_messages([
# #             SystemMessage(content="""你是一个专业的多语言翻译专家。
# # 要求：
# # 1. 准确传达原文语义，语言表达符合目标语言的习惯。
# # 2. 结合历史对话上下文，确保专有名词和代词指代（如 it, this, these）在前后文中的准确性与连贯性。
# # 3. 仅返回目标语言的翻译结果，不要包含任何解释、说明或标点标记。"""),
# #             MessagesPlaceholder(variable_name="history"),
# #             ("user", "请将以下内容精准翻译为 [{target_lang}]：\n\n{user_message}")
# #         ])
#         self.prompt = ChatPromptTemplate.from_messages([
#             SystemMessage(content="""你是一个专业的多语言上下文感知翻译专家。
#         要求：
#         1. 结合历史对话上下文，执行严格的【指代消解】：如果用户输入中包含代词（如 it, this, these, they 等），必须根据上文直接将其替换为具体的实体名词，不要出现模糊的“它”或“这些”。
#         2. 保持专业术语的准确性与行文流畅度。
#         3. 仅返回翻译后的最终文本，不要添加任何解释、拼音或额外说明。"""),
#             MessagesPlaceholder(variable_name="history"),
#             ("user", "请将以下内容结合上下文精准翻译为 [{target_lang}]：\n\n{user_message}")
#         ])
#
#         # 声明 LCEL 链
#         self.chain = self.prompt | self.llm | StrOutputParser()
#
#     def _get_trimmed_history(self):
#         """仅截取最近的 N 轮对话历史，避免 Token 溢出"""
#         # 每轮对话对应 2 条 Message (HumanMessage + AIMessage)
#         return self.conversation_history[-(self.max_history_turns * 2):]
#
#     def translate(self, user_message: str, target_language: str = "zh") -> str:
#         """调用通义千问进行多轮对话翻译并保持上下文记录"""
#         # 调用大模型生成翻译
#         translated_text = self.chain.invoke({
#             "history": self._get_trimmed_history(),
#             "target_lang": target_language,
#             "user_message": user_message
#         }).strip()
#
#         # 更新对话上下文历史
#         self.conversation_history.append(HumanMessage(content=f"翻译文本：{user_message}"))
#         self.conversation_history.append(AIMessage(content=translated_text))
#
#         return translated_text
#
#
# # ================= 测试运行 =================
# def main():
#     agent = TranslationAgent(max_history_turns=5)
#
#     print("Starting conversation...\n" + "=" * 40)
#
#     user_input1 = "What is 5G technology?"
#     response1 = agent.translate(user_input1, target_language="zh")
#     print(f"User: {user_input1}")
#     print(f"Translation 1:\n{response1}\n" + "-" * 40)
#
#     user_input2 = "How does beamforming work in it?"  # 带有指代词 "it"
#     response2 = agent.translate(user_input2, target_language="zh")
#     print(f"User: {user_input2}")
#     print(f"Translation 2:\n{response2}\n" + "-" * 40)
#
#     user_input3 = "Explain the main advantages of these technologies."  # 依赖上下文的复数指代
#     response3 = agent.translate(user_input3, target_language="zh")
#     print(f"User: {user_input3}")
#     print(f"Translation 3:\n{response3}\n" + "=" * 40)
#
#
# if __name__ == "__main__":
#     main()

import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()


class ContextAwareTranslationAgent:
    """基于通义千问的上下文消解翻译智能体"""

    def __init__(self, max_history_turns: int = 5):
        self.llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
            temperature=0.1  # 设为 0.1，让指令遵循极其严格
        )
        self.conversation_history = []
        self.max_history_turns = max_history_turns

        # 核心优化：明确设定【上下文语义消解】指令
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""你是一个专业的多语言【上下文消解翻译】专家。

【翻译规则】
1. 你的核心任务是在翻译的同时消除歧义。请仔细阅读历史对话内容。
2. 遇到代词或模糊指代（例如: it, this, these, that, they 等），【必须】根据上下文将其替换为前文中明确提及的具体实体名词，绝对不要原封不动地翻译成“它”、“这个”、“这些”或“其中”！
3. 保持专业术语的准确性。
4. 仅输出最终消解指代后的翻译结果，不要输出任何解释或分析。"""),
            MessagesPlaceholder(variable_name="history"),
            ("user", "请结合上面的上下文，将以下英文句子准确翻译为中文（必须替换掉句子中的代词为具体实体）：\n\n{user_message}")
        ])

        self.chain = self.prompt | self.llm | StrOutputParser()

    def _get_trimmed_history(self):
        return self.conversation_history[-(self.max_history_turns * 2):]

    def translate(self, user_message: str, target_language: str = "zh") -> str:
        # 调用模型生成消解指代后的翻译
        translated_text = self.chain.invoke({
            "history": self._get_trimmed_history(),
            "target_lang": target_language,
            "user_message": user_message
        }).strip()

        # 优化点：直接记录纯英文的对话上下文线索，方便大模型还原语义实体
        self.conversation_history.append(HumanMessage(content=user_message))
        self.conversation_history.append(AIMessage(content=f"翻译为：{translated_text}"))

        return translated_text


# ================= 运行测试 =================
def main():
    agent = ContextAwareTranslationAgent(max_history_turns=5)

    print("================ 运行结果 ================")

    user_input1 = "What is 5G technology?"
    response1 = agent.translate(user_input1)
    print(f"User: {user_input1}")
    print(f"Translation 1:\n{response1}")
    print("-" * 40)

    user_input2 = "How does beamforming work in it?"
    response2 = agent.translate(user_input2)
    print(f"User: {user_input2}")
    print(f"Translation 2:\n{response2}")
    print("-" * 40)

    user_input3 = "Explain the main advantages of these technologies."
    response3 = agent.translate(user_input3)
    print(f"User: {user_input3}")
    print(f"Translation 3:\n{response3}")
    print("==========================================")


if __name__ == "__main__":
    main()
