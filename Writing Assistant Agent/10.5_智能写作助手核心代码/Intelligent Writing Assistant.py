import os
import logging
from typing import Optional, Dict, Tuple
from dotenv import load_dotenv

# 引入基础库与 NLP 工具库
from textblob import TextBlob
from googletrans import Translator

# 引入 LangChain 与通义千问组件
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 配置日志记录系统
logging.basicConfig(
    filename='writing_assistant.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

# 3. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)


class UnifiedWritingAssistant:
    """整合版智能写作助手，支持生成、续写、翻译、拼写检查、摘要生成、样式定制及多轮对话管理"""

    def __init__(self, llm_instance: ChatTongyi, max_context_length: int = 10):
        self.llm = llm_instance
        self.max_context_length = max_context_length
        self.messages: list[BaseMessage] = []  # 存储多轮对话上下文 Message 列表
        self.cache: Dict[Tuple, str] = {}  # 响应结果内存缓存
        self.translator = Translator()  # 翻译器组件

        # 设置默认系统提示词
        self.system_prompt = SystemMessage(content="你是一个全能智能写作助手，能够协助用户完成内容创作、文本续写、格式微调与语言处理。")
        self.messages.append(self.system_prompt)

    def _manage_context_length(self):
        """保持上下文历史在指定的最大长度限制范围内"""
        # 保留首位 SystemMessage，仅裁剪后续用户与助手的对话记录
        if len(self.messages) > self.max_context_length + 1:
            overflow = len(self.messages) - (self.max_context_length + 1)
            self.messages = [self.messages[0]] + self.messages[1 + overflow:]
            logging.info(f"上下文超过限制，已自动裁剪前 {overflow} 条消息记录")

    def generate_text(
        self,
        prompt: str,
        style: str = "neutral",
        tone: str = "formal",
        max_tokens: int = 200,
        temperature: float = 0.7
    ) -> str:
        """根据用户输入、风格与语气生成个性化内容"""
        cache_key = (prompt, style, tone, max_tokens)
        if cache_key in self.cache:
            logging.info("命中缓存结果直接返回。")
            return self.cache[cache_key]

        # 动态组装特定格式的提示词
        user_content = f"请以【{style}】风格、【{tone}】语气，撰写关于以下主题的内容：\n{prompt}"
        human_msg = HumanMessage(content=user_content)
        self.messages.append(human_msg)
        self._manage_context_length()

        try:
            configured_llm = self.llm.bind(max_tokens=max_tokens, temperature=temperature)
            response = configured_llm.invoke(self.messages)
            generated_text = response.content.strip()

            ai_msg = AIMessage(content=generated_text)
            self.messages.append(ai_msg)
            self.cache[cache_key] = generated_text

            logging.info(f"[生成内容成功]: {generated_text[:30]}...")
            return generated_text
        except Exception as e:
            logging.error(f"生成内容失败: {e}")
            return f"生成失败: {e}"

    def continue_text(self, initial_text: str, max_tokens: int = 150, temperature: float = 0.5) -> str:
        """根据已有前文顺畅续写后续内容"""
        user_content = f"请接续以下文本，顺畅自然地进行续写，不要重复前文：\n{initial_text}"
        human_msg = HumanMessage(content=user_content)
        self.messages.append(human_msg)
        self._manage_context_length()

        try:
            configured_llm = self.llm.bind(max_tokens=max_tokens, temperature=temperature)
            response = configured_llm.invoke(self.messages)
            continued_text = response.content.strip()

            ai_msg = AIMessage(content=continued_text)
            self.messages.append(ai_msg)

            logging.info(f"[续写成功]: {continued_text[:30]}...")
            return continued_text
        except Exception as e:
            logging.error(f"续写失败: {e}")
            return f"续写失败: {e}"

    def summarize_text(self, text: str, max_tokens: int = 80) -> str:
        """使用通义千问对指定文本进行摘要提炼"""
        try:
            summary_messages = [
                SystemMessage(content="你是一个高效率的内容总结专家，请简明扼要地概括重点。"),
                HumanMessage(content=f"请对以下文本提取核心摘要内容：\n{text}")
            ]
            configured_llm = self.llm.bind(max_tokens=max_tokens, temperature=0.3)
            response = configured_llm.invoke(summary_messages)
            summary = response.content.strip()
            logging.info("摘要生成成功。")
            return summary
        except Exception as e:
            logging.error(f"生成摘要失败: {e}")
            return f"摘要生成错误: {e}"

    def check_spelling(self, text: str) -> str:
        """检查并修正英文文本中的拼写错误"""
        try:
            corrected_text = str(TextBlob(text).correct())
            logging.info("拼写检查完成。")
            return corrected_text
        except Exception as e:
            logging.error(f"拼写检查失败: {e}")
            return text

    def translate_text(self, text: str, target_language: str = 'zh-cn') -> str:
        """将文本翻译至指定语言"""
        try:
            translation = self.translator.translate(text, dest=target_language)
            logging.info(f"文本已成功翻译为 {target_language}")
            return translation.text
        except Exception as e:
            logging.error(f"翻译失败: {e}")
            return f"翻译错误: {e}"

    def interact_with_user(self):
        """交互式控制台主界面"""
        print("===========================================")
        print("    欢迎使用通义千问全能智能写作助手！")
        print("   输入 'exit' 或 'quit' 随时退出程序。")
        print("===========================================\n")

        while True:
            try:
                user_input = input("用户: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit"]:
                    print("感谢使用，再见！")
                    break

                # 1. 多轮生成主文本
                generated = self.generate_text(user_input, style="neutral", tone="formal", max_tokens=250)
                print(f"\n[助手生成]:\n{generated}\n")

                # 2. 自动检查英文拼写（如适用）
                corrected = self.check_spelling(generated)
                if corrected != generated:
                    print(f"[拼写自动修正后]:\n{corrected}\n")

                # 3. 自动生成文本摘要
                summary = self.summarize_text(generated)
                print(f"[核心内容摘要]:\n{summary}\n")

                # 4. 自动翻译为目标语言（示例翻译为英文/中文）
                translated = self.translate_text(generated, target_language='en' if any('\u4e00' <= c <= '\u9fff' for c in generated) else 'zh-cn')
                print(f"[语言翻译对应]:\n{translated}\n")
                print("-" * 50)

            except (KeyboardInterrupt, EOFError):
                print("\n已安全退出程序。")
                break


# ==========================================
# 交互程序入口
# ==========================================
if __name__ == "__main__":
    assistant = UnifiedWritingAssistant(llm_instance=llm)
    assistant.interact_with_user()
