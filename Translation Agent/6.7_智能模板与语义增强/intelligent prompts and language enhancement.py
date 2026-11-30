import os
import nltk
from dotenv import load_dotenv
from nltk.corpus import wordnet

# LangChain & 通义千问核心模块
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 首次运行确保下载 NLTK 词库 (若已下载则自动跳过)
try:
    wordnet.ensure_loaded()
except LookupError:
    nltk.download('wordnet', quiet=True)

# 1. 加载环境变量 (.env)
load_dotenv()


class LanguageAssistance:
    """语言辅助模块，基于通义千问与 NLTK，支持同义词查找、智能补全与句子润色优化。"""

    def __init__(self, max_retries: int = 3):
        # 1. 初始化历史记录列表
        self.history = []

        # 2. 初始化通义千问大模型客户端，配置自动重试机制
        base_llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
            temperature=0.5
        )
        self.llm = base_llm.with_retry(
            stop_after_attempt=max_retries,
            wait_exponential_jitter=True
        )

        # 3. 构建句子自动补全 Chain
        self.autocomplete_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个英语写作助手。请对用户给出的不完整句子进行自然、流畅的补充完结。仅返回补充接续的后半部分内容，不要重复用户的开头，不要添加任何解释或多余字符。"),
            ("user", "请接续补全以下句子：\n{text}")
        ])
        self.autocomplete_chain = self.autocomplete_prompt | self.llm | StrOutputParser()

        # 4. 构建句子优化/润色 Chain
        self.optimize_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个专业的英语母语编辑。请重构并优化用户给出的句子，使其更加简洁（concise）、清晰（clear）且符合学术/专业表达习惯。仅输出优化后的最终句子。"),
            ("user", "请优化以下句子：\n{text}")
        ])
        self.optimize_chain = self.optimize_prompt | self.llm | StrOutputParser()

    def suggest_synonyms(self, word: str, limit: int = 8) -> list:
        """为给定单词提供格式化后的同义词建议（排除原词本身及带下划线的组合词）。"""
        clean_word = word.strip().lower()
        synonyms = set()

        for syn in wordnet.synsets(clean_word):
            for lemma in syn.lemmas():
                name = lemma.name().replace('_', ' ').lower()
                # 过滤原词本身
                if name != clean_word:
                    synonyms.add(name)

        result = list(synonyms)[:limit]
        self.add_to_history("Synonyms Lookup", f"Word: '{word}' -> Found: {result}")
        return result

    def auto_complete(self, text: str) -> str:
        """基于部分输入内容自动补全句子。"""
        try:
            completion = self.autocomplete_chain.invoke({"text": text}).strip()
            full_sentence = f"{text.strip()} {completion}"
            print(f"Auto-completion added: {completion}")
            self.add_to_history("Auto-Complete", full_sentence)
            return completion
        except Exception as e:
            print(f"❌ 自动补全失败: {str(e)}")
            return ""

    def optimize_sentence(self, text: str) -> str:
        """通过通义千问模型优化句子结构与学术表达。"""
        try:
            optimized_text = self.optimize_chain.invoke({"text": text}).strip()
            print(f"Optimized Sentence: {optimized_text}")
            self.add_to_history("Sentence Optimization", f"Original: {text} | Optimized: {optimized_text}")
            return optimized_text
        except Exception as e:
            print(f"❌ 句子优化失败: {str(e)}")
            return text

    def add_to_history(self, action_type: str, detail: str):
        """记录用户的操作类型与详情。"""
        self.history.append({"action": action_type, "detail": detail})

    def show_history(self):
        """结构化展示用户的使用历史。"""
        print("\n================ Input & Action History ================")
        if not self.history:
            print("No history recorded.")
            return

        for idx, entry in enumerate(self.history, 1):
            print(f"{idx}. [{entry['action']}] {entry['detail']}")
        print("========================================================")


# ================= 运行测试 =================
def main():
    assistant = LanguageAssistance()

    # 1. 测试：同义词建议
    word = "communication"
    synonyms = assistant.suggest_synonyms(word)
    print(f"Synonyms for '{word}': {synonyms}\n" + "-" * 50)

    # 2. 测试：自动补全句子
    incomplete_sentence = "The future of technology lies in"
    completion = assistant.auto_complete(incomplete_sentence)
    print(f"Full Result: {incomplete_sentence} {completion}\n" + "-" * 50)

    # 3. 测试：句子优化
    sentence = "The communication systems of the future are expected to be extremely fast and highly reliable."
    optimized_sentence = assistant.optimize_sentence(sentence)
    print(f"Optimized Sentence: {optimized_sentence}\n" + "-" * 50)

    # 4. 展示输入历史
    assistant.show_history()


if __name__ == "__main__":
    main()
