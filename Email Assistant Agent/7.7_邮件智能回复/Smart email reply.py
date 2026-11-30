import os
import random
import re
import time
from functools import wraps
from dotenv import load_dotenv

# 引入 LangChain 的通义千问集成
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

# 1. 加载环境变量 (.env)
load_dotenv()


class APIError(Exception):
    """自定义异常类，用于处理API请求过程中的错误。"""

    pass


def retry(retries=3, delay=1):
    """装饰器函数：实现重试逻辑，用于处理网络波动导致的临时故障。"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            while attempts < retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    print(f"第 {attempts} 次请求失败: {e}")
                    if attempts >= retries:
                        break
                    time.sleep(delay)
            # 缩进已修复：当尝试满 retries 次后，才在循环外抛出最终异常
            raise APIError(
                f"在重试 {retries} 次后 API 请求仍然失败，请检查网络或 API Key。"
            )

        return wrapper

    return decorator


class ConfigLoader:
    """配置加载器类：负责加载和校验 API 密钥及通义千问模型配置。"""

    def __init__(self, api_key: str = None):
        self.api_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
        )

    def validate(self):
        """验证 API 密钥合法性。"""
        if not self.api_key:
            print("警告: 未检测到 DASHSCOPE_API_KEY，请确保已配置环境变量。")
        elif not isinstance(self.api_key, str) or len(self.api_key) < 10:
            print("警告: API Key 格式或长度似乎不符合规范。")

    def load_model_config(self):
        """返回通义千问模型的相关配置参数。"""
        return {
            "model_id": os.getenv("LLM_MODEL_ID", "qwen-max"),
            "temperature": 0.3,
            "api_key": self.api_key,
        }


class ResponseGenerator:
    """回复生成器类：结合通义千问大模型自动生成商务邮件回复。"""

    def __init__(self, config: dict):
        self.config = config
        # 初始化通义千问 Chat 客户端
        self.llm = ChatTongyi(
            model=self.config["model_id"],
            dashscope_api_key=self.config["api_key"],
            temperature=self.config["temperature"],
        )

    @retry(retries=3, delay=2)
    def call_api(self, content: str) -> str:
        """调用通义千问生成邮件回复（附带失败自动重试机制）"""
        print("正在调用通义千问 API 生成回复...")

        system_prompt = (
            "你是一位高效、得体的商务行政助理。请根据用户提供的邮件内容，"
            "撰写一封简洁、专业且有礼貌的回复邮件（100字以内）。直接给出回复正文即可。"
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"收到的邮件如下：\n{content}"),
        ]

        response = self.llm.invoke(messages)
        return response.content.strip()


class EmailPreprocessor:
    """邮件预处理类：负责清理和规范输入的邮件正文。"""

    @staticmethod
    def preprocess(content: str) -> str:
        """去除多余空行与连续空格"""
        return re.sub(r"\s+", " ", content.strip())


class AIEmailResponder:
    """主类：封装完整的智能邮件回复流程。"""

    def __init__(self, api_key: str = None):
        self.config_loader = ConfigLoader(api_key)
        self.config_loader.validate()
        self.model_config = self.config_loader.load_model_config()
        self.response_generator = ResponseGenerator(self.model_config)

    def respond_to_email(self, email_content: str) -> str:
        print("正在预处理邮件内容...")
        cleaned_content = EmailPreprocessor.preprocess(email_content)
        print(f"预处理完成内容: {cleaned_content}")
        return self.response_generator.call_api(cleaned_content)


def log_execution(func):
    """记录函数执行时间的性能监控装饰器"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(
            f"\n[{func.__name__}] 流程执行完毕，耗时: {end_time - start_time:.2f} 秒。"
        )
        return result

    return wrapper


@log_execution
def main():
    print("正在初始化通义千问 AI 邮件回复系统...")

    responder = AIEmailResponder()

    user_email = """
    Hi, I wanted to check in on the project status.
    Let me know if there's anything I can assist with.
    """

    try:
        print("开始生成邮件回复...")
        response = responder.respond_to_email(user_email)
        print("\n=== AI 生成的回复内容 ===")
        print(response)
    except APIError as e:
        print(f"\n[错误] 无法生成回复: {e}")


if __name__ == "__main__":
    main()
