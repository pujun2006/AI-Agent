import os
import logging
import re
from dotenv import load_dotenv

# 1. 加载环境变量 (.env)
load_dotenv()

# 导入 LangChain 的通义千问模型和消息类型
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 配置日志记录
logging.basicConfig(
    filename='customer_service.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class CustomerServiceBot:
    """智能客服系统（基于 LangChain + 通义千问 ChatTongyi）"""

    def __init__(self):
        # 2. 初始化通义千问大模型
        self.llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY"),
            temperature=0.7
        )

        # 使用 LangChain 的 Message 对象管理上下文
        self.messages = [
            SystemMessage(content="你是一名热情、专业且有耐心的智能客服助手。")
        ]

    def add_to_context(self, message_type: str, content: str):
        """将消息加入对话历史并控制上下文长度"""
        if message_type == "user":
            msg = HumanMessage(content=content)
        elif message_type == "assistant":
            msg = AIMessage(content=content)
        else:
            return

        self.messages.append(msg)
        # 限制历史消息数量（保留 system 消息和最近 10 条对话）
        if len(self.messages) > 11:
            self.messages = [self.messages[0]] + self.messages[-10:]
        logging.info(f"Added to context ({message_type}): {content}")

    def generate_response(self, user_input: str) -> str:
        """调用 ChatTongyi 生成响应"""
        self.add_to_context("user", user_input)
        try:
            # LangChain 模式直接传入 messages 数组调用 invoke
            response = self.llm.invoke(self.messages)
            reply = response.content.strip()
            self.add_to_context("assistant", reply)
            return reply
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return "抱歉，系统繁忙，请稍后再试。"

    def _extract_order_id(self, text: str) -> str:
        """解析订单号"""
        match = re.search(r'\d+', text)
        return match.group(0) if match else None

    def handle_order_query(self, user_input: str) -> str:
        """订单查询逻辑"""
        order_id = self._extract_order_id(user_input)
        if order_id:
            return f"订单【{order_id}】目前正在处理中，预计将在24小时内发货。"
        return "请提供有效的订单号（例如：查询订单123456）。"

    def handle_return_request(self, user_input: str) -> str:
        """退换货申请逻辑"""
        order_id = self._extract_order_id(user_input)
        if order_id:
            return f"订单【{order_id}】的退货申请已提交，退货标签已发送至您的注册邮箱。"
        return "申请退货请提供对应的订单号（例如：退货 123456）。"

    def answer_faq(self, question: str) -> str:
        """通用客服问题回答"""
        return self.generate_response(question)

    def interact_with_user(self):
        """交互主流程"""
        print("欢迎使用智能客服系统！输入 'exit' 或 'quit' 退出。\n")
        while True:
            user_input = input("用户: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit"]:
                print("助手: 感谢您的咨询，再见！")
                break

            if "订单" in user_input and "退" not in user_input:
                response = self.handle_order_query(user_input)
            elif "退货" in user_input or "退款" in user_input:
                response = self.handle_return_request(user_input)
            else:
                response = self.answer_faq(user_input)

            print(f"助手: {response}\n")


if __name__ == "__main__":
    bot = CustomerServiceBot()
    bot.interact_with_user()
