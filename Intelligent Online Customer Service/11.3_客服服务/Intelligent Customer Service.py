import os
import re
import json
import logging
import random
from typing import List, Dict, Any
from dotenv import load_dotenv
from flask import Flask, request, Response

# 1. 加载环境变量
load_dotenv()

# 2. 导入 LangChain 通义千问模块与消息类型
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 配置日志记录
logging.basicConfig(
    filename='integrated_bot.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# ------------------------------------------------------------------------------
# 业务逻辑服务模块
# ------------------------------------------------------------------------------

class RecommendationSystem:
    """推荐系统模块"""

    def __init__(self):
        self.products = {
            "electronics": ["手机", "笔记本电脑", "蓝牙耳机", "智能手表"],
            "books": ["Python编程实战", "机器学习导论", "深度学习与大模型"],
            "clothes": ["舒适T恤", "专业运动鞋", "防风夹克"]
        }

    def recommend(self, category: str) -> List[str]:
        if category not in self.products:
            return ["暂无推荐商品"]
        return random.sample(self.products[category], min(2, len(self.products[category])))


class OrderManagement:
    """订单与售后管理模块"""

    @staticmethod
    def extract_order_id(text: str) -> str:
        """从用户文本中提取数字订单号"""
        match = re.search(r'\d+', text)
        return match.group(0) if match else ""

    def query_order(self, text: str) -> str:
        order_id = self.extract_order_id(text)
        if order_id:
            return f"订单【{order_id}】目前正在正常处理中，预计将在24小时内发货。"
        return "未能识别到有效的订单号，请提供订单号（例如：查询订单12345）。"

    def process_refund(self, text: str) -> str:
        order_id = self.extract_order_id(text)
        if order_id:
            return f"订单【{order_id}】的退款申请已成功提交，将在3个工作日内原路退回。"
        return "申请退款请提供对应的订单号（例如：退货订单12345）。"


# ------------------------------------------------------------------------------
# 核心智能体模块 (LangChain + ChatTongyi)
# ------------------------------------------------------------------------------

class TongyiChatbot:
    """集成了意图识别、上下文管理与千问大模型的核心智能体"""

    def __init__(self, max_context_length: int = 10):
        self.max_context_length = max_context_length

        # 初始化通义千问模型
        self.llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY"),
            temperature=0.7
        )

        # 推荐系统与订单系统实例
        self.recommendation_system = RecommendationSystem()
        self.order_management = OrderManagement()

        # 规则意图词典
        self.intents = {
            "order_query": ["查询订单", "订单状态", "订单跟踪"],
            "refund_request": ["退货", "退款", "申请退款"],
            "recommend_electronics": ["推荐电子产品", "买手机", "笔记本"],
            "recommend_books": ["推荐书籍", "学python", "推荐书"],
            "recommend_clothes": ["推荐衣服", "买鞋子", "运动鞋"]
        }

        # 上下文消息列表 (使用 LangChain Message 对象)
        self.messages = [
            SystemMessage(content="你是一名专业、热情且有耐心的智能客服助手。")
        ]

    def add_to_context(self, role: str, content: str):
        """添加对话纪录并控制最大历史轮数"""
        if role == "user":
            self.messages.append(HumanMessage(content=content))
        elif role == "assistant":
            self.messages.append(AIMessage(content=content))

        # 保持系统提示词，限制对话最大轮数
        if len(self.messages) > self.max_context_length + 1:
            self.messages = [self.messages[0]] + self.messages[-self.max_context_length:]
        logging.info(f"Updated context ({role}): {content}")

    def identify_intent(self, user_input: str) -> str:
        """基于规则关键词识别用户意图"""
        for intent, keywords in self.intents.items():
            if any(kw in user_input for kw in keywords):
                return intent
        return "general_llm"

    def generate_llm_response(self, user_input: str) -> str:
        """通用问答：调用通义千问生成回答"""
        self.add_to_context("user", user_input)
        try:
            response = self.llm.invoke(self.messages)
            reply = response.content.strip()
            self.add_to_context("assistant", reply)
            return reply
        except Exception as e:
            logging.error(f"Error calling ChatTongyi API: {e}")
            return "抱歉，系统生成回复时遇到问题，请稍后再试。"

    def handle_user_input(self, user_input: str) -> str:
        """意图路由与分发处理主入口"""
        if not user_input.strip():
            return "请输入您的需求。"

        intent = self.identify_intent(user_input)

        if intent == "order_query":
            reply = self.order_management.query_order(user_input)
        elif intent == "refund_request":
            reply = self.order_management.process_refund(user_input)
        elif intent == "recommend_electronics":
            items = self.recommendation_system.recommend("electronics")
            reply = f"为您推荐以下热门电子产品：{', '.join(items)}"
        elif intent == "recommend_books":
            items = self.recommendation_system.recommend("books")
            reply = f"为您推荐以下优质书籍：{', '.join(items)}"
        elif intent == "recommend_clothes":
            items = self.recommendation_system.recommend("clothes")
            reply = f"为您推荐以下潮流服饰：{', '.join(items)}"
        else:
            # 匹配不到特定规则时，进入大模型通用对话/FAQ
            return self.generate_llm_response(user_input)

        # 记录特定逻辑分支产生的回复到上下文
        self.add_to_context("user", user_input)
        self.add_to_context("assistant", reply)
        return reply


# ------------------------------------------------------------------------------
# Flask 服务与 Webhook 路由
# ------------------------------------------------------------------------------

app = Flask(__name__)
bot = TongyiChatbot()


@app.route('/webhook', methods=['POST'])
def webhook_handler():
    """处理外部 HTTP Webhook 请求"""
    data = request.json or {}
    user_message = data.get('message', '')

    if not user_message:
        err_body = json.dumps({"reply": "发送内容不能为空"}, ensure_ascii=False)
        return Response(err_body, mimetype='application/json; charset=utf-8'), 400

    response_text = bot.handle_user_input(user_message)

    # 显式使用 json.dumps(..., ensure_ascii=False) 输出可读中文
    response_body = json.dumps({"reply": response_text}, ensure_ascii=False)
    return Response(response_body, mimetype='application/json; charset=utf-8')


def terminal_interaction():
    """本地终端交互模式"""
    print("==========================================")
    print("欢迎使用通义千问智能客服系统！输入 'exit' 退出程序。")
    print("==========================================")
    while True:
        user_input = input("\n用户: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("助手: 感谢使用，再见！")
            break
        if not user_input:
            continue
        response = bot.handle_user_input(user_input)
        print(f"助手: {response}")


if __name__ == "__main__":
    # 如果直接运行脚本，默认启动终端交互模式
    # 如果需要部署 Web 服务，取消下一行的注释并执行：
    # app.run(host='0.0.0.0', port=5000)
    terminal_interaction()
