import os
import asyncio
from dotenv import load_dotenv
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel

from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量并初始化 FastAPI 应用
load_dotenv()
app = FastAPI(title="Financial Event Webhook Service")

# 2. 初始化通义千问模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.3
)

# 3. 构建风控与审核 LCEL 处理链
order_audit_prompt = PromptTemplate.from_template(
    "【订单风控审核】收到新订单信息如下：\n"
    "订单号：{order_id} | 金额：￥{amount} | 客户类型：{user_type}\n"
    "请评估该笔订单的风险等级（低风险/中风险/高风险），并给出 2 条合规处理建议。"
)

order_audit_chain = order_audit_prompt | llm | StrOutputParser()


# 4. 定义传入的 Webhook 数据结构 (Pydantic Schema)
class NewOrderPayload(BaseModel):
    order_id: str
    amount: float
    user_type: str


# 异步后台分析逻辑（防止阻塞 Webhook 回调响应）
async def process_order_event_async(payload: NewOrderPayload):
    print(f"\n📩 [Webhook 收到新订单事件] 开始异步分析订单: {payload.order_id}")
    try:
        audit_opinion = await order_audit_chain.ainvoke({
            "order_id": payload.order_id,
            "amount": payload.amount,
            "user_type": payload.user_type
        })
        print(f"✅ [订单 {payload.order_id} 审核完成] 通义千问给出风控意见：\n{audit_opinion}\n")
    except Exception as e:
        print(f"❌ 订单 {payload.order_id} 处理异常: {e}")


# 5. 定义 Webhook 接收端点
@app.post("/webhook/new-order")
async def on_new_order_webhook(payload: NewOrderPayload, background_tasks: BackgroundTasks):
    if not payload.order_id:
        raise HTTPException(status_code=400, detail="Invalid order_id")

    # 将通义千问的耗时分析任务丢入异步后台队列，以便立即向上游平台返回 200 OK 确认收包
    background_tasks.add_task(process_order_event_async, payload)

    return {
        "status": "success",
        "message": f"Order {payload.order_id} received, analyzing asynchronously."
    }

# 启动服务器说明：
# 终端运行命令: uvicorn filename:app --reload --port 8000
