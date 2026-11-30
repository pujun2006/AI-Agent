import os
from dotenv import load_dotenv
from jinja2 import Template
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问模型客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3  # 保持生成内容精准稳定
)

# 定义自适应邮件模板
adaptive_template = """
尊敬的 {{ recipient_name }}：

{{ greeting }}

{{ dynamic_content }}

此致，
{{ sender_name }}
""".strip()


def generate_dynamic_content(context: str) -> str:
    """使用通义千问模型根据上下文生成动态邮件正文内容"""
    print(f"--> 调用通义千问模型生成关于【{context}】的内容...")

    prompt = (
        f"请围绕主题【{context}】，撰写 1-2 句简洁、专业且礼貌的邮件正文内容。"
        "要求直接输出正文语句，不要包含尊称、称呼或落款信息。"
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        print(f"[警告] 调用通义千问 API 失败: {e}")
        return f"关于{context}的相关工作正在按计划有序推进中，我们将持续为您更新进展。"  # 降级默认内容


def generate_email(data: dict) -> str:
    """使用 Jinja2 模板渲染个性化邮件内容"""
    template = Template(adaptive_template)

    # 调用大模型生成动态正文内容并写入数据字典
    data["dynamic_content"] = generate_dynamic_content(data["context"])

    return template.render(data)


if __name__ == '__main__':
    # 示例数据
    email_data = {
        "recipient_name": "李先生",
        "greeting": "感谢您一直以来的支持与信任。",
        "context": "项目的最新进展",
        "sender_name": "张经理"
    }

    # 生成并打印邮件内容
    email_content = generate_email(email_data)

    print("\n=== 生成的个性化邮件内容 ===\n")
    print(email_content)
