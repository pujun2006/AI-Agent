# tasks.py
from celery import Celery
import time

# 1. 配置 Broker (消息中间件) 与 Backend (结果存储)
app = Celery(
    'mail_tasks',
    broker='redis://localhost:6379/0',
    backend='redis://localhost:6379/1'  # 引入 Backend 记录任务状态与返回结果
)

# 2. Celery 性能与行为优化配置
app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='Asia/Shanghai',
    enable_utc=True,
)


@app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=5,
    autoretry_for=(Exception,)  # 遇到异常自动重试
)
def process_email(self, email_data: dict) -> str:
    """
    处理单个邮件任务 (Worker 端执行)
    """
    subject = email_data.get('subject', '无主题')
    recipient = email_data.get('recipient', 'unknown@example.com')

    print(f"[{self.request.id}] 开始处理邮件: '{subject}' -> 发往 {recipient}")

    # 模拟耗时 I/O 操作 (如调用 SMTP 或 DashScope/LLM API 润色)
    time.sleep(2)

    return f"邮件 '{subject}' 成功发送至 {recipient}"
