# send_tasks.py
# 运行步骤：1.进入D:\program\Redis\Redis-8.10.2-Windows-x64-msys2-with-Service，双击运行redis-server.exe
# 2.进入pycharm的terminal，键入：cd /d "D:\PycharmProjects\AI Agent Development and Applications\8_intelligent email assistant"，然后执行：celery -A tasks worker --loglevel=info -P gevent
# 3.运行send_tasks.py
from tasks import process_email
import time


def dispatch_batch_emails():
    print("================ 准备批量提交异步邮件任务 ================")

    async_results = []

    # 1. 批量异步提交任务 (不会阻塞主线程)
    start_time = time.time()
    for i in range(10):
        email_data = {
            'subject': f'系统通知 #{i + 1}',
            'recipient': f'user_{i + 1}@example.com'
        }
        # 使用 .delay() 或 .apply_async() 异步推送任务至 Redis 队列
        result = process_email.delay(email_data)
        async_results.append(result)
        print(f"✅ 任务已推送队列 | Task ID: {result.id} | 主题: {email_data['subject']}")

    push_duration = time.time() - start_time
    print(f"\n🚀 10 个任务提交完成！耗时仅仅: {push_duration:.4f} 秒（体现了主线程非阻塞响应能力）\n")

    # 2. (可选) 主线程继续处理其他业务，随后轮询检查任务状态
    print("正在等待 Worker 后台处理任务...")

    # 示范：检查其中某个任务的结果
    sample_result = async_results[0]
    # .get(timeout=...) 会阻塞等待，仅在需要同步获取结果时使用
    output = sample_result.get(timeout=10)
    print(f"\n📩 第一个任务处理结果追踪: {output}")


if __name__ == "__main__":
    dispatch_batch_emails()
