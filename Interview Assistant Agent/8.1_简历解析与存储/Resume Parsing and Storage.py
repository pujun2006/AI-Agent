import asyncio
import json
import logging
import os
import smtplib
import time
from email.mime.text import MIMEText
from functools import wraps
from typing import Callable, List, Optional

import asyncpg
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, EmailStr, Field

# ===========================================================================
# 1. 配置管理与全局初始化
# ===========================================================================
# 加载环境变量（仅保留通义千问 LLM API Key 的环境变量）
load_dotenv()

# 配置日志系统
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# 1.1 通义千问 LLM 客户端初始化
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY")
    or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.1,  # 低温度，确保结构化抽取精准稳定
)

# 1.2 PostgreSQL 数据库连接配置（硬编码/直接显式定义，不使用环境变量）
DB_CONFIG = {
    "user": "postgres",
    "password": "**********",  # 请替换为真实的 PostgreSQL 密码
    "database": "resumes_db",
    "host": "localhost",
    "port": 5432,
}

ADMIN_EMAIL = "admin@example.com"


# ===========================================================================
# 2. 数据模型定义 (Pydantic)
# ===========================================================================
class ResumeSchema(BaseModel):
    """解析后的简历结构化数据模型"""

    name: Optional[str] = Field(default=None, description="求职者姓名")
    email: Optional[EmailStr] = Field(
        default=None, description="电子邮箱地址"
    )
    phone: Optional[str] = Field(default=None, description="联系电话")
    skills: List[str] = Field(default_factory=list, description="技能列表")


# ===========================================================================
# 3. 基于通义千问的智能简历解析器
# ===========================================================================
class QwenResumeParser:
    """使用通义千问大模型进行简历文本提取"""

    @staticmethod
    def parse(resume_text: str) -> ResumeSchema:
        system_prompt = """你是一位专业的 HR 智能文本解析专家。
你的任务是从给定的简历文本中精确提取个人信息，并严格以 JSON 格式输出。

输出格式要求如下（只返回纯 JSON，不要带 markdown 标记或额外解释）：
{
    "name": "姓名/None",
    "email": "邮箱/None",
    "phone": "电话/None",
    "skills": ["技能1", "技能2"]
}"""

        user_prompt = f"请解析以下简历内容：\n\n{resume_text}"

        try:
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )

            # 提取 JSON 字符串并反序列化
            raw_content = response.content.strip()
            # 兼容处理可能携带的 markdown 代码块标记
            if raw_content.startswith("```json"):
                raw_content = raw_content.split("```json")[1].split("```")[0]
            elif raw_content.startswith("```"):
                raw_content = raw_content.split("```")[1].split("```")[0]

            data = json.loads(raw_content)
            return ResumeSchema(**data)

        except Exception as e:
            logging.error(f"大模型简历解析失败: {e}")
            return ResumeSchema()  # 返回空结构模型防止崩溃


# ===========================================================================
# 4. PostgreSQL 异步数据库管理器 (基于 asyncpg)
# ===========================================================================
class PostgresDatabaseManager:
    """PostgreSQL 数据库异步操作封装"""

    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None

    async def connect(self):
        """建立连接池并初始化数据库表"""
        try:
            # 直接使用代码中定义的 DB_CONFIG 参数建立连接
            self.pool = await asyncpg.create_pool(**DB_CONFIG)
            logging.info(
                f"已建立 PostgreSQL 连接池 -> {DB_CONFIG['database']}@{DB_CONFIG['host']}"
            )
            await self._init_tables()
        except Exception as e:
            logging.error(f"PostgreSQL 连接失败: {e}")
            await self._alert_admin(f"PostgreSQL 连接异常: {e}")
            raise

    async def _init_tables(self):
        """创建 PostgreSQL 存储表（如果不存在）"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS resumes (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(100),
                    email VARCHAR(150),
                    phone VARCHAR(50),
                    skills TEXT[],  -- 使用 PostgreSQL 原生数组类型
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            logging.info("PostgreSQL 数据表 [resumes] 验证/初始化完成。")

    async def save_resume(self, data: ResumeSchema):
        """异步写入解析后的简历数据"""
        try:
            async with self.pool.acquire() as conn:
                query = """
                    INSERT INTO resumes (name, email, phone, skills) 
                    VALUES ($1, $2, $3, $4)
                """
                await conn.execute(
                    query, data.name, data.email, data.phone, data.skills
                )
                logging.info(f"简历数据已成功存入 PostgreSQL -> 求职者: {data.name}")
        except Exception as e:
            logging.error(f"数据写入 PostgreSQL 失败: {e}")
            await self._alert_admin(f"数据写入 PostgreSQL 失败: {e}")
            raise

    async def close(self):
        """释放连接池"""
        if self.pool:
            await self.pool.close()
            logging.info("PostgreSQL 连接池已关闭。")

    async def _alert_admin(self, message: str):
        """发送异常邮件警报"""
        try:
            msg = MIMEText(message)
            msg["Subject"] = "【系统告警】PostgreSQL 数据库异常通知"
            msg["From"] = "noreply@example.com"
            msg["To"] = ADMIN_EMAIL

            with smtplib.SMTP("localhost") as server:
                server.sendmail(
                    "noreply@example.com", ADMIN_EMAIL, msg.as_string()
                )
            logging.info(f"已向管理员 {ADMIN_EMAIL} 发送告警邮件。")
        except Exception as e:
            logging.error(f"发送告警邮件失败: {e}")


# ===========================================================================
# 5. 性能监控与主流程执行
# ===========================================================================
def performance_monitor(func: Callable) -> Callable:
    """异步性能监控装饰器"""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        result = await func(*args, **kwargs)
        elapsed = time.time() - start_time
        logging.info(f"函数 [{func.__name__}] 处理耗时: {elapsed:.2f} 秒")
        return result

    return wrapper


@performance_monitor
async def process_resume_pipeline(resume_raw_text: str):
    """简历处理完整流水线：解析 -> 校验 -> 入库"""
    logging.info("开始执行简历自动化处理流水线...")

    # 1. 通义千问智能解析提取
    parsed_data: ResumeSchema = QwenResumeParser.parse(resume_raw_text)
    logging.info(f"LLM 解析成功: {parsed_data.model_dump_json(indent=2)}")

    # 2. 异步写入 PostgreSQL
    db = PostgresDatabaseManager()
    try:
        await db.connect()
        await db.save_resume(parsed_data)
    finally:
        await db.close()


if __name__ == "__main__":
    # 样例非结构化简历文本
    sample_resume = """
    John Doe
    Email: john.doe@example.com
    Phone: +1-123-456-7890
    Skills: Python, Machine Learning, Data Analysis, SQL, PostgreSQL
    """

    # 启动异步主事件循环
    asyncio.run(process_resume_pipeline(sample_resume))
