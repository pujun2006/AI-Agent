# import logging
# from contextlib import contextmanager
# from typing import Dict, List, Any, Optional
# import psycopg2
# from psycopg2 import pool
# from psycopg2.extras import RealDictCursor
#
# # 日志配置
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
#
# # ================= 1. 数据库配置与连接池初始化 =================
# DB_CONFIG = {
#     "dbname": "mail_db",
#     "user": "postgres",
#     "password": "121907098",  # 请根据实际情况修改密码
#     "host": "localhost",
#     "port": 5432
# }
#
# try:
#     # 初始化连接池（最小 1 个连接，最大 10 个连接）
#     db_pool = pool.SimpleConnectionPool(minconn=1, maxconn=10, **DB_CONFIG)
#     logging.info("数据库连接池创建成功")
# except Exception as e:
#     logging.error(f"连接池创建失败: {e}")
#     db_pool = None
#
#
# @contextmanager
# def get_db_connection():
#     """从连接池获取连接的上下文管理器，确保连接正常安全归还"""
#     if db_pool is None:
#         raise RuntimeError("数据库连接池未成功初始化")
#     conn = db_pool.getconn()
#     try:
#         yield conn
#     finally:
#         db_pool.putconn(conn)
#
#
# # ================= 2. 数据库表与索引初始化 =================
# def init_db():
#     """创建邮件存储表及相关性能索引"""
#     create_table_sql = """
#         CREATE TABLE IF NOT EXISTS emails (
#             id SERIAL PRIMARY KEY,
#             subject VARCHAR(255) NOT NULL,
#             sender VARCHAR(255) NOT NULL,
#             received_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
#             category VARCHAR(50) NOT NULL,
#             content TEXT
#         );
#         CREATE INDEX IF NOT EXISTS idx_emails_category ON emails(category);
#         CREATE INDEX IF NOT EXISTS idx_emails_received_at ON emails(received_at DESC);
#     """
#     try:
#         with get_db_connection() as conn:
#             with conn.cursor() as cursor:
#                 cursor.execute(create_table_sql)
#                 conn.commit()
#         logging.info("数据库表及索引初始化完成")
#     except Exception as e:
#         logging.error(f"初始化数据库表失败: {e}")
#         raise
#
#
# # ================= 3. 邮件核心存储与查询接口 =================
# def store_email(email_data: Dict[str, Any], category: str) -> Optional[int]:
#     """
#     存储邮件及其分类信息
#     :param email_data: 包含 subject, sender, content 等字段的字典
#     :param category: 邮件分类名称
#     :return: 插入记录的数据库 ID
#     """
#     insert_sql = """
#         INSERT INTO emails (subject, sender, received_at, category, content)
#         VALUES (%s, %s, COALESCE(%s, NOW()), %s, %s)
#         RETURNING id;
#     """
#     subject = email_data.get('subject', '无主题')
#     sender = email_data.get('sender', '未知发件人')
#     received_at = email_data.get('received_at')  # 若为 None，数据库会使用系统当前时间
#     content = email_data.get('content', '')
#
#     try:
#         with get_db_connection() as conn:
#             with conn.cursor() as cursor:
#                 cursor.execute(insert_sql, (subject, sender, received_at, category, content))
#                 inserted_id = cursor.fetchone()[0]
#                 conn.commit()
#                 return inserted_id
#     except Exception as e:
#         logging.error(f"存储邮件异常: {e}")
#         return None
#
#
# def query_emails(category: str, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
#     """
#     按分类查询邮件列表（支持分页，以字典列表形式返回结果）
#     :param category: 目标分类名称
#     :param limit: 获取记录条数
#     :param offset: 查询偏移量（用于分页）
#     :return: 邮件字典列表
#     """
#     select_sql = """
#         SELECT id, subject, sender, received_at, category, content
#         FROM emails
#         WHERE category = %s
#         ORDER BY received_at DESC
#         LIMIT %s OFFSET %s;
#     """
#     try:
#         with get_db_connection() as conn:
#             # 使用 RealDictCursor 使得查询结果按字典形式输出
#             with conn.cursor(cursor_factory=RealDictCursor) as cursor:
#                 cursor.execute(select_sql, (category, limit, offset))
#                 results = cursor.fetchall()
#                 return [dict(row) for row in results]
#     except Exception as e:
#         logging.error(f"查询邮件异常: {e}")
#         return []
#
#
# # ================= 4. 功能演示与测试 =================
# if __name__ == "__main__":
#     # 1. 自动初始化表结构
#     init_db()
#
#     # 2. 模拟插入邮件
#     sample_email = {
#         'subject': '项目周报与进度汇报',
#         'sender': 'manager@example.com',
#         'content': '本周项目开发顺利，Celery 异步任务服务已调通。'
#     }
#
#     mail_id = store_email(sample_email, category='任务型邮件')
#     if mail_id:
#         print(f"\n✅ 邮件插入成功！数据库记录 ID 为: {mail_id}")
#
#     # 3. 按分类查询邮件
#     emails = query_emails(category='任务型邮件', limit=5)
#     print(f"\n📩 分类【任务型邮件】查询结果（共 {len(emails)} 条）:")
#     for mail in emails:
#         print(
#             f" - [ID: {mail['id']}] [{mail['category']}] {mail['subject']} "
#             f"| 发件人: {mail['sender']} | 接收时间: {mail['received_at']}"
#         )


import logging
import os
from contextlib import contextmanager
from enum import Enum
from typing import Dict, List, Any, Optional, Union
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor

# 日志配置
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ================= 1. 邮件分类定义与校验 =================
class EmailCategory(str, Enum):
    """支持的邮件分类枚举"""
    TASK = "任务型邮件"
    NOTIFICATION = "通知型邮件"
    MEETING = "会议型邮件"
    APPROVAL = "审批型邮件"
    MARKETING = "推广营销邮件"
    OTHER = "其他邮件"

    @classmethod
    def normalize(cls, category: Union["EmailCategory", str]) -> str:
        """校验并规范化分类名称，非法分类抛出 ValueError"""
        if isinstance(category, cls):
            return category.value
        if isinstance(category, str):
            for item in cls:
                if item.value == category or item.name == category.upper():
                    return item.value
        valid_values = [item.value for item in cls]
        raise ValueError(f"不支持的邮件分类: {category!r}，可选分类为: {valid_values}")


# ================= 2. 数据库配置与连接池初始化 =================
DB_CONFIG = {
    "dbname": os.getenv("PG_DBNAME", "mail_db"),
    "user": os.getenv("PG_USER", "postgres"),
    "password": os.getenv("PG_PASSWORD", "121907098"),
    "host": os.getenv("PG_HOST", "localhost"),
    "port": int(os.getenv("PG_PORT", "5432")),
}

try:
    # 多线程/异步环境建议使用 ThreadedConnectionPool
    db_pool = pool.ThreadedConnectionPool(minconn=1, maxconn=10, **DB_CONFIG)
    logging.info("数据库连接池创建成功")
except Exception as e:
    logging.error(f"连接池创建失败: {e}")
    db_pool = None


@contextmanager
def get_db_connection():
    """从连接池获取连接的上下文管理器，确保连接正常安全归还"""
    if db_pool is None:
        raise RuntimeError("数据库连接池未成功初始化")
    conn = db_pool.getconn()
    try:
        # 若连接意外关闭，尝试重新获取可用连接
        if conn.closed:
            db_pool.putconn(conn, close=True)
            conn = db_pool.getconn()
        yield conn
        db_pool.putconn(conn)
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        db_pool.putconn(conn, close=conn.closed)
        raise


# ================= 3. 数据库表与索引初始化 =================
def init_db():
    """创建邮件存储表及相关性能索引"""
    create_table_sql = """
        CREATE TABLE IF NOT EXISTS emails (
            id SERIAL PRIMARY KEY,
            subject VARCHAR(255) NOT NULL,
            sender VARCHAR(255) NOT NULL,
            received_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            category VARCHAR(50) NOT NULL,
            content TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_emails_category ON emails(category);
        CREATE INDEX IF NOT EXISTS idx_emails_received_at ON emails(received_at DESC);
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(create_table_sql)
                conn.commit()
        logging.info("数据库表及索引初始化完成")
    except Exception as e:
        logging.error(f"初始化数据库表失败: {e}")
        raise


# ================= 4. 邮件核心存储与查询接口 =================
def store_email(
    email_data: Dict[str, Any],
    category: Union[EmailCategory, str] = EmailCategory.OTHER,
) -> Optional[int]:
    """
    存储邮件及其分类信息
    :param email_data: 包含 subject, sender, content, received_at 等字段的字典
    :param category: EmailCategory 枚举或合法分类字符串
    :return: 插入记录的数据库 ID
    """
    normalized_category = EmailCategory.normalize(category)

    insert_sql = """
        INSERT INTO emails (subject, sender, received_at, category, content)
        VALUES (%s, %s, COALESCE(%s, NOW()), %s, %s)
        RETURNING id;
    """
    subject = email_data.get("subject") or "无主题"
    sender = email_data.get("sender") or "未知发件人"
    received_at = email_data.get("received_at")
    content = email_data.get("content") or ""

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    insert_sql,
                    (subject, sender, received_at, normalized_category, content),
                )
                inserted_id = cursor.fetchone()[0]
                conn.commit()
                return inserted_id
    except Exception as e:
        logging.error(f"存储邮件异常: {e}")
        return None


def query_emails(
    category: Optional[Union[EmailCategory, str]] = None,
    limit: int = 20,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """
    查询邮件列表：
    - 传入 category 时按指定分类筛选
    - category 为 None 时查询所有分类邮件
    """
    if limit <= 0 or offset < 0:
        raise ValueError("limit 必须大于 0，offset 不能为负数")

    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                if category is not None:
                    normalized_category = EmailCategory.normalize(category)
                    select_sql = """
                        SELECT id, subject, sender, received_at, category, content
                        FROM emails
                        WHERE category = %s
                        ORDER BY received_at DESC
                        LIMIT %s OFFSET %s;
                    """
                    cursor.execute(select_sql, (normalized_category, limit, offset))
                else:
                    select_sql = """
                        SELECT id, subject, sender, received_at, category, content
                        FROM emails
                        ORDER BY received_at DESC
                        LIMIT %s OFFSET %s;
                    """
                    cursor.execute(select_sql, (limit, offset))

                results = cursor.fetchall()
                return [dict(row) for row in results]
    except ValueError:
        raise
    except Exception as e:
        logging.error(f"查询邮件异常: {e}")
        return []


def print_emails(emails: List[Dict[str, Any]], title: str):
    """格式化打印邮件列表，每条均显式展示分类"""
    print(f"\n📩 {title}（共 {len(emails)} 条）:")
    if not emails:
        print(" - 暂无记录")
        return
    for mail in emails:
        print(
            f" - [ID: {mail['id']}] [{mail['category']}] {mail['subject']} "
            f"| 发件人: {mail['sender']} | 接收时间: {mail['received_at']}"
        )


# ================= 5. 功能演示与测试 =================
if __name__ == "__main__":
    init_db()

    sample_emails = [
        (
            {
                "subject": "项目周报与进度汇报",
                "sender": "manager@example.com",
                "content": "本周项目开发顺利，异步任务服务已调通。",
            },
            EmailCategory.TASK,
        ),
        (
            {
                "subject": "系统维护升级公告",
                "sender": "ops@example.com",
                "content": "今晚 23:00 至次日 01:00 进行数据库维护。",
            },
            EmailCategory.NOTIFICATION,
        ),
        (
            {
                "subject": "Q4 架构评审会议邀请",
                "sender": "lead@example.com",
                "content": "请于周三下午 15:00 参加架构评审会。",
            },
            EmailCategory.MEETING,
        ),
        (
            {
                "subject": "服务器扩容预算审批单",
                "sender": "finance@example.com",
                "content": "请审批本月新增节点费用。",
            },
            EmailCategory.APPROVAL,
        ),
    ]

    for data, cat in sample_emails:
        mail_id = store_email(data, category=cat)
        if mail_id:
            print(f"✅ 邮件插入成功！ID: {mail_id} | 分类: {cat.value}")

    # 1. 按单个分类查询
    task_mails = query_emails(category=EmailCategory.TASK, limit=5)
    print_emails(task_mails, f"分类【{EmailCategory.TASK.value}】查询结果")

    # 2. 查询全部分类邮件（可直观看到每条邮件各自所属的分类）
    all_mails = query_emails(category=None, limit=10)
    print_emails(all_mails, "全部分类邮件查询结果")
