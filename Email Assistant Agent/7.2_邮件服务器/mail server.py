# email_assistant_system.py
import imaplib
import smtplib
import email
from email.header import decode_header, Header
from email.mime.text import MIMEText
from contextlib import contextmanager
import logging
from typing import List, Dict, Any, Optional
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor

# 配置全局日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==============================================================================
# 配置区域 (按实际情况修改)
# ==============================================================================
DB_CONFIG = {
    "dbname": "mail_db",
    "user": "postgres",
    "password": "*******",  # 请替换为你的 PostgreSQL 密码
    "host": "localhost",
    "port": 5432
}
# EMAIL_CONFIG需要填写真实的邮箱信息
EMAIL_CONFIG = {
    "IMAP_SERVER": "imap.163.com",  # QQ: imap.qq.com | Gmail: imap.gmail.com
    "SMTP_SERVER": "smtp.163.com",  # QQ: smtp.qq.com | Gmail: smtp.gmail.com
    "USER_EMAIL": "*******",   # 填写真实邮箱地址
    "AUTH_CODE": "********"  # 邮箱应用授权码/专用密码，一般在邮箱里设置
}

# ==============================================================================
# 第一部分：PostgreSQL 数据库管理
# ==============================================================================
try:
    db_pool = pool.SimpleConnectionPool(minconn=1, maxconn=10, **DB_CONFIG)
    logging.info("数据库连接池初始化成功")
except Exception as e:
    logging.error(f"连接池创建失败: {e}")
    db_pool = None


@contextmanager
def get_db_connection():
    """连接池上下文管理器"""
    if db_pool is None:
        raise RuntimeError("数据库连接池未初始化，请检查数据库配置及服务状态。")
    conn = db_pool.getconn()
    try:
        yield conn
    finally:
        db_pool.putconn(conn)


def init_db():
    """初始化数据库表及索引"""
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


def store_email(email_data: Dict[str, Any], category: str = "未分类") -> Optional[int]:
    """持久化保存邮件数据"""
    insert_sql = """
        INSERT INTO emails (subject, sender, received_at, category, content)
        VALUES (%s, %s, COALESCE(%s, NOW()), %s, %s)
        RETURNING id;
    """
    subject = email_data.get('subject', '无主题')
    sender = email_data.get('sender', '未知发件人')
    received_at = email_data.get('received_at')
    content = email_data.get('content', '')

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(insert_sql, (subject, sender, received_at, category, content))
                inserted_id = cursor.fetchone()[0]
                conn.commit()
                return inserted_id
    except Exception as e:
        logging.error(f"存储邮件异常: {e}")
        return None


# ==============================================================================
# 第二部分：IMAP 邮件收取服务
# ==============================================================================
def decode_header_str(header_value: Optional[str]) -> str:
    """安全解码邮件头"""
    if not header_value:
        return ""
    decoded_fragments = []
    try:
        headers = decode_header(header_value)
        for fragment, encoding in headers:
            if isinstance(fragment, bytes):
                charset = encoding if encoding else 'utf-8'
                try:
                    decoded_fragments.append(fragment.decode(charset, errors='replace'))
                except (LookupError, UnicodeDecodeError):
                    decoded_fragments.append(fragment.decode('utf-8', errors='replace'))
            else:
                decoded_fragments.append(str(fragment))
        return "".join(decoded_fragments)
    except Exception as e:
        logging.warning(f"解码邮件头失败: {e}")
        return str(header_value)


def extract_email_body(msg: email.message.Message) -> str:
    """提取邮件正文"""
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition"))
            if content_type == "text/plain" and "attachment" not in content_disposition:
                payload = part.get_payload(decode=True)
                charset = part.get_content_charset() or 'utf-8'
                return payload.decode(charset, errors='replace')
            elif content_type == "text/html" and "attachment" not in content_disposition and not body:
                payload = part.get_payload(decode=True)
                charset = part.get_content_charset() or 'utf-8'
                body = payload.decode(charset, errors='replace')
    else:
        payload = msg.get_payload(decode=True)
        charset = msg.get_content_charset() or 'utf-8'
        body = payload.decode(charset, errors='replace')
    return body


# def fetch_unread_emails(
#         imap_server: str,
#         user_email: str,
#         auth_code: str,
#         port: int = 993,
#         mark_as_read: bool = True
# ) -> List[Dict[str, Any]]:
#     """从 IMAP 服务器获取未读邮件"""
#     fetched_emails = []
#     mail = None
#     try:
#         mail = imaplib.IMAP4_SSL(imap_server, port)
#         mail.login(user_email, auth_code)
#         mail.select("INBOX")
#
#         status, messages = mail.search(None, 'UNSEEN')
#         if status != 'OK' or not messages[0]:
#             logging.info("未发现未读邮件。")
#             return []
#
#         email_ids = messages[0].split()
#         logging.info(f"检索到 {len(email_ids)} 封未读邮件，开始解析...")
#
#         for e_id in email_ids:
#             fetch_cmd = "(RFC822)" if mark_as_read else "(BODY.PEEK[])"
#             res_status, msg_data = mail.fetch(e_id, fetch_cmd)
#             if res_status != 'OK':
#                 continue
#
#             for response_part in msg_data:
#                 if isinstance(response_part, tuple):
#                     msg = email.message_from_bytes(response_part[1])
#                     fetched_emails.append({
#                         'subject': decode_header_str(msg.get("Subject")),
#                         'sender': decode_header_str(msg.get("From")),
#                         'received_at': msg.get("Date"),
#                         'content': extract_email_body(msg)
#                     })
#     except Exception as e:
#         logging.error(f"IMAP 拉取邮件出现异常: {e}")
#     finally:
#         if mail:
#             try:
#                 mail.close()
#                 mail.logout()
#             except Exception:
#                 pass
#     return fetched_emails

from email.utils import parsedate_to_datetime  # 👈 导入标准时间解析工具

def fetch_unread_emails(
        imap_server: str,
        user_email: str,
        auth_code: str,
        port: int = 993,
        mark_as_read: bool = True,
        limit: Optional[int] = 2
) -> List[Dict[str, Any]]:
    """从 IMAP 服务器获取未读邮件"""
    fetched_emails = []
    mail = None
    try:
        mail = imaplib.IMAP4_SSL(imap_server, port)
        mail.login(user_email, auth_code)

        # 针对 163 邮箱的识别标识
        try:
            imaplib.Commands['ID'] = ('AUTH')
            args = ("name", "PythonApp", "version", "1.0.0")
            mail._simple_command('ID', '("' + '" "'.join(args) + '")')
        except Exception:
            pass

        # 选择收件箱
        status, data = mail.select("INBOX")
        if status != 'OK':
            logging.error(f"❌ 打开收件箱失败，服务器返回: {data}")
            return []

        # 搜索未读邮件
        status, messages = mail.search(None, 'UNSEEN')
        if status != 'OK' or not messages[0]:
            logging.info("未发现未读邮件。")
            return []

        # 取最新收到的 limit 封邮件
        email_ids = messages[0].split()
        if limit and limit > 0:
            email_ids = email_ids[-limit:]

        logging.info(f"检索到未读邮件，准备解析 {len(email_ids)} 封...")

        for e_id in email_ids:
            fetch_cmd = "(RFC822)" if mark_as_read else "(BODY.PEEK[])"
            res_status, msg_data = mail.fetch(e_id, fetch_cmd)
            if res_status != 'OK':
                continue

            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])

                    # 👈 提取原始时间并解析为 datetime 对象
                    raw_date = msg.get("Date")
                    parsed_date = None
                    if raw_date:
                        try:
                            parsed_date = parsedate_to_datetime(raw_date)
                        except Exception as dt_err:
                            logging.warning(f"解析邮件时间失败 [{raw_date}]: {dt_err}")
                            parsed_date = None  # 解析失败时留空，数据库会触发 NOW() 填充

                    fetched_emails.append({
                        'subject': decode_header_str(msg.get("Subject")),
                        'sender': decode_header_str(msg.get("From")),
                        'received_at': parsed_date,  # 传递 datetime 对象，数据库完美兼容
                        'content': extract_email_body(msg)
                    })
    except Exception as e:
        logging.error(f"IMAP 拉取邮件出现异常: {e}")
    finally:
        if mail:
            try:
                mail.close()
            except Exception:
                pass
            try:
                mail.logout()
            except Exception:
                pass
    return fetched_emails
# ==============================================================================
# 第三部分：SMTP 邮件发送服务
# ==============================================================================
def send_email(
        smtp_server: str,
        sender_email: str,
        auth_code: str,
        recipient: str,
        subject: str,
        content: str,
        is_html: bool = False,
        port: int = 465,
        use_tls: bool = False
) -> bool:
    """通过 SMTP 发送邮件"""
    content_type = "html" if is_html else "plain"
    msg = MIMEText(content, content_type, "utf-8")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = Header(sender_email, "utf-8")
    msg["To"] = Header(recipient, "utf-8")

    try:
        if use_tls:
            with smtplib.SMTP(smtp_server, port, timeout=10) as server:
                server.starttls()
                server.login(sender_email, auth_code)
                server.sendmail(sender_email, [recipient], msg.as_string())
        else:
            with smtplib.SMTP_SSL(smtp_server, port, timeout=10) as server:
                server.login(sender_email, auth_code)
                server.sendmail(sender_email, [recipient], msg.as_string())
        logging.info(f"✅ 邮件成功发送至: {recipient}")
        return True
    except smtplib.SMTPAuthenticationError:
        logging.error("❌ SMTP 认证失败：请检查账号及授权码。")
    except Exception as e:
        logging.error(f"❌ 发送邮件异常: {e}")
    return False


# ==============================================================================
# 第四部分：主流程控制
# ==============================================================================
# def main():
#     # 1. 确保数据库与数据表准备就绪
#     init_db()
#
#     # 2. 从 IMAP 接收未读邮件
#     logging.info("================ 开始拉取未读邮件 ================")
#     emails = fetch_unread_emails(
#         imap_server=EMAIL_CONFIG["IMAP_SERVER"],
#         user_email=EMAIL_CONFIG["USER_EMAIL"],
#         auth_code=EMAIL_CONFIG["AUTH_CODE"]
#     )
#
#     # 3. 入库并触发响应
#     for mail_item in emails:
#         mail_id = store_email(mail_item, category="未分类")
#         if mail_id:
#             logging.info(f"📩 邮件已保存至数据库 [ID: {mail_id}] 主题: {mail_item['subject']}")
#
#             # (可选) 发送系统自动确认邮件
#             send_email(
#                 smtp_server=EMAIL_CONFIG["SMTP_SERVER"],
#                 sender_email=EMAIL_CONFIG["USER_EMAIL"],
#                 auth_code=EMAIL_CONFIG["AUTH_CODE"],
#                 recipient=mail_item['sender'],
#                 subject="[自动回复] 邮件已被系统成功解析与归档",
#                 content="<p>您好！您的来信已被系统接收并存入数据库，后将进行智能分类处理。</p>",
#                 is_html=True
#             )
#
#     logging.info("================ 任务处理完毕 ================")

def main():
    # 1. 确保数据库与数据表准备就绪
    init_db()

    # 2. 从 IMAP 接收未读邮件（限制只拉取 2 封）
    logging.info("================ 开始拉取最新 2 封未读邮件 ================")
    emails = fetch_unread_emails(
        imap_server=EMAIL_CONFIG["IMAP_SERVER"],
        user_email=EMAIL_CONFIG["USER_EMAIL"],
        auth_code=EMAIL_CONFIG["AUTH_CODE"],
        limit=2  # 👈 显式控制只读取 2 封未读邮件
    )

    # 3. 入库并触发响应
    for mail_item in emails:
        mail_id = store_email(mail_item, category="未分类")
        if mail_id:
            logging.info(f"📩 邮件已保存至数据库 [ID: {mail_id}] 主题: {mail_item['subject']}")

    logging.info("================ 任务处理完毕 ================")

if __name__ == "__main__":
    main()
