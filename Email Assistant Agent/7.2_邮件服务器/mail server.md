mail server.py代码实现了一个融合 **PostgreSQL 持久化**、**IMAP 未读邮件拉取与解析** 以及 **SMTP 邮件发送** 的邮件助手原型系统。它新增了真实邮件协议交互和邮件头/正文解析能力。

下面按模块说明其实现细节，并重点指出当前代码中存在的**关键缺陷与风险**。

---

### 一、 核心模块解析

#### 1. 配置与数据库层（第一部分）

* **配置结构**：包含 `DB_CONFIG`（PostgreSQL 连接参数）和 `EMAIL_CONFIG`（IMAP/SMTP 服务器、邮箱账号、授权码）。
* **连接池与表结构**：使用 `SimpleConnectionPool`（单线程/简单场景）和 `get_db_connection()` 上下文管理器管理连接；`init_db()` 负责创建 `emails` 表及 `category`、`received_at` 索引；`store_email()` 将解析后的邮件写入数据库，默认分类为 `"未分类"`。

#### 2. IMAP 邮件收取与解析（第二部分）

* **`decode_header_str`**：处理 RFC 编码的邮件头（如主题、发件人中的中文或 Base64/Quoted-Printable 编码），解码失败时使用 `errors='replace'` 兜底，避免乱码或异常中断。
* **`extract_email_body`**：兼容多部件（`multipart`）与单部件邮件，优先提取 `text/plain` 正文，若无纯文本则回退到 `text/html`，同时跳过附件（`attachment`）。
* **`fetch_unread_emails`**：
* 使用 `IMAP4_SSL` 连接 IMAP 服务器并登录。
* 注入了 `ID` 命令标识（针对 163 等国内邮箱的客户端识别要求）。
* 执行 `mail.select("INBOX")` 与 `mail.search(None, 'UNSEEN')` 检索未读邮件，并切片 `email_ids[-limit:]` 控制单次最多拉取的最新未读数量（默认 `limit=2`）。
* 通过 `parsedate_to_datetime` 将邮件头中的 `Date` 字符串解析为 Python `datetime` 对象，便于存入 `TIMESTAMP WITH TIME ZONE` 字段；解析失败则置为 `None`，由数据库 `COALESCE(%s, NOW())` 填充。
* 根据 `mark_as_read` 决定使用 `(RFC822)`（拉取并标记已读）还是 `(BODY.PEEK[])`（仅拉取不改已读状态）。



#### 3. SMTP 邮件发送（第三部分）

* **`send_email`**：支持纯文本与 HTML 正文，支持 SSL（`SMTP_SSL`，默认端口 `465`）与 `STARTTLS`（`use_tls=True`），并对 `Subject`、`From`、`To` 做了 UTF-8 `Header` 编码，捕获认证失败与常规发送异常。

#### 4. 主流程控制（第四部分）

* `main()` 依次执行：`init_db()` -> 拉取最新最多 2 封未读邮件 -> 逐条存入 `emails` 表（当前版本注释掉了自动回复 `send_email` 调用）。

---

### 二、 关键问题与改进建议

1. **`extract_email_body` 存在 `payload` 可能为 `None` 的隐患**
* `part.get_payload(decode=True)` 或 `msg.get_payload(decode=True)` 在某些格式不规范的邮件中可能返回 `None`，直接调用 `payload.decode(...)` 会触发 `AttributeError`。建议先判断 `if payload is None: continue` 或返回 `""`。


2. **`get_db_connection()` 缺少异常回滚与连接状态检查**
* 发生 SQL 异常时未调用 `conn.rollback()`，可能导致同一连接在后续复用时处于事务中止状态（`InFailedSqlTransaction`）。建议补充 `rollback()` 和 `conn.closed` 检查。


3. **`send_email` 的 `From` 头与收件人格式细节**
* `msg["From"] = Header(sender_email, "utf-8")` 在部分严格校验发件人格式的 SMTP 服务器上可能被拒收或显示异常，通常建议使用标准邮箱地址格式（或 `"显示名 <email@domain.com>"`）；另外 `recipient` 若传入多个收件人列表，应确保 `sendmail` 接收的是字符串列表。


4. **敏感信息与幂等性问题**
* `DB_CONFIG` 和 `EMAIL_CONFIG` 中的密码/授权码建议通过环境变量注入，避免明文保存在代码库中。
* 重复运行且 `mark_as_read=False` 时，同一封邮件会被反复插入数据库，建议增加去重键（如邮件的 `Message-ID`）做幂等校验。
