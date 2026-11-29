import os
import re
from urllib.parse import quote_plus
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from langchain_community.utilities import SQLDatabase
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. 加载环境变量
load_dotenv()


# ------------------------------------------------------------------
# Step 0: 自动创建业务数据库与示例表（幂等）
# ------------------------------------------------------------------
def init_business_database(db_type: str, schema: str | None = None) -> None:
    """若业务数据库不存在则自动创建，并初始化对应的示例表与测试数据"""
    dialect = db_type.lower().strip()

    if dialect == "mysql":
        host = os.getenv("MYSQL_HOST", "127.0.0.1")
        port = os.getenv("MYSQL_PORT", "3306")
        user = quote_plus(os.getenv("MYSQL_USER", ""))
        password = quote_plus(os.getenv("MYSQL_PASSWORD", ""))
        db_name = os.getenv("MYSQL_DB", "").strip()
        if not db_name:
            raise ValueError("未配置 MYSQL_DB，无法创建业务数据库")

        # 1) 不指定库名连接，创建业务库
        server_uri = f"mysql+pymysql://{user}:{password}@{host}:{port}/?charset=utf8mb4"
        server_engine = create_engine(server_uri)
        with server_engine.begin() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
        server_engine.dispose()

        # 2) 连入业务库建表并插入样例数据
        db_uri = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}?charset=utf8mb4"
        db_engine = create_engine(db_uri)
        with db_engine.begin() as conn:
            conn.execute(
                text("""
                CREATE TABLE IF NOT EXISTS orders (
                    id INT PRIMARY KEY AUTO_INCREMENT,
                    created_at DATETIME NOT NULL,
                    total_amount DECIMAL(10, 2) NOT NULL
                )
                """)
            )
            conn.execute(
                text("""
                CREATE TABLE IF NOT EXISTS order_items (
                    id INT PRIMARY KEY AUTO_INCREMENT,
                    order_id INT NOT NULL,
                    product_name VARCHAR(100) NOT NULL,
                    amount DECIMAL(10, 2) NOT NULL,
                    CONSTRAINT fk_order_items_order FOREIGN KEY (order_id) REFERENCES orders(id)
                )
                """)
            )
            count = conn.execute(text("SELECT COUNT(*) FROM order_items")).scalar()
            if count == 0:
                conn.execute(
                    text("""
                    INSERT INTO orders (id, created_at, total_amount) VALUES
                    (1, NOW() - INTERVAL 1 DAY, 500.00),
                    (2, NOW() - INTERVAL 2 DAY, 300.00)
                    """)
                )
                conn.execute(
                    text("""
                    INSERT INTO order_items (order_id, product_name, amount) VALUES
                    (1, '商品A', 300.00),
                    (1, '商品B', 200.00),
                    (2, '商品C', 300.00)
                    """)
                )
        db_engine.dispose()
        return

    if dialect in ("postgresql", "postgres", "pg"):
        host = os.getenv("PG_HOST", "127.0.0.1")
        port = os.getenv("PG_PORT", "5432")
        user = quote_plus(os.getenv("PG_USER", ""))
        password = quote_plus(os.getenv("PG_PASSWORD", ""))
        db_name = os.getenv("PG_DB", "").strip()
        target_schema = schema or "public"
        if not db_name:
            raise ValueError("未配置 PG_DB，无法创建业务数据库")

        # 1) PostgreSQL 创建数据库需连接到默认 postgres 库并开启 autocommit
        admin_uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/postgres"
        admin_engine = create_engine(admin_uri, isolation_level="AUTOCOMMIT")
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :dbname"),
                {"dbname": db_name},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
        admin_engine.dispose()

        # 2) 连入业务库建表并插入样例数据
        db_uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"
        db_engine = create_engine(db_uri)
        with db_engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{target_schema}"'))
            conn.execute(
                text(f"""
                CREATE TABLE IF NOT EXISTS "{target_schema}".loan_applications (
                    id SERIAL PRIMARY KEY,
                    channel VARCHAR(50) NOT NULL,
                    created_at TIMESTAMP NOT NULL
                )
                """)
            )
            conn.execute(
                text(f"""
                CREATE TABLE IF NOT EXISTS "{target_schema}".repayment_records (
                    id SERIAL PRIMARY KEY,
                    application_id INT NOT NULL REFERENCES "{target_schema}".loan_applications(id),
                    paid_amount NUMERIC(12, 2) NOT NULL,
                    paid_at TIMESTAMP NOT NULL
                )
                """)
            )
            count = conn.execute(
                text(f'SELECT COUNT(*) FROM "{target_schema}".loan_applications')
            ).scalar()
            if count == 0:
                conn.execute(
                    text(f"""
                    INSERT INTO "{target_schema}".loan_applications (id, channel, created_at) VALUES
                    (1, 'App', date_trunc('month', CURRENT_DATE) + INTERVAL '1 day'),
                    (2, 'App', date_trunc('month', CURRENT_DATE) + INTERVAL '2 days'),
                    (3, 'WeChat', date_trunc('month', CURRENT_DATE) + INTERVAL '3 days')
                    """)
                )
                conn.execute(
                    text(f"""
                    INSERT INTO "{target_schema}".repayment_records (application_id, paid_amount, paid_at) VALUES
                    (1, 1000.00, CURRENT_DATE)
                    """)
                )
        db_engine.dispose()
        return

    raise ValueError(f"不支持的数据库类型: {db_type}")


# ------------------------------------------------------------------
# Step 1: 统一构建 MySQL / PostgreSQL 连接封装
# ------------------------------------------------------------------
def build_sql_database(
    db_type: str,
    include_tables: list[str] | None = None,
    schema: str | None = None,
    sample_rows: int = 2,
) -> SQLDatabase:
    """根据 db_type ('mysql' 或 'postgresql') 构建 SQLDatabase 实例"""
    dialect = db_type.lower().strip()

    if dialect == "mysql":
        host = os.getenv("MYSQL_HOST", "127.0.0.1")
        port = os.getenv("MYSQL_PORT", "3306")
        user = quote_plus(os.getenv("MYSQL_USER", ""))
        password = quote_plus(os.getenv("MYSQL_PASSWORD", ""))
        db_name = os.getenv("MYSQL_DB", "")
        uri = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}?charset=utf8mb4"
        return SQLDatabase.from_uri(
            uri,
            include_tables=include_tables,
            sample_rows_in_table_info=sample_rows,
        )

    if dialect in ("postgresql", "postgres", "pg"):
        host = os.getenv("PG_HOST", "127.0.0.1")
        port = os.getenv("PG_PORT", "5432")
        user = quote_plus(os.getenv("PG_USER", ""))
        password = quote_plus(os.getenv("PG_PASSWORD", ""))
        db_name = os.getenv("PG_DB", "")
        uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"
        return SQLDatabase.from_uri(
            uri,
            schema=schema or "public",
            include_tables=include_tables,
            sample_rows_in_table_info=sample_rows,
        )

    raise ValueError(f"不支持的数据库类型: {db_type}")


# ------------------------------------------------------------------
# Step 2: 提取并校验只读 SQL
# ------------------------------------------------------------------
def extract_safe_sql(text: str) -> str:
    """清理 Markdown 代码块标记，并拦截非只读查询语句"""
    cleaned = re.sub(r"```sql|```", "", text, flags=re.IGNORECASE).strip()
    sql = cleaned.split(";")[0].strip()
    if not re.match(r"^(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        raise ValueError(f"仅允许执行只读 SELECT/WITH 查询，已拦截语句: {sql}")
    return sql


# ------------------------------------------------------------------
# Step 3: 构建通用 Text-to-SQL 与结果总结 LCEL 链
# ------------------------------------------------------------------
def create_db_qa_chain(db: SQLDatabase, dialect_label: str):
    llm = ChatTongyi(
        model=os.getenv("LLM_MODEL_ID", "qwen-max"),
        dashscope_api_key=os.getenv("LLM_API_KEY"),
        temperature=0.0,
    )

    sql_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "你是一个 {dialect_label} 数据分析助手。根据给定的表结构与样例数据，为用户问题编写一条安全的只读查询语句。\n"
         "要求：\n"
         "1. 仅生成只读 SELECT 或 CTE（WITH ... SELECT）语句，严禁包含 INSERT/UPDATE/DELETE/DROP/ALTER。\n"
         "2. 严格使用表结构中存在的表名与列名，符合 {dialect_label} 语法规范，必要时添加 LIMIT 50。\n"
         "3. 仅输出纯 SQL 语句本身，不要输出解释或 Markdown 代码块。\n\n"
         "表结构信息：\n{table_info}"),
        ("human", "{question}")
    ])

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "根据用户问题、执行的 SQL 语句与 {dialect_label} 查询结果，用简洁清晰的中文给出最终回答。"),
        ("human", "用户问题：{question}\n执行 SQL：{sql}\n查询结果：{result}")
    ])

    table_info = db.get_table_info()

    generate_sql_chain = (
        RunnablePassthrough.assign(
            table_info=lambda _: table_info,
            dialect_label=lambda _: dialect_label,
        )
        | sql_prompt
        | llm
        | StrOutputParser()
    )

    full_chain = (
        RunnablePassthrough.assign(raw_sql=generate_sql_chain)
        | RunnablePassthrough.assign(sql=lambda x: extract_safe_sql(x["raw_sql"]))
        | RunnablePassthrough.assign(result=lambda x: db.run(x["sql"]))
        | RunnablePassthrough.assign(dialect_label=lambda _: dialect_label)
        | answer_prompt
        | llm
        | StrOutputParser()
    )
    return full_chain


def run_db_query(
    db_type: str,
    question: str,
    include_tables: list[str] | None = None,
    schema: str | None = None,
    auto_init: bool = True,
) -> str:
    dialect = db_type.lower().strip()
    dialect_label = "MySQL" if dialect == "mysql" else "PostgreSQL"

    if auto_init:
        init_business_database(db_type=dialect, schema=schema)

    db = build_sql_database(
        db_type=dialect,
        include_tables=include_tables,
        schema=schema,
        sample_rows=2,
    )
    qa_chain = create_db_qa_chain(db=db, dialect_label=dialect_label)
    return qa_chain.invoke({"question": question})


# ------------------------------------------------------------------
# Step 4: 多数据源联合调用示例
# ------------------------------------------------------------------
if __name__ == "__main__":
    tasks = [
        {
            "db_type": "mysql",
            "include_tables": ["orders", "order_items"],
            "schema": None,
            "question": "最近 7 天成交金额最高的 3 个商品是什么？",
        },
        {
            "db_type": "postgresql",
            "include_tables": ["loan_applications", "repayment_records"],
            "schema": "public",
            "question": "本月各渠道的贷款申请总数分别是多少？",
        },
    ]

    for task in tasks:
        print(f"\n================ [{task['db_type'].upper()}] ================")
        print(f"❓ 问题: {task['question']}")
        try:
            answer = run_db_query(
                db_type=task["db_type"],
                question=task["question"],
                include_tables=task["include_tables"],
                schema=task["schema"],
                auto_init=True,
            )
            print(f"🤖 回答:\n{answer}")
        except Exception as e:
            print(f"❌ 查询失败: {e}")