import psycopg2
import pandas as pd

# 1. 创建 PostgreSQL 数据库连接（请根据你的实际配置修改参数）
conn = psycopg2.connect(
    dbname="user_behavior",      # 数据库名称
    user="postgres",      # 数据库用户名
    password="******",  # 数据库密码
    host="localhost",          # 数据库主机，如 'localhost' 或 IP 地址
    port="5432"                # PostgreSQL 默认端口 5432
)
cursor = conn.cursor()

# 2. 创建用户行为数据表
# PostgreSQL 中自增主键使用 SERIAL，当前时间默认值使用 CURRENT_TIMESTAMP
cursor.execute('''
    CREATE TABLE IF NOT EXISTS behavior (
        id SERIAL PRIMARY KEY,
        user_id VARCHAR(50),
        word_usage TEXT,
        sentence_structure TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
''')
conn.commit()  # 创建表后提交事务

# 3. 存储用户行为数据函数
def store_user_behavior(user_id, word_usage, sentence_structure):
    # 注意：psycopg2 使用 %s 作为参数占位符，而不是 ?
    cursor.execute('''
        INSERT INTO behavior (user_id, word_usage, sentence_structure)
        VALUES (%s, %s, %s)
    ''', (user_id, word_usage, sentence_structure))
    conn.commit()  # 插入数据后提交事务

# 示例：存储用户的行为数据
store_user_behavior('user123', '感谢, 很高兴', '我非常期待...')

# 4. 关闭游标和数据库连接
cursor.close()
conn.close()
