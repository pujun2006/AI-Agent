import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# 模拟用户行为数据集
data = {
    'user_id': [1, 2, 3, 4, 5],
    'item_id': [101, 102, 103, 104, 105],
    'clicks': [5, 2, 3, 0, 1],  # 用户点击次数
    'purchases': [1, 0, 1, 0, 0],  # 是否购买 (1: 购买, 0: 未购买)
    'rating': [4.0, 3.5, 4.5, None, 2.0],  # 用户评分 (有些值缺失)
    'category': ['electronics', 'books', 'electronics', 'clothing', 'books']
}

# 将数据集转换为 DataFrame
df = pd.DataFrame(data)

# Step 1: 缺失值处理 - 使用平均值填充缺失评分（修正 inplace）
df['rating'] = df['rating'].fillna(df['rating'].mean())

# Step 2: One-Hot 编码 - 将类别特征转换为数值特征
encoder = OneHotEncoder(sparse_output=False)  # 设置 sparse_output=False 可直接输出 ndarray
category_encoded = encoder.fit_transform(df[['category']])

# 将编码后的类别特征加入原始 DataFrame
encoded_df = pd.DataFrame(category_encoded, columns=encoder.get_feature_names_out(['category']))
df = pd.concat([df, encoded_df], axis=1).drop('category', axis=1)

# Step 3: 特征标准化 - 对数值特征进行标准化处理
scaler = StandardScaler()
df[['clicks', 'rating']] = scaler.fit_transform(df[['clicks', 'rating']])

print("处理后的特征数据：\n", df)

# Step 4: 标签生成 - 基于用户的购买行为构建标签
df['label'] = df['purchases']  # 将购买行为作为标签
df = df.drop('purchases', axis=1)

# Step 5: 构建训练集和测试集
X = df.drop(['user_id', 'item_id', 'label'], axis=1)  # 输入特征
y = df['label']  # 输出标签

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n训练集输入特征：\n", X_train)
print("\n训练集标签：\n", y_train)
print("\n测试集输入特征：\n", X_test)
print("\n测试集标签：\n", y_test)
