import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 【关键设置】解决中文乱码
# Matplotlib 默认不支持中文，直接画图会显示方框。
# 这行代码指定使用 'SimHei' (黑体) 来渲染中文字符。
plt.rcParams['font.sans-serif'] = ['SimHei']

# 【额外提示】
# 读取 Excel 文件需要 openpyxl 引擎支持。
# 如果运行报错 "Missing optional dependency 'openpyxl'"，
# 请在终端执行：pip install openpyxl


# 1. 获取当前脚本所在的绝对目录
# __file__ 代表当前文件的路径，abspath 转为绝对路径，dirname 获取文件夹路径
script_dir = os.path.dirname(os.path.abspath(__file__))

# 2. 拼接数据文件的路径
# 假设数据文件位于上一级目录的 Data 文件夹下：../Data/sales_test.xlsx
data_path = os.path.join(script_dir, "../Data/sales_test.xlsx")

# 3. 读取 Excel 数据
# index_col='USERID'：这是一个关键参数。
# 它直接将 'USERID' 列设为 DataFrame 的索引（Index）。
# 这样做的好处是，后续我们可以直接按用户 ID 进行分组操作，无需额外指定列名。
df = pd.read_excel(data_path, index_col='USERID')

# 4. 初步检查数据
# print(f"原始数据形状 (行, 列): {df.shape}")
# print(df.head()) # 实际开发中建议取消注释，查看前 5 行数据长什么样


# dropna(how='all')：只有当一行中【所有】列都为空时，才删除该行。
# 区别：
# how='any'：只要有一个数据缺失就删除（太暴力，可能误删有效数据）。
# how='all'：整行都没数据才删（比较安全，仅去除无效空行）。
sale_data = df.dropna(how='all')

# print(f"清洗后数据形状: {sale_data.shape}")
# print(f"列名信息: {sale_data.columns}")


# groupby(sale_data.index)：按用户 ID（索引）进行分组
# 因为我们在读取时设了 index_col='USERID'（第29行），所以这里直接按索引分组即可

# 1. 计算 R (Recency)：找到每个用户最近一次购买时间
# 对 'ORDERDATE' 列取最大值 (max)。
# 注意：日期越大，代表时间越新（例如 2023-01-01 比 2022-01-01 大，也更近）。
R_data = sale_data.groupby(sale_data.index)['ORDERDATE'].max()

# 2. 计算 F (Frequency)：统计每个用户下了多少单
# 对 'ORDERID' 列进行计数 (count)
F_data = sale_data.groupby(sale_data.index)['ORDERID'].count()

# 3. 计算 M (Monetary)：统计每个用户花了多少钱
# 对 'AMOUNTINFO' 列进行求和 (sum)
M_data = sale_data.groupby(sale_data.index)['AMOUNTINFO'].sum()

# print("=== 原始指标计算完成 ===")
# print(R_data.head()) # 查看前几个用户的最近购买时间


# 1. F 和 M 的打分：直接分为 5 等份，分数 1-5
# labels=[1, 2, 3, 4, 5] 表示：
# 数值最小的区间给 1 分，数值最大的区间给 5 分。
# 对于 F 和 M，数值越大越好，所以逻辑是匹配的。
F_score = pd.cut(F_data, 5, labels=[1, 2, 3, 4, 5])
M_score = pd.cut(M_data, 5, labels=[1, 2, 3, 4, 5])

# 2. R 的特殊处理 (关键逻辑修正)
# R 代表“最近一次时间”，业务逻辑是：时间越近（天数差越小），分数应该越高。
# 但 pd.cut 默认是按数值从小到大分箱的。
# 如果我们计算的是“距离基准日的天数”(R_days)：
#   - 天数小 (刚买过) -> 落入第 1 个箱子
#   - 天数大 (很久没买) -> 落入第 5 个箱子
# 如果直接用 labels=[1, 2, 3, 4, 5]，会导致“很久没买”的人得 5 分，“刚买过”的人得 1 分，这与业务逻辑相反！

# 设定一个基准时间（通常是数据集中最新的日期或当前日期）
base_date = pd.to_datetime("2022-05-14")

# 计算相差天数
R_days = (R_data - base_date).dt.days

# 【修正方案】：
# 为了让“天数小”的人得“高分”，我们需要将标签顺序倒过来：
# 第 1 个箱子 (天数最少) -> 给 5 分
# 第 5 个箱子 (天数最多) -> 给 1 分
R_score = pd.cut(R_days, 5, labels=[5, 4, 3, 2, 1])

# print("=== 打分完成 ===")


# 1. 准备数据列表
rfm_list = [R_score, F_score, M_score]
rfm_cols = ['r_score', 'f_score', 'm_score']

# 2. 转换与合并
# np.array(rfm_list) 会创建一个 (3, 用户数) 的数组
# .transpose() 将其转置为 (用户数, 3)，符合 DataFrame 的行列表结构
# 最后放入 DataFrame，指定列名和索引 (保持用户 ID 不变)
rfm_df = pd.DataFrame(
    np.array(rfm_list).transpose(),
    dtype=np.int32,
    columns=rfm_cols,
    index=R_data.index
)

# 3. 加权得分
# 业务场景模拟：
# 老板认为“消费金额 (M)"最重要，权重给 60%；
# “最近购买时间 (R)"和“频率 (F)"各占 20%。
# 权重可以根据实际业务目标调整（如拉新期可能更看重 F）。
weights = {'r': 0.2, 'f': 0.2, 'm': 0.6}

rfm_df['rfm_w_score'] = (
    rfm_df['r_score'] * weights['r'] +
    rfm_df['f_score'] * weights['f'] +
    rfm_df['m_score'] * weights['m']
)

print("=== 加权得分表 (前 5 行) ===")
print(rfm_df.head())


# 1. 用户分层规则
# bins=[0, 2, 3, 5] 表示：
# (0, 2] 分 -> '低价值'
# (2, 3] 分 -> '中价值'
# (3, 5] 分 -> '高价值'
bins = [0, 2, 3, 5]
labels = ['低价值', '中价值', '高价值']

# 应用分层
rfm_df['客户分类'] = pd.cut(rfm_df['rfm_w_score'], bins=bins, labels=labels)

# 2. 可视化展示
plt.figure(figsize=(8, 6)) # 设置画布大小，单位英寸

# 统计各等级人数
# value_counts() 默认按数量降序排列
counts = rfm_df['客户分类'].value_counts()

# 为了图表顺序符合逻辑（低->中->高），我们手动重排索引
# fill_value=0 防止某个类别没人导致报错
counts = counts.reindex(['低价值', '中价值', '高价值'], fill_value=0)

# 绘制柱状图
counts.plot(
    kind='bar',
    color=['#FF6B6B', '#4ECDC4', '#FFE66D'], # 自定义颜色：红、绿、黄
    edgecolor='black', # 柱子边框黑色
    width=0.6
)

plt.title('RFM 客户价值分群统计', fontsize=16, pad=20)
plt.xlabel('会员等级', fontsize=12)
plt.ylabel('会员数量 (人)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7) # 只显示 Y 轴虚线网格

# 【进阶技巧】在柱子上方显示具体数值
for i, v in enumerate(counts):
    plt.text(i, v + 0.1, str(int(v)), ha='center', fontsize=12, fontweight='bold')

plt.tight_layout() # 自动调整布局，防止标签被截断
plt.show()

# 3. 保存结果到本地
# encoding='utf-8-sig' 是关键，它能防止 Excel 打开 CSV 时中文乱码
output_path = os.path.join(script_dir, "../Data/rfm_score_result.csv")
rfm_df.to_csv(output_path, encoding='utf-8-sig')
print(f"分析结果已保存至: {output_path}")