import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
from jinja2 import Template

# --- 绘图与显示配置 ---
# 设置字体以支持中文显示，防止画图时出现方框乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
# 设置正常显示负号，避免坐标轴上的负号显示为方块
plt.rcParams['axes.unicode_minus'] = False

# --- 路径动态配置 ---
# 获取当前脚本所在的绝对路径目录
script_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接数据文件路径：假设 Data 文件夹位于当前脚本的上一级目录
# 这种写法保证了即使移动整个项目文件夹，代码依然能正常运行
data_path = os.path.join(script_dir , "../Data/rfm_sales_data.xlsx")

# --- 读取 Excel 数据 ---
# index_col='USERNAME': 直接将“用户姓名”列设为 DataFrame 的索引（Index）
# 这样做的好处是：后续在进行 groupby 分组聚合时，可以直接基于索引操作，代码更简洁高效
# 注意：在真实生产环境中，如果存在重名用户，务必使用唯一的 USERID 作为索引
df = pd.read_excel(data_path , index_col = 'USERNAME')

# --- 数据清洗 ---
# dropna(how='all'): 只有当一行中**所有**列的值都为空（NaN）时，才删除该行
# 这是一种保守的清洗策略。相比于删除任何含有空值的行，它能最大限度地保留有效数据
# 例如：某用户某次订单的金额缺失，但日期和订单号存在，这行数据依然有价值，不应被丢弃
sale_data = df.dropna(how = 'all')

# --- 结果反馈与统计 ---
# sale_data.index.nunique(): 统计索引（Index）中有多少个不重复的唯一值
# 在 RFM 模型的上下文中，因为索引是用户名，所以这代表去重后的有效用户总数
# len(sale_data): 统计 DataFrame 的总行数，即原始的订单记录总数
# print(f"数据加载完成，有效用户数：{sale_data.index.nunique()} , 订单记录数：{len(sale_data)}")

# 💡 深度解析：
# 为什么我们要关注 index.nunique()？
# 因为在原始数据中，一个用户（如“张三”）可能有多条订单记录，导致他在索引中出现多次。
# nunique() 会自动去重，告诉我们到底有多少个独立的“人”，这是计算“人均消费”、“复购率”等指标的分母。


# --- 1. 日期格式化 ---
# errors='coerce': 遇到无法解析的日期（如脏数据），强制转为 NaT (Not a Time)，避免程序报错中断
sale_data['ORDERDATE'] = pd.to_datetime(sale_data['ORDERDATE'], errors='coerce')

# 简单检查：如果有转换失败的，会在这里提示
if sale_data['ORDERDATE'].isna().any():
    lost_count = sale_data['ORDERDATE'].isna().sum()
    print(f"⚠️ 警告：有 {lost_count} 条记录的日期格式错误，已设为空值，将在计算 R 值时自动排除。")

# --- 2. 计算 RFM 原始值 ---
# R (Recency): 每个用户最近一次购买的时间 (最大值)
R_data = sale_data.groupby(sale_data.index)['ORDERDATE'].max()

# F (Frequency): 每个用户的购买次数 (计数)
F_data = sale_data.groupby(sale_data.index)['ORDERID'].count()

# M (Monetary): 每个用户的消费总金额 (求和)
M_data = sale_data.groupby(sale_data.index)['AMOUNTINFO'].sum()

# --- 3. 计算 R 值 (天数差) ---
# 选取数据集中最新的日期作为“基准日期” (也可以用 datetime.now())
base_date = R_data.max()
# 时间相减得到 Timedelta 对象，提取 .days 属性得到整数天数
R_days = (base_date - R_data).dt.days

# print(f"📅 分析基准日期：{base_date.strftime('%Y-%m-%d')}")
# print("✅ 原始 RFM 指标计算完毕。")
# print(R_days.head()) # 预览前 5 个用户的 R 值


# --- 动态打分逻辑 ---
# rank(method='first'): 当数值相同时，按出现顺序排名，避免 qcut 因大量重复值报错
# q=5: 切成 5 份 (20%, 40%, 60%, 80%, 100%)
# labels: 指定对应的分数标签
# duplicates='drop': 如果数据量太少导致切分点重合，自动丢弃重复的标签，防止报错

# F 和 M：数值越大越好，所以标签从 1 到 5
F_score = pd.qcut(F_data.rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
M_score = pd.qcut(M_data.rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')

# R：天数越小越好（越近越好），所以标签反过来，从 5 到 1
R_score = pd.qcut(R_days.rank(method='first'), q=5, labels=[5, 4, 3, 2, 1], duplicates='drop')

# --- 整合结果 ---
rfm_df = pd.DataFrame({
    'r_score': R_score.astype(int), # 转为整数类型，方便计算
    'f_score': F_score.astype(int),
    'm_score': M_score.astype(int),
    'R_days': R_days,       # 保留原始天数供参考
    'F_count': F_data,      # 保留原始次数供参考
    'M_sum': M_data         # 保留原始金额供参考
}, index=R_data.index)

# 计算加权总分
# 这里假设公司更看重消费金额 (M)，权重 60%；近期度 (R) 和频次 (F) 各 20%
# 权重可根据业务阶段调整：拉新期调高 R，促活期调高 F，盈利期调高 M
rfm_df['total_score'] = rfm_df['r_score']*0.2 + rfm_df['f_score']*0.2 + rfm_df['m_score']*0.6

# 按总分降序排列，查看头部用户
# print("\n🏆 动态打分完成 - 综合价值最高的前 5 位用户：")
# print(rfm_df.sort_values('total_score', ascending=False).head())


def get_customer_segment(row):
    """
    根据 R/F/M 得分，判断用户类型并给出营销建议。
    输入：一行数据 (Series)
    输出：(用户类型名称，营销策略建议)
    """
    r, f, m = row['r_score'], row['f_score'], row['m_score']

    # 定义高低等级 (3 分及以上视为“高”)
    r_lvl = '高' if r >= 3 else '低'
    f_lvl = '高' if f >= 3 else '低'
    m_lvl = '高' if m >= 3 else '低'

    # --- 8 种组合逻辑判定 ---
    if r_lvl == '高' and f_lvl == '高' and m_lvl == '高':
        return "重要价值客户", "维持 VIP 待遇，提供专属客服，优先推荐新品，防止流失。"

    elif r_lvl == '低' and f_lvl == '高' and m_lvl == '高':
        return "重要挽留客户", "高危流失！曾经的土豪很久没来了。立即发送大额召回券，安排电话回访。"

    elif r_lvl == '高' and f_lvl == '低' and m_lvl == '高':
        return "重要发展客户", "新的大额客户。引导办理会员，通过满减活动增加复购频次，建立信任。"

    elif r_lvl == '高' and f_lvl == '高' and m_lvl == '低':
        return "一般价值客户", "高频低价（可能是羊毛党）。尝试交叉销售高毛利产品，提升客单价。"

    elif r_lvl == '低' and f_lvl == '低' and m_lvl == '高':
        return "重要唤醒客户", "曾经买过大单但沉睡已久。调查未回购原因，推送强力促销激活。"

    elif r_lvl == '低' and f_lvl == '高' and m_lvl == '低':
        return "一般挽留客户", "以前常买便宜货，现在不来了。发送小额无门槛券试探意向。"

    elif r_lvl == '高' and f_lvl == '低' and m_lvl == '低':
        return "新客户/潜力客户", "刚买了一次便宜货。通过新人礼包引导第二次购买，培养习惯。"

    else: # 低 低 低
        return "低价值客户", "非核心目标群体。减少营销投入，仅在大型大促时群发通知。"

# --- 应用函数 ---
# axis=1: 按行应用函数
# result_type='expand': 将函数返回的元组 (类型，策略) 自动展开为两列
rfm_df[['客户类型', '营销策略']] = rfm_df.apply(get_customer_segment, axis=1, result_type='expand')

# --- 结果展示 ---
# print("\n📊 8 类人群分布统计：")
# print(rfm_df['客户类型'].value_counts())

# print("\n💡 完整用户分层表 (前 10 行):")
# 选取关键列展示，排版更清晰
display_cols = ['r_score', 'f_score', 'm_score', '客户类型', '营销策略']
# print(rfm_df.sort_values('total_score', ascending=False)[display_cols].head(10))


# --- 1. 定义反向映射函数 ---
def map_to_lifecycle(row):
    """
    根据 RFM 得分，推断用户最可能的“预设生命周期类型”。
    这是一个基于规则的启发式映射，用于验证 RFM 分层的业务含义。
    """
    r, f, m = row['r_score'], row['f_score'], row['m_score']

    # 判定高低
    r_high = r >= 3
    f_high = f >= 3
    m_high = m >= 3

    # --- 映射逻辑 ---
    # 1. 高价值活跃 (A): 必须是全高
    if r_high and f_high and m_high:
        return "高价值活跃 (A)"

    # 2. 流失老客 (C): 金额高 (M高)，但近期度低 (R低)。频次可高可低。
    elif (not r_high) and m_high:
        if f_high:
            return "流失老客 (C)-高频流失"
        else:
            return "流失老客 (C)-低频流失"

    # 3. 新客低值 (D): 近期度高 (R高)，频次低 (F低)，金额低 (M低)
    elif r_high and (not f_high) and (not m_high):
        return "新客低值 (D)"

    # 4. 沉睡客 (E): 近期度低 (R低)，金额低 (M低)。
    elif (not r_high) and (not m_high):
        if f_high:
            return "沉睡客 (E)-曾活跃"
        else:
            return "沉睡客 (E)-彻底沉睡"

    # 5. 一般活跃 (B): 其他情况，通常是 R高，但 M 或 F 有一项不高不低，或组合特殊
    # 这里主要捕捉 R高 F高 M低 (羊毛党/一般活跃)
    elif r_high and f_high and (not m_high):
        return "一般活跃 (B)"

    # 剩余的特殊情况归为“过渡期/混合态”
    else:
        return "其他/混合态"

# --- 2. 应用映射 ---
rfm_df['推断_生命周期'] = rfm_df.apply(map_to_lifecycle, axis=1)

# --- 3. 统计分布 ---
# print("\n🔄 【映射分析】RFM 分层对应的预设生命周期分布：")
lifecycle_dist = rfm_df['推断_生命周期'].value_counts()
# print(lifecycle_dist)

# --- 4. 交叉验证表 (RFM 类型 vs 推断生命周期) ---
# 查看每一个 RFM 分类下，主要对应哪种生命周期
cross_check = pd.crosstab(rfm_df['客户类型'], rfm_df['推断_生命周期'], margins=True)
# print("\n📋 【交叉验证】RFM 八大类与生命周期的对应关系表：")
# print(cross_check)

# --- 5. 关键洞察输出 ---
# print("\n💡 【业务洞察】：")
# 检查高价值活跃用户的纯度
a_users = rfm_df[rfm_df['推断_生命周期'] == "高价值活跃 (A)"]
# if not a_users.empty:
#     main_segment = a_users['客户类型'].mode()[0]
#     print(f"   1. [高价值活跃] 用户主要被识别为：{main_segment}。")
#     if main_segment == "重要价值客户":
#         print("      ✅ 结论：模型精准识别了核心资产，策略应聚焦于‘尊享服务’。")
#     else:
#         print("      ⚠️ 注意：部分高价值用户可能被细分到了其他类别，需检查打分权重。")

# 检查流失老客的识别
c_users = rfm_df[rfm_df['推断_生命周期'].str.contains("流失老客")]
# if not c_users.empty:
#     segments = c_users['客户类型'].unique()
#     print(f"   2. [流失老客] 用户主要分布在：{', '.join(segments)}。")
#     if any('挽留' in s or '唤醒' in s for s in segments):
#         print("      ✅ 结论：模型成功捕捉到了流失信号，应立即启动召回计划。")
#     else:
#         print("      ⚠️ 注意：部分流失用户可能被误判，需关注其 M 值是否真的较高。")

# 检查新客
d_users = rfm_df[rfm_df['推断_生命周期'] == "新客低值 (D)"]
# if not d_users.empty:
#     main_seg_d = d_users['客户类型'].mode()[0]
#     print(f"   3. [新客低值] 用户主要被识别为：{main_seg_d}。")
#     if "新客户" in main_seg_d or "潜力" in main_seg_d:
#         print("      ✅ 结论：新用户识别准确，策略应聚焦于‘首单复购’。")


# --- 1. 准备数据 ---
# 确保金额列为数值型，处理可能存在的空值 (填充为 0，避免影响求和)
sale_data['AMOUNTINFO'] = pd.to_numeric(sale_data['AMOUNTINFO'], errors='coerce').fillna(0)

# 将 RFM 分层结果合并回原始明细数据，方便按类别聚合
# 注意：我们需要通过索引 (USERNAME) 进行 merge
analysis_df = sale_data.merge(rfm_df[['客户类型']], left_on=sale_data.index, right_index=True, how='left')
# 重命名合并产生的列，保持整洁
analysis_df.rename(columns={'key_0': 'USERNAME'}, inplace=True) # 如果 merge 产生了多余列

# --- 2. 核心指标计算：各类别下的用户价值分布 ---
# 透视表：行=客户类型，列=商品类别，值=销售总金额
category_pivot = pd.pivot_table(
    analysis_df,
    values='AMOUNTINFO',
    index='客户类型',
    columns='CATEGORY',
    aggfunc='sum',
    fill_value=0 # 空值填 0
)

# print("📊 【交叉分析】不同客户类型在各品类的消费总额 (单位：元):")
# print(category_pivot)

# --- 3. 深度洞察：计算品类贡献度 ---
# 计算每一类客户中，各品类金额占该客户类型总金额的百分比
category_contribution = category_pivot.div(category_pivot.sum(axis=1), axis=0) * 100

# print("\n📈 【深度洞察】不同客户类型的品类消费偏好占比 (%):")
# # 格式化输出，保留两位小数
# print(category_contribution.round(2).to_string())

# --- 4. 自动化策略建议生成 ---
# print("\n💡 【智能建议】基于品类偏好的运营策略：")
for customer_type in category_contribution.index:
    # 找出该类用户贡献度最高的品类
    top_category = category_contribution.loc[customer_type].idxmax()
    top_ratio = category_contribution.loc[customer_type].max()

    # if customer_type == "重要价值客户":
    #     print(f"   - {customer_type}: 最偏爱 [{top_category}] (占比{top_ratio:.1f}%)。建议：在该品类推出【尊享限量版】或【新品优先购】，巩固忠诚度。")
    # elif customer_type == "重要挽留客户":
    #     print(f"   - {customer_type}: 曾经最偏爱 [{top_category}]。建议：推送该品类的【大额回归券】，唤醒记忆。")
    # elif customer_type == "一般价值客户":
    #     print(f"   - {customer_type}: 集中在 [{top_category}] 低消高频。建议：尝试将该品类的低价品与高毛利品类【捆绑销售】，提升客单价。")
    # else:
    #     print(f"   - {customer_type}: 主要关注 [{top_category}]。建议：针对该品类进行【精准促销】，测试转化效果。")


# --- 1. 支付方式频次统计 ---
pay_method_dist = analysis_df.groupby(['客户类型', 'PAY_METHOD']).size().unstack(fill_value=0)

# print("\n💳 【支付习惯】不同客户类型的支付方式分布 (订单数):")
# print(pay_method_dist)

# --- 2. 计算各类型用户的平均客单价 (ATV) by 支付方式 ---
atv_analysis = analysis_df.groupby(['客户类型', 'PAY_METHOD'])['AMOUNTINFO'].mean().unstack(fill_value=0)

# print("\n💰 【客单价洞察】不同支付方式下的平均客单价 (元):")
# print(atv_analysis.round(2))

# --- 3. 发现机会点 ---
# print("\n🔍 【机会发现】:")
# 寻找客单价最高的组合
max_atv_stack = atv_analysis.stack()
best_combo = max_atv_stack.idxmax()
best_value = max_atv_stack.max()

# print(f"   - 最高客单价组合：[{best_combo[0]}] 使用 [{best_combo[1]}] 支付，平均单笔消费 {best_value:.2f} 元。")
# print(f"   - 策略启示：鼓励其他类型用户绑定 [{best_combo[1]}] 支付，或在 [{best_combo[0]}] 群体中推广高客单价商品时，优先引导使用该支付方式。")


# import seaborn as sns

# # 设置绘图风格
# plt.figure(figsize=(12, 8))
# sns.set_style("whitegrid")

# # 绘制热力图
# # annot=True: 在格子中显示数值
# # fmt='.1f': 数值保留一位小数
# # cmap='YlGnBu': 颜色映射 (黄-绿-蓝)，颜色越深代表占比越高
# sns.heatmap(category_contribution, annot=True, fmt='.1f', cmap='YlGnBu', linewidths=.5)

# plt.title('不同客户类型的品类消费偏好热力图 (占比%)', fontsize=16, pad=20)
# plt.xlabel('商品类别', fontsize=12)
# plt.ylabel('客户类型', fontsize=12)
# plt.xticks(rotation=45) # 旋转 X 轴标签防止重叠
# plt.tight_layout()

# # 显示图表
# plt.show()


# ==========================================
# 🎨 第六阶段核心：HTML 报告生成引擎
# ==========================================

def generate_html_report(df, output_filename='RFM_Analysis_Report_2026.html'):
    """
    生成美观的交互式 HTML 报告
    整合了：KPI 看板、用户明细表、生命周期交叉验证表
    """

    # --- 1. 关键指标统计 (用于顶部看板) ---
    total_users = len(df)
    avg_score = df['total_score'].mean()
    high_value_count = len(df[df['客户类型'] == '重要价值客户'])
    # 统计包含"挽留"或"唤醒"的用户
    churn_risk_count = len(df[df['客户类型'].str.contains('挽留 | 唤醒', na=False)])

    # 构建顶部指标卡片 HTML
    kpi_html = f"""
    <div class="kpi-container">
        <div class="kpi-card">
            <h3>总用户数</h3>
            <div class="kpi-value">{total_users:,}</div>
            <div class="kpi-label">人</div>
        </div>
        <div class="kpi-card">
            <h3>平均 RFM 得分</h3>
            <div class="kpi-value">{avg_score:.1f}</div>
            <div class="kpi-label">分 (满分 9)</div>
        </div>
        <div class="kpi-card highlight">
            <h3>重要价值客户</h3>
            <div class="kpi-value">{high_value_count}</div>
            <div class="kpi-label">人 (核心资产)</div>
        </div>
        <div class="kpi-card warning">
            <h3>流失/挽留风险</h3>
            <div class="kpi-value">{churn_risk_count}</div>
            <div class="kpi-label">人 (需重点关注)</div>
        </div>
    </div>
    """

    # --- 2. 定义 CSS 样式 (内联，确保单文件便携) ---
    css_style = """
    <style>
        body { font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; background-color: #f4f7f6; color: #333; margin: 0; padding: 20px; }
        .container { max-width: 1400px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #2c3e50; margin-bottom: 10px; }
        h2 { color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; margin-top: 40px; font-size: 20px; }
        .subtitle { text-align: center; color: #7f8c8d; margin-bottom: 30px; font-size: 14px; }

        /* KPI Cards */
        .kpi-container { display: flex; justify-content: space-around; flex-wrap: wrap; gap: 20px; margin-bottom: 40px; }
        .kpi-card { background: linear-gradient(135deg, #ffffff 0%, #f9f9f9 100%); border: 1px solid #e0e0e0; border-radius: 10px; padding: 20px; min-width: 200px; text-align: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05); transition: transform 0.2s; flex: 1; }
        .kpi-card:hover { transform: translateY(-5px); box-shadow: 0 5px 15px rgba(0,0,0,0.1); }
        .kpi-card h3 { margin: 0; font-size: 16px; color: #7f8c8d; font-weight: normal; }
        .kpi-value { font-size: 32px; font-weight: bold; color: #2c3e50; margin: 10px 0; }
        .kpi-label { font-size: 12px; color: #95a5a6; }
        .kpi-card.highlight .kpi-value { color: #27ae60; }
        .kpi-card.warning .kpi-value { color: #e74c3c; }

        /* Tables */
        table { width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 13px; }
        th { background-color: #34495e; color: white; padding: 12px; text-align: left; position: sticky; top: 0; z-index: 10; }
        td { padding: 10px; border-bottom: 1px solid #ecf0f1; }
        tr:hover { background-color: #f1faff; }
        tr:nth-child(even) { background-color: #fafafa; }

        /* Specific Column Styling */
        .col-score { text-align: center; font-weight: bold; }
        .tag { padding: 4px 8px; border-radius: 4px; font-size: 12px; color: white; display: inline-block; min-width: 90px; text-align: center; font-weight: bold; }

        /* Tag Colors based on type */
        .tag-价值 { background-color: #27ae60; }
        .tag-挽留 { background-color: #e74c3c; }
        .tag-唤醒 { background-color: #e67e22; }
        .tag-发展 { background-color: #3498db; }
        .tag-潜力 { background-color: #9b59b6; }
        .tag-低价值 { background-color: #95a5a6; }
        .tag-一般 { background-color: #f39c12; }

        .footer { margin-top: 50px; text-align: center; font-size: 12px; color: #bdc3c7; border-top: 1px solid #eee; padding-top: 20px; }

        /* Responsive */
        @media (max-width: 768px) {
            .kpi-container { flex-direction: column; }
            table { display: block; overflow-x: auto; }
        }
    </style>
    """

    # --- 3. 辅助函数：给标签上色 ---
    def colorize_tag(type_name):
        if pd.isna(type_name): return '<span class="tag tag-低价值">未知</span>'
        if '价值' in type_name: return f'<span class="tag tag-价值">{type_name}</span>'
        if '挽留' in type_name: return f'<span class="tag tag-挽留">{type_name}</span>'
        if '唤醒' in type_name: return f'<span class="tag tag-唤醒">{type_name}</span>'
        if '发展' in type_name: return f'<span class="tag tag-发展">{type_name}</span>'
        if '潜力' in type_name or '新客户' in type_name: return f'<span class="tag tag-潜力">{type_name}</span>'
        if '一般' in type_name: return f'<span class="tag tag-一般">{type_name}</span>'
        return f'<span class="tag tag-低价值">{type_name}</span>'

    # 创建用于展示的副本
    df_display = df.copy()

    # 应用标签上色
    df_display['客户类型_标签'] = df_display['客户类型'].apply(colorize_tag)

    # 格式化数值列
    df_display['R_days'] = df_display['R_days'].apply(lambda x: f"{int(x)}" if pd.notna(x) else "-")
    df_display['M_sum'] = df_display['M_sum'].apply(lambda x: f"¥{x:,.0f}" if pd.notna(x) else "¥0")
    df_display['F_count'] = df_display['F_count'].apply(lambda x: f"{int(x)}" if pd.notna(x) else "0")

    # 选择要展示的列 (按逻辑排序)
    cols_to_show = [
        'USERNAME', 'R_days', 'F_count', 'M_sum',
        'r_score', 'f_score', 'm_score', 'total_score',
        '客户类型_标签', '营销策略', '推断_生命周期'
    ]

    # 如果存在品类和支付列（第五阶段生成的），也加入展示
    if '主要购买品类' in df_display.columns:
        cols_to_show.append('主要购买品类')
    if '主要支付方式' in df_display.columns:
        cols_to_show.append('主要支付方式')

    # 【关键修复】确保所有需要的列都存在，过滤掉不存在的列以防报错
    available_cols = [c for c in cols_to_show if c in df_display.columns]
    missing_cols = set(cols_to_show) - set(available_cols)
    if missing_cols:
        print(f"⚠️ 提示：以下列未在数据中找到，已从报告中自动移除：{missing_cols}")

    # 生成表格 HTML
    table_html = df_display[available_cols].to_html(
        escape=False, # 允许 HTML 标签
        index=False,
        classes='dataframe',
        justify='left'
    )

    # 微调表头
    table_html = table_html.replace('<th>', '<th style="text-align:left; white-space: nowrap;">')

    # --- 4. 生命周期交叉表 ---
    cross_tab = pd.crosstab(df['推断_生命周期'], df['客户类型'], margins=True, margins_name='总计')
    cross_html = cross_tab.to_html(classes='dataframe', justify='center', border=0)
    # 简单美化交叉表
    cross_html = cross_html.replace('<th>', '<th style="background:#ecf0f1; color:#2c3e50;">')

    # --- 5. 组装完整 HTML ---
    # 安全地计算基准日期
    try:
        min_r = df['R_days'].min()
        # 简单估算基准日：当前日期 + 最小 R 天数 (因为 R 是距今的天数)
        # 注意：这里为了展示简单，直接显示当前日期，或者你可以用 base_date 逻辑
        date_str = datetime.now().strftime('%Y-%m-%d')
    except:
        date_str = 'N/A'

    html_content = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>RFM 用户分层分析报告 - {datetime.now().strftime('%Y')}</title>
        {css_style}
    </head>
    <body>
        <div class="container">
            <h1>📊 RFM 用户分层与全维度分析报告</h1>
            <p class="subtitle">生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 数据截止：{date_str}</p>

            <!-- 顶部看板 -->
            {kpi_html}

            <h2>🔍 1. 用户全景明细 (支持滚动与悬停)</h2>
            <p>包含 RFM 得分、8 类分层、生命周期推断及多维偏好。彩色标签代表核心用户类型。</p>
            {table_html}

            <h2>🔄 2. 生命周期 vs RFM 分层交叉验证</h2>
            <p>验证预设生命周期与动态 RFM 模型的匹配度，行表示推断的生命周期，列表示 RFM 分类。</p>
            {cross_html}

            <div class="footer">
                <p>Generated by Python Pandas & Custom HTML Template | Data Science Blog Series</p>
                <p>© 2026 RFM Analysis Project</p>
            </div>
        </div>
    </body>
    </html>
    """

    # --- 6. 保存文件 ---
    with open(output_filename, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"\n✅ ✅ ✅ 报告生成成功！")
    print(f"📂 文件已保存至：{os.path.abspath(output_filename)}")
    print("💡 请直接在文件夹中双击打开该 HTML 文件，体验交互式报表！\n")

# --- 6. 补充第五阶段维度数据 (模拟/计算) ---
# 如果原始 sale_data 中有 CATEGORY 和 PAY_METHOD，我们计算每个用户的主要偏好
if 'CATEGORY' in sale_data.columns:
    # 计算每个用户购买金额最大的品类
    main_cat = sale_data.groupby(level=0).apply(
        lambda x: x.groupby('CATEGORY')['AMOUNTINFO'].sum().idxmax()
    )
    rfm_df['主要购买品类'] = main_cat
else:
    rfm_df['主要购买品类'] = "未知"

if 'PAY_METHOD' in sale_data.columns:
    # 计算每个用户使用次数最多的支付方式
    main_pay = sale_data.groupby(level=0).apply(
        lambda x: x['PAY_METHOD'].mode()[0] if not x['PAY_METHOD'].mode().empty else '未知'
    )
    rfm_df['主要支付方式'] = main_pay
else:
    rfm_df['主要支付方式'] = "未知"

# ==========================================
# 🛠️ 关键修复：确保 USERNAME 列正确存在
# ==========================================
# 在调用 HTML 生成前，必须将索引重置为普通列
rfm_df = rfm_df.reset_index()

# 检查重置后的列名。如果原索引没有名字，reset_index 默认会生成 'index' 列
# 我们需要确保它叫 'USERNAME' 以便 HTML 函数能找到
if 'USERNAME' not in rfm_df.columns:
    if 'index' in rfm_df.columns:
        rfm_df.rename(columns={'index': 'USERNAME'}, inplace=True)
    else:
        # 极端情况：如果连 index 列都没有，手动创建一列
        rfm_df['USERNAME'] = rfm_df.index

# ==========================================
# 🚀 执行第六阶段：生成 HTML
# ==========================================

if __name__ == "__main__":
    print("🚀 开始执行全链路 RFM 分析...")
    print(f"📊 处理用户数：{len(rfm_df)}")

    # 调用生成函数
    generate_html_report(rfm_df)

    print("✨ 所有任务完成！")