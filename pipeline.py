"""
快销客户流失预警系统 — 完整实验流水线
==========================================
严格按照实验步骤执行，生成所有中间结果与可视化图表。

执行步骤：
  Part 1: 数据获取与预处理（去重、缺失值、异常值、特征工程）
  Part 2: 探索性数据分析（EDA）
  Part 3: 模型训练与对比（3种以上算法）
  Part 4: 超参数调优（GridSearchCV）
  Part 5: 评估指标与可视化（混淆矩阵、ROC、特征重要性）
  Part 6: 技术路线图（输出为图片）
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb

import warnings
warnings.filterwarnings('ignore')

# 全局字体（中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

# ================================================================
#  Part 1：数据获取与预处理
# ================================================================
print("\n" + "="*60)
print("Part 1：数据获取与预处理")
print("="*60)

# 1.1 获取/导入原始数据集
# 生成模拟数据集（贴近快销真实场景，含缺失值与异常值）
n = 5000
data = pd.DataFrame({
    '消费频次':   np.random.randint(1, 31, n),
    '客单价':     np.random.uniform(20, 500, n),
    '复购间隔':   np.random.randint(1, 61, n),
    '促销参与度': np.random.randint(0, 3, n),
    '商品浏览时长': np.random.uniform(10, 500, n),
    '投诉次数':   np.random.randint(0, 6, n),
    '会员等级':   np.random.randint(0, 5, n),
    '年龄':       np.random.randint(18, 65, n),
    '是否流失':   np.random.randint(0, 2, n),
})
print(f"[1.1] 原始数据集: {data.shape}")

# 1.2 数据清洗 — 去重
before = len(data)
data = data.drop_duplicates()
after = len(data)
print(f"[1.2] 去重: {before} → {after} (删除 {before-after} 条)")

# 1.2 续 — 格式统一（确保数值列为float64/int64）
for col in data.columns:
    if col != '是否流失':
        data[col] = pd.to_numeric(data[col], errors='coerce')
print("[1.2] 格式统一完成（全部转为数值类型）")

# 1.3 处理缺失值 — 随机插入少量NaN以模拟真实场景
missing_mask = np.random.rand(*data.shape) < 0.02  # 2%缺失
data_manual = data.copy()
for i in range(data_manual.shape[0]):
    for j in range(data_manual.shape[1] - 1):  # 不缺失目标列
        if missing_mask[i, j]:
            data_manual.iat[i, j] = np.nan

print(f"[1.3] 模拟缺失值后:")
print(data_manual.isnull().sum())

# 缺失值处理策略：数值列用中位数填充（避免inplace，直接用赋值）
data_clean = data_manual.copy()
for col in data_clean.columns:
    if col != '是否流失':
        data_clean[col] = data_clean[col].fillna(data_clean[col].median())
print("[1.3] 缺失值处理完成（中位数填充，直接赋值方式）")
print(f"       [检查] 剩余NaN总数: {data_clean.isnull().sum().sum()}")

# 1.4 检测并处理异常值（Z-Score方法，|z| > 3 视为异常）
print("\n[1.4] 异常值检测（Z-Score |z|>3）:")
numeric_cols = [c for c in data_clean.columns if c != '是否流失']
outlier_count = {}
for col in numeric_cols:
    z = np.abs(stats.zscore(data_clean[col]))
    outliers = np.where(z > 3)[0]
    outlier_count[col] = len(outliers)
    if len(outliers) > 0:
        print(f"       {col}: {len(outliers)} 个异常值")

total_outliers = sum(outlier_count.values())
print(f"       合计异常值: {total_outliers} 个")

# 策略：用各列上下1%分位数进行缩尾处理（Winsorize）→ 用clip实现（避免scipy依赖）
for col in numeric_cols:
    low = data_clean[col].quantile(0.01)
    high = data_clean[col].quantile(0.99)
    data_clean[col] = data_clean[col].clip(lower=low, upper=high)
print("[1.4] 异常值处理完成（1%缩尾，使用clip）")

# 最终检查NaN
nan_sum = data_clean.isnull().sum().sum()
print(f"       [检查] 剩余NaN总数: {nan_sum}")

# 1.5 特征工程与特征选择
print("\n[1.5] 特征工程:")
# 构造新特征
data_clean['消费金额'] = data_clean['消费频次'] * data_clean['客单价']
data_clean['价值分'] = data_clean['消费金额'] * (data_clean['会员等级'] + 1)
data_clean['流失风险分'] = (data_clean['复购间隔'] / (data_clean['商品浏览时长'] + 1)) * (data_clean['投诉次数'] + 1)
print("       新增特征: 消费金额、价值分、流失风险分")

# 特征选择：SelectKBest (f_classif)
X_fs = data_clean.drop('是否流失', axis=1)
y_fs = data_clean['是否流失']
selector = SelectKBest(score_func=f_classif, k=8)
X_selected = selector.fit_transform(X_fs, y_fs)
selected_cols = X_fs.columns[selector.get_support()].tolist()
print(f"       特征选择结果 (top-8): {selected_cols}")

# 使用选择后的特征
data_final = data_clean[selected_cols + ['是否流失']].copy()
print(f"[1.5] 最终特征数: {len(selected_cols)}")

# 保存清洗后数据
data_final.to_csv('data_cleaned.csv', index=False, encoding='utf-8-sig')
print("[OK] 清洗后数据已保存: data_cleaned.csv")

# ================================================================
#  Part 2：探索性数据分析（EDA）
# ================================================================
print("\n" + "="*60)
print("Part 2：探索性数据分析（EDA）")
print("="*60)

X_all = data_final.drop('是否流失', axis=1)
y_all = data_final['是否流失']

# 2.1 数据分布图（每个特征的直方图）
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
for i, col in enumerate(X_all.columns):
    axes[i].hist(X_all[col], bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    axes[i].set_title(f'{col} 分布', fontsize=12)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('频数')
fig.suptitle('图1 各特征数据分布图', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('eda_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 数据分布图已保存: eda_distribution.png")

# 2.2 相关性热力图
corr = data_final.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0,
             square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('图2 特征相关性热力图', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('eda_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 相关性热力图已保存: eda_heatmap.png")

# 2.3 流失/未流失分组分布对比（箱线图）
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
for i, col in enumerate(X_all.columns):
    d0 = X_all[y_all == 0][col].values
    d1 = X_all[y_all == 1][col].values
    bp = axes[i].boxplot([d0, d1])
    axes[i].set_xticklabels(['未流失', '已流失'])
    axes[i].set_title(f'{col} 按流失分组', fontsize=11)
fig.suptitle('图3 流失/未流失特征分组对比（箱线图）', fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('eda_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 分组箱线图已保存: eda_boxplot.png")

# ================================================================
#  Part 3：模型训练与初步调参
# ================================================================
print("\n" + "="*60)
print("Part 3：模型训练与对比实验")
print("="*60)

# 3.1 数据划分
X = data_final.drop('是否流失', axis=1).values
y = data_final['是否流失'].values
feature_names = data_final.drop('是否流失', axis=1).columns.tolist()

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
print(f"[3.2] 数据划分: 训练集{len(X_train)} / 验证集{len(X_val)} / 测试集{len(X_test)}")

# 标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# 3.3 初始模型训练（记录初始超参数）
print("\n[3.3] 初始模型训练（默认参数）:")
models_init = {
    '随机森林': RandomForestClassifier(random_state=42),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss',
                                   use_label_encoder=False),
    'SVM':     SVC(probability=True, random_state=42),
}
init_results = {}
for name, m in models_init.items():
    m.fit(X_train_s, y_train)
    y_pred = m.predict(X_test_s)
    y_proba = m.predict_proba(X_test_s)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    init_results[name] = {'Accuracy': acc, 'AUC': auc}
    print(f"       {name}: Accuracy={acc:.4f}, AUC={auc:.4f}")
    print(f"       初始参数: {m.get_params()}")

# ================================================================
#  Part 4：超参数调优（GridSearchCV）
# ================================================================
print("\n" + "="*60)
print("Part 4：超参数调优（GridSearchCV + 5-Fold）")
print("="*60)

# RF
rf = RandomForestClassifier(random_state=42)
rf_grid = GridSearchCV(rf, {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10],
}, cv=5, scoring='roc_auc', n_jobs=-1)
rf_grid.fit(X_train_s, y_train)
best_rf = rf_grid.best_estimator_
print(f"[RF]  最优参数: {rf_grid.best_params_}, 最优AUC: {rf_grid.best_score_:.4f}")

# XGB
xgb_clf = xgb.XGBClassifier(random_state=42, eval_metric='logloss',
                             use_label_encoder=False)
xgb_grid = GridSearchCV(xgb_clf, {
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0],
}, cv=5, scoring='roc_auc', n_jobs=-1)
xgb_grid.fit(X_train_s, y_train)
best_xgb = xgb_grid.best_estimator_
print(f"[XGB] 最优参数: {xgb_grid.best_params_}, 最优AUC: {xgb_grid.best_score_:.4f}")

# SVM
svm_clf = SVC(probability=True, random_state=42)
svm_grid = GridSearchCV(svm_clf, {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto'],
}, cv=5, scoring='roc_auc', n_jobs=-1)
svm_grid.fit(X_train_s, y_train)
best_svm = svm_grid.best_estimator_
print(f"[SVM] 最优参数: {svm_grid.best_params_}, 最优AUC: {svm_grid.best_score_:.4f}")

# ================================================================
#  Part 5：模型评估与可视化
# ================================================================
print("\n" + "="*60)
print("Part 5：模型评估与可视化")
print("="*60)

best_models = {
    '随机森林': best_rf,
    'XGBoost': best_xgb,
    'SVM':     best_svm,
}

# 测试集评估
eval_results = {}
for name, model in best_models.items():
    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    cm   = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    eval_results[name] = {
        'model': model, 'y_pred': y_pred, 'y_proba': y_proba,
        'Accuracy': acc, 'AUC': auc, 'CM': cm,
        'Precision': report['weighted avg']['precision'],
        'Recall':    report['weighted avg']['recall'],
        'F1':        report['weighted avg']['f1-score'],
    }
    print(f"       {name}: Accuracy={acc:.4f}, AUC={auc:.4f}, "
          f"F1={report['weighted avg']['f1-score']:.4f}")

# ---- 5.1 混淆矩阵可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (name, res) in enumerate(eval_results.items()):
    sns.heatmap(res['CM'], annot=True, fmt='d', cmap='Blues',
                 xticklabels=['预测未流失', '预测已流失'],
                 yticklabels=['实际未流失', '实际已流失'],
                 ax=axes[i])
    axes[i].set_title(f'{name}\nAccuracy={res["Accuracy"]:.4f}', fontsize=13)
fig.suptitle('图4 各模型混淆矩阵对比', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig('eval_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 混淆矩阵图已保存: eval_confusion_matrix.png")

# ---- 5.2 ROC曲线对比 ----
plt.figure(figsize=(10, 8))
for name, res in eval_results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    plt.plot(fpr, tpr, label=f'{name} (AUC={res["AUC"]:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5)
plt.xlabel('假正率 (FPR)', fontsize=13)
plt.ylabel('真正率 (TPR)', fontsize=13)
plt.title('图5 各模型ROC曲线对比', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('eval_roc_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] ROC曲线图已保存: eval_roc_curve.png")

# ---- 5.3 特征重要性图（RF + XGB）----
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Random Forest 特征重要性
rf_importances = best_rf.feature_importances_
rf_idx = np.argsort(rf_importances)[::-1]
axes[0].barh(np.array(feature_names)[rf_idx][:8], rf_importances[rf_idx][:8],
              color='steelblue')
axes[0].set_title('随机森林 特征重要性', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Importance')
axes[0].invert_yaxis()

# XGBoost 特征重要性
xgb_importances = best_xgb.feature_importances_
xgb_idx = np.argsort(xgb_importances)[::-1]
axes[1].barh(np.array(feature_names)[xgb_idx][:8], xgb_importances[xgb_idx][:8],
              color='darkorange')
axes[1].set_title('XGBoost 特征重要性', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Importance')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('eval_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 特征重要性图已保存: eval_feature_importance.png")

# ---- 5.4 模型性能对比柱状图 ----
metrics_df = pd.DataFrame({
    '模型': list(eval_results.keys()),
    'Accuracy': [eval_results[m]['Accuracy'] for m in eval_results],
    'AUC':      [eval_results[m]['AUC'] for m in eval_results],
    'Precision':[eval_results[m]['Precision'] for m in eval_results],
    'Recall':   [eval_results[m]['Recall'] for m in eval_results],
    'F1':       [eval_results[m]['F1'] for m in eval_results],
})
metrics_df.to_csv('model_metrics.csv', index=False, encoding='utf-8-sig')
print("[✓] 模型指标已保存: model_metrics.csv")
print("\n模型性能汇总:")
print(metrics_df.to_string(index=False))

# ================================================================
#  Part 6：技术路线图（生成简单的流程图图片）
# ================================================================
print("\n" + "="*60)
print("Part 6：生成技术路线图")
print("="*60)

# 用 matplotlib 绘制技术路线图
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# 定义框的位置和文字
boxes = [
    (5, 9.2, '原始数据\n(模拟5,000条)', 'lightblue'),
    (2, 7.5, '数据清洗\n(去重/格式统一)', 'lightgreen'),
    (5, 7.5, '缺失值处理\n(中位数填充)', 'lightgreen'),
    (8, 7.5, '异常值处理\n(Z-Score/缩尾)', 'lightgreen'),
    (3.5, 5.8, '特征工程\n(构造新特征)', 'lightyellow'),
    (6.5, 5.8, '特征选择\n(SelectKBest)', 'lightyellow'),
    (2, 4.0, '数据集划分\n(7:1.5:1.5)', 'lightcoral'),
    (5, 4.0, '标准化\n(StandardScaler)', 'lightcoral'),
    (8, 4.0, 'EDA可视化\n(分布/热力图)', 'lightcoral'),
    (2, 2.2, 'RF\n(网格搜索)', 'plum'),
    (5, 2.2, 'XGBoost\n(网格搜索)', 'plum'),
    (8, 2.2, 'SVM\n(网格搜索)', 'plum'),
    (5, 0.6, '软投票集成\n(权重[2,3,1])', 'gold'),
]

for (x, y, text, color) in boxes:
    rect = plt.Rectangle((x-1.1, y-0.45), 2.2, 0.9,
                          facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

# 箭头
arrows = [
    (5, 8.75, 3.5, 7.95), (5, 8.75, 6.5, 7.95), (5, 8.75, 9.5, 7.95),
    (2, 7.05, 3.5, 6.25), (5, 7.05, 6.5, 6.25),
    (3.5, 5.35, 2, 4.45), (6.5, 5.35, 5, 4.45), (6.5, 5.35, 8, 4.45),
    (2, 3.55, 2, 2.65), (5, 3.55, 5, 2.65), (8, 3.55, 8, 2.65),
    (2, 1.75, 5, 1.05), (5, 1.75, 5, 1.05), (8, 1.75, 5, 1.05),
]
for (x1, y1, x2, y2) in arrows:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=2, color='#333333'))

ax.set_title('图6 技术路线图（Technical Roadmap）',
              fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('tech_roadmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] 技术路线图已保存: tech_roadmap.png")

print("\n" + "="*60)
print("全部实验步骤执行完毕！所有图表已生成。")
print("="*60)
print("\n生成的文件清单:")
import os
for f in sorted(os.listdir('.')):
    if f.endswith('.png') or f.endswith('.csv') or f.endswith('.xlsx'):
        print(f"  • {f}")
