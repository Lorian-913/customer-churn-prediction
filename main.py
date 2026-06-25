# -*- coding: utf-8 -*-
"""
快销客户流失预警系统
====================
基于集成学习（随机森林 + XGBoost + SVM）的软投票分类模型

作者: 洛安
课程: 机器学习综合实践
日期: 2026年6月
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             roc_auc_score, confusion_matrix, roc_curve)
import xgb as xgb


# ==================== 1. 数据加载与预处理 ====================
print("=" * 60)
print("1. 数据加载与预处理")
print("=" * 60)

# 模拟快销行业客户数据集（真实实验可替换为本地CSV数据集）
np.random.seed(42)  # 固定随机种子，保证实验可复现
data_size = 5000

data = pd.DataFrame({
    '消费频次': np.random.randint(low=1, high=30, data_size),
    '客单价': np.random.uniform(low=20, high=500, data_size),
    '复购间隔': np.random.randint(low=1, high=60, data_size),
    '促销参与度': np.random.randint(low=0, high=2, data_size),
    '商品浏览时长': np.random.uniform(low=10, high=500, data_size),
    '投诉次数': np.random.randint(low=0, high=5, data_size),
    '会员等级': np.random.randint(low=0, high=4, data_size),
    '是否流失': np.random.randint(low=0, high=2, data_size),  # 0-未流失, 1-已流失
})

print(f"数据集规模: {data.shape[0]} 条样本, {data.shape[1]} 个特征")
print(f"流失率: {data['是否流失'].mean():.2%}")
print(f"\n数据预览:\n{data.head()}")

# 特征/标签分离
X = data.drop(labels='是否流失', axis=1)
y = data['是否流失']

# 数据集划分：训练集70%、验证集15%、测试集15%（分层抽样）
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"\n数据集划分:")
print(f"  训练集: {len(X_train)} 条 ({len(X_train)/len(data):.0%})")
print(f"  验证集: {len(X_val)} 条 ({len(X_val)/len(data):.0%})")
print(f"  测试集: {len(X_test)} 条 ({len(X_test)/len(data):.0%})")

# 标准化处理（适配SVM模型）
scaler = StandardScaler()
X_train_scaler = scaler.fit_transform(X_train)
X_val_scaler = scaler.transform(X_val)
X_test_scaler = scaler.transform(X_test)


# ==================== 2. 单模型构建与超参数调优 ====================
print("\n" + "=" * 60)
print("2. 单模型构建与超参数调优（3种候选模型）")
print("=" * 60)

# ---- 2.1 随机森林模型 ----
print("\n>>> [2.1] 训练随机森林模型...")
rf_model = RandomForestClassifier(random_state=42)
rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
}
rf_grid = GridSearchCV(estimator=rf_model, param_grid=rf_params,
                       cv=5, scoring='roc_auc')
rf_grid.fit(X_train_scaler, y_train)
best_rf = rf_grid.best_estimator_
print(f"【随机森林最优参数】 {rf_grid.best_params_}")

# ---- 2.2 XGBoost梯度提升模型 ----
print("\n>>> [2.2] 训练XGBoost模型...")
xgb_model = xgb.XGBClassifier(random_state=42, use_label_encoder=False,
                               eval_metric='logloss')
xgb_params = {
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [50, 100],
    'max_depth': [3, 5],
}
xgb_grid = GridSearchCV(estimator=xgb_model, param_grid=xgb_params,
                        cv=5, scoring='roc_auc')
xgb_grid.fit(X_train_scaler, y_train)
best_xgb = xgb_grid.best_estimator_
print(f"【XGBoost最优参数】 {xgb_grid.best_params_}")

# ---- 2.3 SVM支持向量机模型 ----
print("\n>>> [2.3] 训练SVM模型...")
svm_model = SVC(probability=True, random_state=42)
svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
}
svm_grid = GridSearchCV(estimator=svm_model, param_grid=svm_params,
                        cv=5, scoring='roc_auc')
svm_grid.fit(X_train_scaler, y_train)
best_svm = svm_grid.best_estimator_
print(f"【SVM最优参数】 {svm_grid.best_params_}")


# ==================== 3. 多模型集成构建（软投票集成策略） ====================
print("\n" + "=" * 60)
print("3. 多模型集成构建（软投票集成策略）")
print("=" * 60)

# 采用软投票集成，基于各模型概率输出加权融合，提升失实预警泛化能力
ensemble_model = VotingClassifier(
    estimators=[
        ('rf', best_rf),
        ('xgb', best_xgb),
        ('svm', best_svm)
    ],
    voting='soft',          # 软投票：基于类别概率加权
    weights=[2, 3, 1]       # 权重分配：优先适配快销数据优势的XGBoost
)

# 集成模型训练
ensemble_model.fit(X_train_scaler, y_train)
print("集成模型训练完成！配置如下:")
print(f"  投票方式: Soft Voting (概率加权)")
print(f"  基学习器: RF + XGBoost + SVM")
print(f"  权重分配: RF=2, XGB=3, SVM=1")


# ==================== 4. 模型预测与性能评估 ====================
print("\n" + "=" * 60)
print("4. 模型预测与性能评估")
print("=" * 60)

# 测试集预测
y_pred = ensemble_model.predict(X_test_scaler)
y_pred_proba = ensemble_model.predict_proba(X_test_scaler)[:, 1]

# ---- 指标评估 ----
print("\n========== 流失预警集成模型性能评估结果 ==========")
print(f"准确率(Accuracy): {accuracy_score(y_test, y_pred):.4f}")
print(f"AUC值: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\n混淆矩阵:")
print(confusion_matrix(y_test, y_pred))
print("\n分类评价报告:")
print(classification_report(y_test, y_pred))


# ==================== 5. 客户流失风险分级预警 ====================
print("\n" + "=" * 60)
print("5. 客户流失风险分级预警")
print("=" * 60)

# 基于预测概率划分风险等级：低、中、高、极高
def risk_level(proba):
    if proba < 0.3:
        return "低流失风险"
    elif proba < 0.6:
        return "中流失风险"
    elif proba < 0.85:
        return "高流失风险"
    else:
        return "极高流失风险"


# 批量预测客户流失风险
test_result = pd.DataFrame()
test_result['真实标签'] = y_test.values
test_result['预测标签'] = y_pred
test_result['流失概率'] = y_pred_proba
test_result['风险等级'] = test_result['流失概率'].apply(risk_level)

# 输出前10条预警样本
print("\n========== 客户流失风险预警结果（前10条） ==========")
print(test_result.head(10).to_string(index=True))

# 统计各风险等级分布
print("\n风险等级分布统计:")
print(test_result['风险等级'].value_counts())


# ==================== 6. 可视化：ROC曲线对比 ====================
print("\n正在生成ROC曲线对比图...")

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.figure(figsize=(10, 8))

# 单模型AUC曲线
for name, model in [('随机森林', best_rf), ('XGBoost', best_xgb), ('SVM', best_svm)]:
    pred_proba = model.predict_proba(X_test_scaler)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, pred_proba)
    auc = roc_auc_score(y_test, pred_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})')

# 集成模型AUC曲线
fpr_en, tpr_en, _ = roc_curve(y_test, y_pred_proba)
auc_en = roc_auc_score(y_test, y_pred_proba)
plt.plot(fpr_en, tpr_en,
         label=f'集成预警模型 (AUC={auc_en:.4f})',
         linewidth=3, color='red')

# 参考线
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('假正率(FPR)')
plt.ylabel('真正率(TPR)')
plt.title('快销客户流失预警单模型与集成模型AUC对比')
plt.legend(loc='lower right')
plt.tight_layout()

output_img = '快销流失预警模型对比图.png'
plt.savefig(output_img, dpi=300, bbox_inches='tight')
print(f"ROC曲线图已保存: {output_img}")
plt.show()

print("\n" + "=" * 60)
print("全部任务执行完毕！")
print("=" * 60)
