import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------
# 1. 读取表达矩阵和分组
# ------------------------
expr = pd.read_csv(r"C:\Users\24071\Desktop\机器学习2\GSE65682_expr_mat.csv")
group = pd.read_csv(r"C:\Users\24071\Desktop\机器学习2\GSE65682_sample_group.csv")

# 将 ID 设置为行索引
expr.set_index('ID', inplace=True)

# 确保列名和分组 Sample 对应
expr = expr[group['Sample'].values]

# ------------------------
# 2. 读取 DEG 注释文件，生成探针->GeneSymbol 映射
# ------------------------
deg_annotated = pd.read_csv(r"C:\Users\24071\Desktop\机器学习2\GSE65682_DEG_results_annotated.csv")

# 第 H 列是 GeneSymbol，找到列名
gene_col = deg_annotated.columns[7]  # Python 从 0 开始，H 列是 index 7
probe2gene = pd.Series(deg_annotated[gene_col].values, index=deg_annotated.iloc[:,0]).to_dict()

# ------------------------
# 3. 准备随机森林数据
# ------------------------
X = expr.T  # 样本为行，基因为列
y = group['Group'].map({'Healthy':0, 'ICU':1})

# ------------------------
# 4. 划分训练集和测试集
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ------------------------
# 5. 随机森林训练
# ------------------------
rf = RandomForestClassifier(n_estimators=1000, random_state=42)
rf.fit(X_train, y_train)

# ------------------------
# 6. 输出基因重要性
# ------------------------
importance = pd.DataFrame({
    'ProbeID': X.columns,
    'Importance': rf.feature_importances_
})
# 映射为 GeneSymbol
importance['GeneSymbol'] = importance['ProbeID'].map(probe2gene)
importance.sort_values('Importance', ascending=False, inplace=True)
importance.to_csv(r"C:\Users\24071\Desktop\机器学习2\RF_gene_importance_all.csv", index=False)

# ------------------------
# 7. Top20重要基因图
# ------------------------
top20 = importance.head(20)
plt.figure(figsize=(8,6))
sns.barplot(y=top20['GeneSymbol'], x=top20['Importance'], palette='coolwarm')
plt.xlabel("Importance")
plt.ylabel("GeneSymbol")
plt.title("Top 20 Important Genes (Random Forest)")
plt.tight_layout()
plt.savefig(r"C:\Users\24071\Desktop\机器学习2\RF_top20_genes.png", dpi=300)
plt.close()

# ------------------------
# 8. Top20基因热图
# ------------------------
expr_top20 = expr.loc[top20['ProbeID']].copy()
expr_top20.index = expr_top20.index.map(probe2gene)  # 用 GeneSymbol 替换行名
plt.figure(figsize=(10,8))
sns.clustermap(np.log2(expr_top20 + 1), cmap='vlag', col_cluster=True, row_cluster=True)
plt.savefig(r"C:\Users\24071\Desktop\机器学习2\RF_top20_heatmap.png", dpi=300)
plt.close()

# ------------------------
# 9. 混淆矩阵
# ------------------------
y_pred = rf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Healthy','ICU'])
disp.plot(cmap='Blues')
plt.title("Random Forest Confusion Matrix")
plt.savefig(r"C:\Users\24071\Desktop\机器学习2\RF_confusion_matrix.png", dpi=300)
plt.close()

# ------------------------
# 10. ROC 曲线
# ------------------------
y_prob = rf.predict_proba(X_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0,1],[0,1], color='navy', lw=2, linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend(loc="lower right")
plt.savefig(r"C:\Users\24071\Desktop\机器学习2\RF_ROC_curve.png", dpi=300)
plt.close()

print("✅ 随机森林分析完成，所有结果已保存到：C:\\Users\\24071\\Desktop\\机器学习2")