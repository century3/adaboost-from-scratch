"""用 9 个样本的小例子，按 adaboost.plotROC 的同一套逻辑逐步画出 ROC 并计算 AUC。"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

POS_COLOR = '#d62728'
NEG_COLOR = '#1f77b4'

# 分类器输出的预测强度(aggClassEst)与真实标签，4 个正例、5 个反例
predStrengths = np.array([0.7, -0.2, 0.3, -0.9, 0.9, 0.5, -0.4, 0.1, -0.7])
classLabels = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0])

# ---------- 与 plotROC 完全相同的计算过程 ----------
numPosClas = int(np.sum(classLabels == 1.0))
yStep = 1 / float(numPosClas)
xStep = 1 / float(len(classLabels) - numPosClas)
sortedIndicies = predStrengths.argsort()

cur = (1.0, 1.0)
ySum = 0.0
steps = []
for index in sortedIndicies.tolist():
    isPos = classLabels[index] == 1.0
    if isPos:
        delX, delY = 0, yStep
    else:
        delX, delY = xStep, 0
        ySum += cur[1]
    new = (cur[0] - delX, cur[1] - delY)
    steps.append(dict(index=index, score=predStrengths[index], isPos=isPos,
                      start=cur, end=new, ySum=ySum))
    cur = new
auc = ySum * xStep

# 用"正例得分高于反例"的样本对比例做交叉验证
pos = predStrengths[classLabels == 1.0]
neg = predStrengths[classLabels != 1.0]
pairAuc = np.mean(pos[:, None] > neg[None, :])
print('ySum = %.2f, xStep = %.2f, AUC = %.2f' % (ySum, xStep, auc))
print('正反例样本对验证: %d / %d = %.2f' % (np.sum(pos[:, None] > neg[None, :]),
                                    len(pos) * len(neg), pairAuc))

# ---------- 画图 ----------
fig = plt.figure(figsize=(16, 8))
gs = GridSpec(2, 2, width_ratios=[1.1, 1], height_ratios=[1, 2.7],
              left=0.03, right=0.97, top=0.90, bottom=0.08, wspace=0.12, hspace=0.18)
fig.suptitle('ROC 曲线与 AUC 的计算过程（对应 adaboost.plotROC）', fontsize=17, fontweight='bold')

# (1) 按预测强度排序
axS = fig.add_subplot(gs[0, 0])
for k, s in enumerate(steps, 1):
    color = POS_COLOR if s['isPos'] else NEG_COLOR
    axS.scatter(s['score'], 0, s=260, c=color, marker='o' if s['isPos'] else 's',
                edgecolors='k', zorder=3)
    axS.text(s['score'], 0, str(k), ha='center', va='center', color='w',
             fontsize=10, fontweight='bold', zorder=4)
    axS.text(s['score'], -0.5, '%.1f' % s['score'], ha='center', va='center', fontsize=9)
axS.annotate('', xy=(1.05, 0.62), xytext=(-1.05, 0.62),
             arrowprops=dict(arrowstyle='->', lw=1.8, color='gray'))
axS.text(0, 0.82, '阈值从最低逐步升高，每次越过一个样本（该样本由"判正"变成"判负"）',
         ha='center', fontsize=10, color='dimgray')
axS.scatter([], [], s=120, c=POS_COLOR, marker='o', edgecolors='k', label='正例 +1')
axS.scatter([], [], s=120, c=NEG_COLOR, marker='s', edgecolors='k', label='反例 -1')
axS.legend(loc='lower right', ncol=2, fontsize=9, frameon=False,
           bbox_to_anchor=(1.0, -0.42))
axS.axhline(0, color='lightgray', lw=1, zorder=1)
axS.set_xlim(-1.15, 1.15)
axS.set_ylim(-0.8, 1.15)
axS.set_yticks([])
axS.set_xticks([])
for sp in axS.spines.values():
    sp.set_visible(False)
axS.set_title('第 1 步：按预测强度从小到大排序 (argsort)，圆圈内为处理顺序',
              fontsize=12, loc='left')

# (2) 逐步计算表
axT = fig.add_subplot(gs[1, 0])
axT.axis('off')
header = ['顺序', '原下标', '预测强度', '真实标签', '游标移动', '新游标 (FPR, TPR)', 'ySum 累加']
rows = [['起点', '-', '-', '-', '阈值最低: 全判正', '(1.00, 1.00)', '0']]
for k, s in enumerate(steps, 1):
    if s['isPos']:
        move = '↓ 下移 yStep=%.2f' % yStep
        acc = '%.2f (不变)' % s['ySum']
    else:
        move = '← 左移 xStep=%.2f' % xStep
        acc = '+%.2f = %.2f' % (s['start'][1], s['ySum'])
    rows.append([str(k), str(s['index']), '%.1f' % s['score'],
                 '+1' if s['isPos'] else '-1', move,
                 '(%.2f, %.2f)' % s['end'], acc])
table = axT.table(cellText=rows, colLabels=header, loc='upper center', cellLoc='center',
                  colWidths=[0.07, 0.08, 0.10, 0.10, 0.25, 0.21, 0.19])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.75)
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_facecolor('#444444')
        cell.set_text_props(color='w', fontweight='bold')
    elif r >= 2:
        isPos = steps[r - 2]['isPos']
        cell.set_facecolor('#fdecea' if isPos else '#e8f1fa')
axT.set_title('第 2 步：正例→向下走一格，反例→向左走一格并把当前高度加进 ySum',
              fontsize=12, loc='left')
axT.text(0.5, 0.045,
         'yStep = 1/正例数 = 1/%d = %.2f      xStep = 1/反例数 = 1/%d = %.2f\n'
         'AUC = ySum × xStep = %.2f × %.2f = %.2f'
         % (numPosClas, yStep, len(neg), xStep, ySum, xStep, auc),
         ha='center', va='center', fontsize=12, transform=axT.transAxes,
         bbox=dict(boxstyle='round,pad=0.5', fc='#fff8dc', ec='#c8a400'))

# (3) ROC 曲线 + AUC 的小矩形
axR = fig.add_subplot(gs[:, 1])
for k, s in enumerate(steps, 1):
    (x0, y0), (x1, y1) = s['start'], s['end']
    color = POS_COLOR if s['isPos'] else NEG_COLOR
    if not s['isPos']:
        axR.add_patch(Rectangle((x1, 0), xStep, y0, fc=NEG_COLOR, alpha=0.16,
                                ec=NEG_COLOR, lw=0.8))
        axR.text((x0 + x1) / 2, y0 / 2, '宽 %.1f\n× 高 %.2f\n= %.2f' % (xStep, y0, xStep * y0),
                 ha='center', va='center', fontsize=10, color='#12456b')
        axR.text((x0 + x1) / 2, y0 + 0.025, str(k), ha='center', va='bottom',
                 fontsize=11, fontweight='bold', color=color)
    else:
        axR.text(x0 - 0.02, (y0 + y1) / 2, str(k), ha='right', va='center',
                 fontsize=11, fontweight='bold', color=color)
    axR.annotate('', xy=(x1, y1), xytext=(x0, y0),
                 arrowprops=dict(arrowstyle='-|>', lw=2.6, color=color,
                                 shrinkA=0, shrinkB=0, mutation_scale=16))
axR.plot([0, 1], [0, 1], 'k--', lw=1, label='随机猜测 (AUC = 0.5)')
axR.plot([], [], color=POS_COLOR, lw=2.6, label='越过正例：TPR 减 yStep（向下）')
axR.plot([], [], color=NEG_COLOR, lw=2.6, label='越过反例：FPR 减 xStep（向左）')
axR.scatter([1], [1], s=70, c='k', zorder=5)
axR.annotate('起点 (1,1)\n全部判为正例', xy=(1, 1), xytext=(0.93, 1.13),
             fontsize=10, ha='center', va='center')
axR.scatter([0], [0], s=70, c='k', zorder=5)
axR.annotate('终点 (0,0)\n全部判为反例', xy=(0, 0), xytext=(0.16, 0.06), fontsize=10,
             ha='center', va='center')
axR.set_xlim(-0.06, 1.06)
axR.set_ylim(-0.02, 1.2)
axR.set_xticks(np.arange(0, 1.01, xStep))
axR.set_yticks(np.arange(0, 1.01, yStep))
axR.grid(alpha=0.3)
axR.set_aspect('equal', adjustable='box')
axR.set_xlabel('假阳率 FPR = FP / 反例总数', fontsize=12)
axR.set_ylabel('真阳率 TPR = TP / 正例总数', fontsize=12)
axR.legend(loc='lower right', fontsize=10)
axR.set_title('第 3 步：阴影面积之和 = AUC = %.2f' % auc, fontsize=13)

imgDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images')
os.makedirs(imgDir, exist_ok=True)
out = os.path.join(imgDir, 'roc_auc_demo.png')
fig.savefig(out, dpi=130)
print('图片已保存:', out)
plt.show()
