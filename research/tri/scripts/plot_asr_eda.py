import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('aggregate',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
d=json.loads(a.aggregate.read_text(encoding='utf-8'))
fig, axs=plt.subplots(2,2,figsize=(14,10),layout='constrained')
colors=['#2563eb','#ea580c']

y=np.arange(len(keys))

axs[0,0].set(yticks=y,yticklabels=labels,xlabel='Corpus WER (%)',title='Where recognition remains difficult')
axs[0,0].invert_yaxis()
axs[0,0].legend()


axs[0,1].set(yticks=y,yticklabels=labels,xlabel='Reference-token error rate (%)',title='Residual semantic proxies (insertions excluded)')
axs[0,1].invert_yaxis()

axs[1,0].set(xticks=range(3),xticklabels=['act (183)','ask (33)','empty (17)'],ylabel='Local agent SCORE',ylim=(0,100),title='Loss concentrates in ask / empty')
vals=[cross[k]['score_contribution'] for k in ['better','same','worse']]
axs[1,1].bar(range(3),vals,color=['#dc2626' if v<0 else '#16a34a' for v in vals])
axs[1,1].axhline(0,color='#64748b',lw=1)

for ax in axs.flat:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x' if ax in axs[0] else 'y',alpha=.15)
    ax.set_axisbelow(True)

a.output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(a.output,dpi=160)


svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n', encoding='utf-8')
