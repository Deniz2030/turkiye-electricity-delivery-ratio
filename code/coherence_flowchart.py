"""Fig. 6 of the article: coherence check for a pair of supply and demand forecasts. Usage: python coherence_flowchart.py <outdir>"""
import sys
from pathlib import Path

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(figsize=(6.6,5.0),dpi=250); ax.set_xlim(0,10); ax.set_ylim(1.7,10.4); ax.axis('off')
def box(x,y,w,h,t,fc='#f2f2f2',ls='-'):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=fc,ec='black',lw=0.9,ls=ls))
    ax.text(x,y,t,ha='center',va='center',fontsize=8)
def arr(a,b,label=None,dx=0.15,dy=0):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=0.9,color='black'))
    if label: ax.text((a[0]+b[0])/2+dx,(a[1]+b[1])/2+dy,label,fontsize=7.5)
box(4,9.8,7.4,0.85,'Forecasts for year T: EP and EC; planned net imports n;\nlatest own-use and transmission-loss shares ou, tl')
box(4,8.45,6.4,0.7,'Implied ratio  R* = EC / EP')
box(4,7.05,6.4,0.8,'R* ≤ 1 + n − ou − tl ?\n(implied distribution loss not negative)')
box(4,5.45,6.4,0.8,'dl* = 1 + n − ou − tl − R*   (Eq. 6)\nWithin the technically attainable range and pace?')
box(4,3.85,6.4,0.8,'R* inside the prediction interval\nof the direct forecast of R ?')
box(4,2.35,6.4,0.8,'Forecast pair is coherent;\nreport R* and dl* with the plan','#e2efda')
box(8.92,5.45,2.05,2.5,'Revise the\nforecasts, or\nstate the loss\nand trade\nprogramme\nthat justifies\nthem','#fce4d6')
arr((4,9.35),(4,8.82)); arr((4,8.08),(4,7.47))
arr((4,6.63),(4,5.87),'yes'); arr((4,5.03),(4,4.27),'yes'); arr((4,3.43),(4,2.77),'yes')
for y,y2 in ((7.05,6.2),(5.45,5.45),(3.85,4.7)):
    arr((7.22,y),(7.92,y2),'no',dx=-0.15,dy=0.12)
out=Path(sys.argv[1] if len(sys.argv)>1 else 'figures'); out.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf','eps'):
    plt.savefig(out/f'fig_coherence.{ext}',bbox_inches='tight',pad_inches=0.05,dpi=600 if ext=='png' else None)
