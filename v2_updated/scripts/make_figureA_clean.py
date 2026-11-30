import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
RED,GRY,BLU='#c0392b','#7f8c8d','#1f77b4'
fig,(a,b)=plt.subplots(1,2,figsize=(10.4,4.0),dpi=220,gridspec_kw=dict(width_ratios=[1,1],wspace=.3))
lab=['Closed-form\nage rule\n(accuracy)','Tyre age / p85\n(AUROC)','GBM on age +\ncompound\n(AUROC)']; val=[1.0000,0.9991,1.0000]
a.bar(range(3),val,color=RED,width=.55); a.set_xticks(range(3)); a.set_xticklabels(lab,fontsize=8.5)
a.set_ylim(0.5,1.2); a.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0]); a.set_ylabel('score on the cliff label',fontsize=9)
for i,v in enumerate(val): a.text(i,v+.012,f'{v:.4f}',ha='center',fontsize=9,fontweight='bold')
a.axhline(0.99,color='#444',ls=':',lw=1)
a.text(1,1.08,'Dotted line = 0.99. Any score above it means\nthe label is reconstructed from tyre age',ha='center',fontsize=8.2,color='#333')
a.set_title('(a) The cliff label is a function of tyre age',fontsize=10.5,loc='left',fontweight='bold')
nm=['Tyre age +\nlaps remaining','+ Stint-relative\npace history','+ Physics\nwindow']; r2=[0.216,0.416,0.410]; mae=[5.05,4.19,4.16]
b.bar(range(3),r2,color=[GRY,BLU,BLU],width=.55); b.set_xticks(range(3)); b.set_xticklabels(nm,fontsize=8.5); b.set_ylim(0,0.52)
b.set_ylabel('R² on remaining pace loss S',fontsize=9)
for i,(v,e) in enumerate(zip(r2,mae)): b.text(i,v+.012,f'R² {v:.2f}\nMAE {e:.2f} s',ha='center',fontsize=8.8)
b.set_title('(b) Pace history doubles R²; physics adds nothing',fontsize=10.5,loc='left',fontweight='bold')
fig.savefig('FigureA_LabelAudit_and_Severity.png',bbox_inches='tight',facecolor='white')
