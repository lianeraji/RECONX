"""Recreate report figures from the saved records. Run in this folder."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap,Normalize
from pathlib import Path
import json,csv
m=np.load("pilot_maps.npz",allow_pickle=False)
s=json.loads(Path('summary.json').read_text())
h=list(csv.DictReader(open('heldout.csv')))
N=480; navy='#153655'; teal='#086f70';grey='#4f6074';gold='#bd661e';light='#deebed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,'xtick.color':grey,'ytick.color':grey,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#aec2ce'})
def save(f,n):
    f.savefig('Fig_4_'+str(n)+'.png',dpi=245,bbox_inches='tight',pad_inches=.06,facecolor='white')
    plt.close(f)
f,a=plt.subplots(figsize=(9,2.48));a.axis('off');a.set(xlim=(0,9.02),ylim=(0,2.48))
steps=[('Generate shapes','2,688 pairs of ellipses','40–60 dB signal-to-noise'),
       ('Split by shape','1,920 train · 288 validate','480 held out for testing'),
       ('Train and freeze','30 epochs for FaultNet','12 epochs for LungUNet'),
       ('Detect and repair','Use predicted electrodes','Select usable readings'),
       ('Check the image','Compare model voltages','Fall back to classical EIT'),
       ('Score the output','960 test frames','480 extra stress tests')]
x=[.02,3.16,6.3,6.3,3.16,.02];y=[1.48]*3+[.02]*3
for i,(head,b,c) in enumerate(steps):
    a.add_patch(patches.FancyBboxPatch((x[i],y[i]),2.68,.96,boxstyle='round,pad=0.008,rounding_size=.06',ec='#86a9b8',fc='#f0f6f9' if i<3 else '#eaf7f4',lw=1))
    a.text(x[i]+1.34,y[i]+.728,str(i+1)+'  '+head,va='center',ha='center',weight='bold',color=navy if i<3 else teal,fontsize=10.5)
    a.text(x[i]+1.34,y[i]+.337,b+'\n'+c,va='center',ha='center',fontsize=9.6,linespacing=1.38)
for v,w in [((2.72,1.96),(3.14,1.96)),((5.86,1.96),(6.28,1.96)),((7.64,1.46),(7.64,1.00)),((6.28,.50),(5.86,.50)),((3.14,.50),(2.72,.50))]:
    a.annotate('',xy=w,xytext=v,arrowprops=dict(arrowstyle='-|>',mutation_scale=13,color=teal,lw=1.4))
save(f,8)
# Actual maps. The median criterion is determined from the fixed baseline, before repair.
cm=LinearSegmentedColormap.from_list('delta',['#123983','#3891c5','#c6e7f4','#f8fafb','#eabfa4','#ce6c3f','#912c20'])
f,ax=plt.subplots(3,5,figsize=(9,5.4));f.subplots_adjust(left=.134,right=.987,top=.915,bottom=.128,hspace=.21,wspace=.018)
titles=['Target','Fixed GN','GN after repair','AI after repair','Displayed']
kinds=['noise','attenuation','open'];labels=['Noise','Weak contact','Open lead']
for r,kind in enumerate(kinds):
    cand=np.array([i for i,t in enumerate(h) if t['fault_class']==kind]);v=np.array([float(h[i]['fixed_nre']) for i in cand]);idx=cand[np.argmin(abs(v-np.median(v)))]
    print('Figure 4.9',kind,h[idx]['scene'],'electrode',h[idx]['actual'])
    for j,field in enumerate(['truth','plain','selected','enhanced','shown']):
        a=ax[r,j];a.set_axis_off()
        img=np.where(m['in_disk'],m[field][idx],np.nan).reshape(32,32)
        im=a.imshow(img,interpolation='nearest',cmap=cm,vmin=-.65,vmax=.65)
        a.add_patch(patches.Circle((15.5,15.5),16,ec='#8996a6',fc='none',lw=.8,clip_on=False))
        if r==0:a.set_title(titles[j],weight='bold',fontsize=10,pad=6,color=navy)
        if j==0:a.text(-.17,.5,labels[r]+'\nE'+h[idx]['actual'],transform=a.transAxes,va='center',ha='right',fontsize=10,color=navy,weight='bold')
        if j>0:
            err=float(h[idx][['fixed_nre','selected_gn','selected_ai','display_nre'][j-1]])
            a.text(.5,-.043,f'{err:.3f}',ha='center',va='top',transform=a.transAxes,fontsize=9.4)
bar=f.colorbar(im,cax=f.add_axes([.28,.027,.56,.018]),orientation='horizontal',ticks=[-.6,-.3,0,.3,.6]);bar.outline.set_visible(False)
bar.set_label('Change in relative conductivity');save(f,9)
f,(a,b)=plt.subplots(1,2,figsize=(9,2.86));f.subplots_adjust(wspace=.99,left=.132,right=.94,top=.83,bottom=.24)
for ax,names,values,lim,ttl,lab,colors in [(a,['Rules','FaultNet','Combined'],[s[t]['correct'] for t in ('rule','network','combined')],(0,535),'(a) Fault localization','Correct electrode out of 480',[grey,navy,teal]),
(b,['Fixed GN','Rule repair + GN','Combined + GN','Before fallback','Displayed'],[s[t][0] for t in ['combined_fixed','combined_rules_gn','combined_selected_gn','combined_selected_ai','combined_display']],(0,1.32),'(b) All 960 frames','Mean NRE  ·  lower is better',[grey,navy,navy,teal,teal])]:
    ax.barh(np.arange(len(names)),values,color=colors,height=.55);ax.set_yticks(np.arange(len(names)),names,fontsize=9.4);ax.tick_params(axis='y',length=0)
    ax.invert_yaxis();ax.set_xlim(*lim);ax.set_xlabel(lab,labelpad=6,fontsize=9.4);ax.set_title(ttl,weight='bold',fontsize=11,loc='left',color=navy,pad=10)
    ax.set_axisbelow(True);ax.grid(axis='x',color=light,linewidth=.7)
    for j,v in enumerate(values):ax.text(v+.023*lim[1],j,str(v) if ax is a else f'{v:.3f}',va='center',fontsize=9.4,weight='bold')
save(f,10)
f,(a,b)=plt.subplots(1,2,figsize=(9,3.4));f.subplots_adjust(wspace=.40,left=.102,right=.99,top=.85,bottom=.23)
loss=np.array(s['LungUNet_loss'])
for j,name,color in [(0,'Training',navy),(1,'Validation',teal)]:a.plot(np.arange(1,len(loss)+1),loss[:,j],'-o',lw=2,color=color,label=name,markersize=4)
a.set_yscale('log');a.set_xticks([1,3,6,9,12]);a.set_xlabel('Epoch');a.set_ylabel('Mean squared error (log scale)');a.set_title('(a) LungUNet learning curves',weight='bold',fontsize=11,color=navy,loc='left',pad=9)
a.grid(color=light,alpha=.9);a.legend(frameon=False,fontsize=9)
stress=np.array(list(csv.DictReader(open('challenge.csv'))));x=np.array([float(r['relative_residual']) for r in stress]);y=np.array([float(r['ai_nre'])-float(r['gn_nre']) for r in stress]);bad=(x<=s['consistency_limit'])&(y>0)
b.scatter(x[~bad],y[~bad],s=10,c=teal,alpha=.56,edgecolors='none');b.scatter(x[bad],y[bad],s=12,c=gold,alpha=.69,edgecolors='none')
b.axhline(0,color=navy,lw=.9);b.axvline(s['consistency_limit'],color=navy,ls='--',lw=1.1)
b.set_xlabel('Relative voltage mismatch');b.set_ylabel('AI NRE minus GN NRE');b.set_title('(b) Unseen conductive object',weight='bold',fontsize=11,color=navy,loc='left',pad=9)
b.text(.025,.95,'Passed with higher error: '+str(bad.sum()),ha='left',va='top',transform=b.transAxes,color=gold,fontsize=9.1,weight='bold',bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
b.margins(y=.15);save(f,11)
