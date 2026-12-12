"""Publication displays from corrected aggregate sources only."""
from pathlib import Path
import json,html,sys,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
OUT=Path(os.environ['HRS_ELSA_REPORT']).resolve();CORR=Path(os.environ['HRS_ELSA_ANALYSIS']).resolve();OUT.mkdir(parents=True,exist_ok=True);FIG=OUT/'figures';TAB=OUT/'tables';QA=OUT/'qa'
for p in (FIG,TAB,QA):p.mkdir(exist_ok=True)
BLUE,GRAY,ORANGE='#0072B2','#707780','#D55E00'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.5,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2})
CHECKS=[]
def read(name):return pd.read_csv(CORR/'results'/name)
def panel(ax,letter,title):ax.set_title(letter+'  '+title,loc='left',pad=10,fontweight='bold')
def save(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height();dormant=set()
    for ax in fig.axes:
        for axis,limits in ((ax.xaxis,sorted(ax.get_xlim())),(ax.yaxis,sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not limits[0]-1e-9<=tick.get_loc()<=limits[1]+1e-9:dormant.update((id(tick.label1),id(tick.label2)))
    outside=[]
    for t in fig.findobj(match=Text):
        if id(t) in dormant or not t.get_visible() or not t.get_text().strip():continue
        box=t.get_window_extent(renderer)
        if box.x0< -1 or box.y0< -1 or box.x1>w+1 or box.y1>h+1:outside.append(t.get_text())
    overlaps=[i for legend in fig.legends for i,ax in enumerate(fig.axes) if legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer))]
    CHECKS.append({'figure':name,'out_of_canvas_text_N':len(outside),'figure_legend_axes_overlap_N':len(overlaps)})
    if outside or overlaps:raise RuntimeError('FIGURE_LAYOUT_QA_FAILED:'+name+str(outside))
    for ext in ('png','pdf','svg'):fig.savefig(FIG/f'{name}.{ext}',dpi=450,facecolor='white')
    fig.savefig(FIG/f'{name}_preview.png',dpi=150,facecolor='white');plt.close(fig)
def legend(fig,y=.98):fig.legend([Line2D([],[],color=GRAY,ls='--',marker='o',ms=3),Line2D([],[],color=BLUE,marker='s',ms=3)],['M0: current state','M1: current state + history'],loc='upper center',bbox_to_anchor=(.5,y),ncol=2)
def error(ax,point,lo,hi,y,color=BLUE,marker='o'):
    ax.plot([lo,hi],[y,y],color=color,lw=1.1);ax.plot(point,y,marker=marker,color=color,ms=4)
    ax.plot([lo,lo],[y-.055,y+.055],color=color,lw=.8);ax.plot([hi,hi],[y-.055,y+.055],color=color,lw=.8)
def table(frame,name,title,note):
    frame.to_csv(TAB/f'{name}.csv',index=False,encoding='utf-8-sig')
    css='body{max-width:1200px;margin:35px auto;font:14px/1.5 Arial;color:#222}h1{font-size:20px}table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{border-top:2px solid #333}p{font-size:12px}'
    (TAB/f'{name}.html').write_text('<!doctype html><meta charset="utf-8"><style>'+css+'</style><h1>'+html.escape(title)+'</h1>'+frame.to_html(index=False)+'<p>'+html.escape(note)+'</p>',encoding='utf-8')
def external_discrimination():
    """Existing empirical curves and scalar confidence intervals; no refit.

    Two distinct visual objects: curve axes and dedicated metric-key blocks.
    The source CIs are NOT pointwise/simultaneous curve confidence bands.
    """
    curves=pd.read_csv(OUT/'sources/EXTERNAL_BINARY_CURVES.csv')
    perf=read('BINARY_ELSA_EXTERNAL.csv')
    if set(curves.N)!={445} or set(curves.event_N)!={161}:
        raise RuntimeError('S3_DENOMINATOR_DRIFT')
    fig=plt.figure(figsize=(7.4,8.4))
    fig.text(.10,.986,'M0: current state     M1: current state + history',
             ha='left',va='top',fontsize=8)
    annotations=[];collision_checks=[]
    plot_width=.355;plot_height=plot_width*7.4/8.4
    fig.canvas.draw()
    for column,family in enumerate(('ElasticNetLogistic','XGBoostClassifier')):
        left=(.10,.59)[column]
        for row,kind in enumerate(('ROC','PR')):
            bottom=(.61,.13)[row]
            ax=fig.add_axes([left,bottom,plot_width,plot_height])
            handles=[];entries=[]
            metric='AUROC' if kind=='ROC' else 'AUPRC'
            for layer,color,style in [('M0-P',GRAY,'--'),('M1-P',BLUE,'-')]:
                data=curves[curves.model_family.eq(family)&curves.model_layer.eq(layer)&curves.curve.eq(kind)]
                if data.empty:raise RuntimeError('S3_CURVE_MISSING')
                handle,=ax.step(data.x,data.y,where='post',color=color,ls=style,lw=1.35)
                handles.append(handle)
                selected=perf[perf.model_family.eq(family)&perf.model_layer.eq(layer)&perf.metric.eq(metric)]
                if len(selected)!=1:raise RuntimeError('S3_METRIC_NOT_UNIQUE')
                result=selected.iloc[0]
                if not (0<=result.ci_lower<=result.point_estimate<=result.ci_upper<=1):
                    raise RuntimeError('S3_INVALID_METRIC_INTERVAL')
                if int(result.bootstrap_B)!=2000 or int(result.failure_replicate_N)!=0:
                    raise RuntimeError('S3_UNEXPECTED_INTERVAL_PROVENANCE')
                label=f'{layer[:2]}   {result.point_estimate:.3f} ({result.ci_lower:.3f}–{result.ci_upper:.3f})'
                entries.append(label)
                annotations.append({'panel':chr(65+row*2+column),'model_family':family,
                    'model_layer':layer,'metric':metric,'point_estimate':float(result.point_estimate),
                    'ci_lower':float(result.ci_lower),'ci_upper':float(result.ci_upper),
                    'display_label':label,'bootstrap_B':2000,'interval_scope':'conditional_on_fixed_HRS_models',
                    'new_interval_computation':False})
            if kind=='ROC':ax.plot([0,1],[0,1],ls=':',color='#aaa',lw=.8)
            else:ax.axhline(161/445,ls=':',color='#aaa',lw=.8)
            ax.set(xlim=(0,1),ylim=(0,1),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6),
                   xlabel='1 − specificity' if kind=='ROC' else 'Recall',
                   ylabel='Sensitivity' if kind=='ROC' else 'Precision')
            ax.tick_params(labelsize=8)
            ax.xaxis.label.set_size(8.5);ax.yaxis.label.set_size(8.5)
            panel(ax,chr(65+row*2+column),('Elastic net' if column==0 else 'XGBoost')+' — '+kind)
            footer=fig.add_axes([left,(.48,0.0)[row],plot_width,.067])
            footer.set_axis_off();footer.set(xlim=(0,1),ylim=(0,1))
            footer.text(0,.99,'AUROC (95% CI)' if kind=='ROC' else 'Average precision (95% CI)',
                        ha='left',va='top',fontsize=7.5,fontweight='bold')
            for k,(line,label) in enumerate(zip(handles,entries)):
                yy=(.52,.15)[k]
                footer.plot([.005,.10],[yy,yy],color=line.get_color(),ls=line.get_linestyle(),lw=1.35)
                footer.text(.14,yy,label,ha='left',va='center',fontsize=7.5)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            plot_box=ax.get_window_extent(renderer)
            for text_object in footer.texts:
                if text_object.get_window_extent(renderer).overlaps(plot_box):
                    raise RuntimeError('S3_FOOTER_OVERLAPS_CURVE_AXES')
            collision_checks.append({'panel':chr(65+row*2+column),'metric_text_curve_axes_overlap_N':0})
    if len(annotations)!=8:raise RuntimeError('S3_EXPECTED_EIGHT_METRIC_INTERVALS')
    pd.DataFrame(annotations).to_csv(QA/'S3_METRIC_LABEL_AUDIT.csv',index=False)
    pd.DataFrame(collision_checks).to_csv(QA/'S3_LAYOUT_AUDIT.csv',index=False)
    save(fig,'FigureS3_External_ROC_PR')


def figures():
    flow=pd.read_csv(OUT/'sources/COHORT_OBSERVATION.csv');temporal=read('CORRECTED_TEMPORAL_SUMMARIES.csv')
    fig=plt.figure(figsize=(7.4,5.3));grid=fig.add_gridspec(2,2,left=.11,right=.98,bottom=.12,top=.92,wspace=.78,hspace=.8,height_ratios=[1,1.1]);a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[0,1]);c=fig.add_subplot(grid[1,:])
    for i,cohort in enumerate(('HRS','ELSA')):
        q=flow[flow.cohort.eq(cohort)].set_index('metric');n=int(q.loc['M1_evaluable','N']);obs=int(q.loc['next_wave_direct_memory_observed','N'])
        a.barh(i,100,height=.4,color='#e8ebee');a.barh(i,100*obs/n,height=.4,color=BLUE)
        a.text(2,i,f'{obs:,}/{n:,} ({100*obs/n:.1f}%)',va='center',color='white',fontsize=8)
    a.set(yticks=[0,1],yticklabels=['HRS','ELSA'],xlim=(0,100),ylim=(1.65,-.65),xticks=[0,50,100],xlabel='Landmark-eligible participants (%)');a.spines['left'].set_visible(False);panel(a,'A','Direct outcome observation')
    names=['known_death_core','additional_known_death_EOL','proxy_interview','direct_interview_memory_missing','ordinary_nonresponse','status_unknown_or_unobserved'];labels=['Death: core record','Additional EOL support','Proxy interview','Direct memory missing','Ordinary nonresponse','Unknown / unobserved']
    counts=np.array([[flow[flow.cohort.eq(cohort)&flow.metric.eq(key)].N.iloc[0] for cohort in ('HRS','ELSA')] for key in names]);pct=counts/np.array([1349,643])*100
    b.imshow(pct,cmap='Greys',vmin=0,vmax=28,aspect='auto')
    for i in range(6):
        for j in range(2):b.text(j,i,f'{counts[i,j]} ({pct[i,j]:.1f}%)',ha='center',va='center',fontsize=7,color='white' if pct[i,j]>17 else '#222')
    b.set(xticks=[0,1],xticklabels=['HRS','ELSA'],yticks=range(6),yticklabels=labels);b.tick_params(length=0);panel(b,'B','Non-observation profile')
    for spine in b.spines.values():spine.set_visible(False)
    keys=['span_months','nearest_lag_months','next_interval_months'];labels=['Earlier history span','Latest earlier score to L','L to next-wave outcome']
    for i,key in enumerate(keys):
        for j,cohort in enumerate(('HRS','ELSA')):
            r=temporal[temporal.cohort.eq(cohort)&temporal.analytic_set.eq('observed')&temporal.variable.eq(key)].iloc[0];yy=i+(j-.5)*.22
            error(c,r['median'],r.Q1,r.Q3,yy,GRAY if j==0 else BLUE,'o' if j==0 else 's')
            c.text(r.Q3+3,yy,f'{r["median"]:.0f} [{r.Q1:.0f}–{r.Q3:.0f}]',va='center',fontsize=7)
    c.set_position([.29,.12,.67,.28])
    c.set(yticks=range(3),yticklabels=labels,ylim=(2.6,-.6),xlim=(0,190),xticks=[0,30,60,90,120,150,180],xlabel='Calendar months; median [interquartile range]');panel(c,'C','Measured assessment intervals')
    c.legend([Line2D([],[],marker='o',color=GRAY,ls='none'),Line2D([],[],marker='s',color=BLUE,ls='none')],['HRS','ELSA'],loc='lower right',ncol=2,fontsize=7)
    save(fig,'Figure1_Cohort_observation')
    perf=read('CONTINUOUS_ELSA_EXTERNAL.csv');cal=read('CONTINUOUS_CALIBRATION_BINS.csv');inc=read('CONTINUOUS_ELSA_INCREMENT.csv');bi=read('BINARY_INCREMENT.csv')
    fig,axes=plt.subplots(2,3,figsize=(7.4,5.5));fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.85,wspace=.4,hspace=.65)
    for j,family in enumerate(('OLS','ElasticNet','XGBoost')):
        a,b=axes[:,j];a.plot([2,17],[2,17],color='#aaa',ls=':',lw=.8)
        for layer,color,marker,ls in [('M0-P',GRAY,'o','--'),('M1-P',BLUE,'s','-')]:
            d=cal[cal.model_family.eq(family)&cal.model_layer.eq(layer)].sort_values('mean_prediction');a.plot(d.mean_prediction,d.mean_observed,color=color,marker=marker,ls=ls,ms=3)
        a.set(xlim=(2,17),ylim=(2,17),xticks=[4,8,12,16],yticks=[4,8,12,16],xlabel='Mean predicted memory');a.set_aspect('equal');a.set_ylabel('Mean observed memory' if j==0 else '');panel(a,chr(65+j),family.replace('ElasticNet','Elastic net'))
        for k,layer in enumerate(('M0-P','M1-P')):
            r=perf[perf.model_family.eq(family)&perf.model_layer.eq(layer)&perf.metric.eq('RMSE')].iloc[0];error(b,r.point_estimate,r.ci_lower,r.ci_upper,k,GRAY if k==0 else BLUE,'o' if k==0 else 's');b.text(r.point_estimate,k-.18,f'{r.point_estimate:.3f}',ha='center',fontsize=7)
        b.set(xlim=(2.55,3.2),ylim=(1.7,-.7),yticks=[0,1],yticklabels=['M0','M1'],xlabel='RMSE (memory points)');panel(b,chr(68+j),'External prediction error')
    legend(fig);save(fig,'Figure2_External_calibration')
    fig,axes=plt.subplots(2,3,figsize=(7.4,5.0));fig.subplots_adjust(left=.14,right=.98,bottom=.13,top=.87,wspace=.5,hspace=.85)
    for row,metrics in enumerate((('RMSE','MAE','R2'),('AUROC','AUPRC','Brier'))):
        data=inc if row==0 else bi[bi.cohort.eq('ELSA')];families=('OLS','ElasticNet','XGBoost') if row==0 else ('ElasticNetLogistic','XGBoostClassifier')
        for j,metric in enumerate(metrics):
            ax=axes[row,j];ax.axvline(0,color='#999',ls=':',lw=.8)
            for k,family in enumerate(families):
                r=data[data.model_family.eq(family)&data.metric.eq(metric)].iloc[0];error(ax,r.point_estimate,r.ci_lower,r.ci_upper,k,BLUE if row==0 else GRAY)
            ax.set(yticks=range(len(families)),yticklabels=['OLS','Elastic net','XGBoost'] if row==0 else ['Elastic net','XGBoost'],ylim=(len(families)-.4,-.6),xlabel='M1 − M0; '+('lower favors M1' if metric in ('RMSE','MAE','Brier') else 'higher favors M1'))
            if j:ax.set_yticklabels([])
            panel(ax,chr(65+row*3+j),metric.replace('R2','R²'));ax.locator_params(axis='x',nbins=4)
    fig.text(.14,.98,'Continuous memory',fontweight='bold',fontsize=9);fig.text(.14,.49,'Secondary decline endpoint',fontweight='bold',fontsize=9);save(fig,'Figure3_External_incremental_value')
    dca=read('BINARY_DCA.csv');fig,axes=plt.subplots(2,4,figsize=(7.4,4.8));fig.subplots_adjust(left=.09,right=.98,bottom=.12,top=.80,wspace=.48,hspace=.55)
    for j,(cohort,family) in enumerate([(c,f) for c in ('HRS','ELSA') for f in ('ElasticNetLogistic','XGBoostClassifier')]):
        d=dca[dca.cohort.eq(cohort)&dca.model_family.eq(family)].sort_values('threshold_probability');a,b=axes[:,j]
        for layer,color,ls in [('M0-P',GRAY,'--'),('M1-P',BLUE,'-')]:
            r=d[d.model_layer.eq(layer)];a.plot(r.threshold_probability,r.net_benefit,color=color,ls=ls)
        r=d[d.model_layer.eq('M0-P')];a.plot(r.threshold_probability,r.treat_all_net_benefit,color='#333',ls=':');a.axhline(0,color='#999',ls='-.',lw=.8)
        r=d[d.model_layer.eq('M1-P_minus_M0-P')];b.plot(r.threshold_probability,r.m1_minus_m0_net_benefit,color=BLUE,marker='o',ms=2);b.fill_between(r.threshold_probability,r.m1_minus_m0_ci_lower,r.m1_minus_m0_ci_upper,color=BLUE,alpha=.15);b.axhline(0,color='#999',ls=':')
        a.set_ylim(-.32,.35);b.set_ylim(-.08,.08)
        for ax in (a,b):ax.set_xlim(.1,.5);ax.set_xticks([.1,.3,.5])
        panel(a,chr(65+j),cohort+'\n'+('Elastic net' if family=='ElasticNetLogistic' else 'XGBoost'));panel(b,chr(69+j),'Paired difference');b.set_xlabel('Risk threshold')
        if j==0:a.set_ylabel('Net benefit');b.set_ylabel('Net benefit: M1 − M0')
        else:a.set_yticklabels([]);b.set_yticklabels([])
    fig.legend([Line2D([],[],color=GRAY,ls='--'),Line2D([],[],color=BLUE),Line2D([],[],color='#333',ls=':'),Line2D([],[],color='#999',ls='-.')],['M0','M1','Assess all','Assess none'],loc='upper center',bbox_to_anchor=(.5,.98),ncol=4);save(fig,'FigureS1_Decision_curves')
    sensitivity=read('CONTINUOUS_MISSINGNESS_INCREMENT.csv');fig,axes=plt.subplots(1,3,figsize=(7.4,3.4));fig.subplots_adjust(left=.15,right=.98,bottom=.17,top=.76,wspace=.47)
    scenarios=[('PRIMARY_HRS_FROZEN_IMPUTATION','Primary',GRAY,'o'),('ELSA_LOCAL_PREDICTOR_IMPUTATION','ELSA imputation',BLUE,'s'),('ELSA_COMPLETE_PREDICTOR_CASE','Complete cases',ORANGE,'^')]
    for j,metric in enumerate(('RMSE','MAE','R2')):
        ax=axes[j];ax.axvline(0,color='#999',ls=':')
        for si,(scenario,label,color,marker) in enumerate(scenarios):
            for k,family in enumerate(('OLS','ElasticNet','XGBoost')):
                r=sensitivity[sensitivity.scenario.eq(scenario)&sensitivity.model_family.eq(family)&sensitivity.metric.eq(metric)].iloc[0];error(ax,r.point_estimate,r.ci_lower,r.ci_upper,k+(si-1)*.19,color,marker)
        ax.set(yticks=range(3),yticklabels=['OLS','Elastic net','XGBoost'] if j==0 else [],ylim=(2.5,-.5),xlabel='M1 − M0');ax.locator_params(axis='x',nbins=4);panel(ax,chr(65+j),metric.replace('R2','R²'))
    fig.legend([Line2D([],[],color=c,marker=m,ls='none') for _,_,c,m in scenarios],[s[1] for s in scenarios],loc='upper center',bbox_to_anchor=(.5,.98),ncol=3);save(fig,'FigureS2_Missing_data_sensitivity')
    external_discrimination()

def tables():
    char=pd.read_csv(OUT/'sources/CHARACTERISTICS.csv');rows=[]
    labels={'age_at_L':'Age, years','sex':'Male sex','harmonized_education':'Education','memory_at_L':'Landmark memory, 0–20','self_rated_health_fair_or_worse':'Self-rated health: fair or worse','mobility_any_difficulty':'Any mobility difficulty','CESD':'CES-D symptoms, 0–8','multimorbidity_count':'Multimorbidity, 0–6','nearest_pre_cancer_memory':'Nearest earlier memory, 0–20','pre_cancer_memory_slope':'Earlier memory slope, points/month'}
    for _,r in char.iterrows():
        label=labels[r.variable]+(': '+{1:'less than upper secondary',2:'upper secondary/vocational',3:'tertiary'}[int(r.category)] if r.variable=='harmonized_education' else '');row={'Characteristic':label}
        for cohort in ('HRS','ELSA'):
            if r.summary_type=='continuous_mean_SD':
                precision=3 if r.variable=='pre_cancer_memory_slope' else 2;value=f'{r[cohort+"_mean"]:.{precision}f} ({r[cohort+"_SD"]:.{precision}f})'
            else:
                den=int(r[cohort+('_total_N' if r.variable=='harmonized_education' else '_nonmissing_N')]);num=r[cohort+'_percent']*den/100
                if abs(num-round(num))>1e-7:raise RuntimeError('CATEGORICAL_COUNT_MISMATCH')
                value=f'{round(num)}/{den} ({r[cohort+"_percent"]:.1f}%)'
            row[cohort]=value;row[cohort+' missing, n']=int(r[cohort+'_missing_N'])
        rows.append(row)
    table(pd.DataFrame(rows),'Table1_Cohort_characteristics','Table 1. Outcome-observed participant characteristics','HRS n=961; ELSA n=445. Mean (SD) among nonmissing values; categorical numerator/denominator (%). Education uses full cohort denominators; other binary characteristics use nonmissing denominators. Missing counts for education repeat across levels and must not be summed. Before imputation; no survey weighting.')
    perf,inc=read('CONTINUOUS_ELSA_EXTERNAL.csv'),read('CONTINUOUS_ELSA_INCREMENT.csv');rows=[]
    for r in inc.itertuples(index=False):
        q=perf[perf.model_family.eq(r.model_family)&perf.metric.eq(r.metric)].set_index('model_layer');rows.append({'Model':r.model_family,'Metric':r.metric,'M0':f'{q.loc["M0-P","point_estimate"]:.3f}','M1':f'{q.loc["M1-P","point_estimate"]:.3f}','M1 − M0 (95% CI)':f'{r.point_estimate:.3f} ({r.ci_lower:.3f}, {r.ci_upper:.3f})'})
    table(pd.DataFrame(rows),'Table2_External_continuous','Table 2. Continuous memory prediction in ELSA','n=445. 2000 paired bootstrap resamples conditional on locked corrected HRS models; lower RMSE/MAE or higher R² favors M1.')
    binary=read('BINARY_INCREMENT.csv');table(pd.DataFrame([{'Cohort':r.cohort,'Model':r.model_family,'Metric':r.metric,'M1 − M0 (95% CI)':f'{r.point_estimate:.4f} ({r.ci_lower:.4f}, {r.ci_upper:.4f})','N':int(r.N)} for r in binary.itertuples(index=False)]),'Table3_Binary_increment','Table 3. Secondary memory-decline prediction: increments','HRS internal averaged OOF and ELSA external fixed-model evaluations are distinct settings. AUROC/AUPRC higher or Brier lower favors M1. No between-cohort interaction test.')
    ols=json.loads((CORR/'results/OLS_HRS_INCREMENT.json').read_text());rows=[]
    for k,metric in enumerate(ols['metrics'][:3]):rows.append({'Model':'OLS','Metric':metric,'M1 − M0':f'{ols["delta"][k]:.3f}','95% CI':f'({ols["paired_CI"][0][k]:.3f}, {ols["paired_CI"][1][k]:.3f})','Uncertainty':'Paired full two-stage bootstrap'})
    for family in ('ElasticNet','XGBoost'):
        item=json.loads((CORR/f'results/{family}_HRS_INCREMENT.json').read_text())
        for metric in ('RMSE','MAE','R2'):
            low,high=item['paired_conditional_CI'][metric];rows.append({'Model':family,'Metric':metric,'M1 − M0':f'{item["delta_M1_minus_M0"][metric]:.3f}','95% CI':f'({low:.3f}, {high:.3f})','Uncertainty':'Conditional averaged OOF bootstrap'})
    table(pd.DataFrame(rows),'TableS1_Internal_increment','Supplementary Table S1. HRS continuous increments','n=961. OLS: outer2000 × inner1000 paired resamples of the full optimism-corrected estimator. EN/XGBoost:1000 paired resamples conditional on averaged OOF predictions. Corrected estimates replace historical internal intervals.')
    internal=[];all_increments=[]
    for r in read('OLS_HRS_INTERNAL.csv').itertuples(index=False):internal.append({'model_family':'OLS','model_layer':r.layer,'metric':r.metric,'N':int(r.N),'point_estimate':r.point_estimate,'ci_lower':r.ci_lower,'ci_upper':r.ci_upper,'uncertainty':'paired_two_stage'})
    for k,metric in enumerate(ols['metrics']):all_increments.append({'model_family':'OLS','metric':metric,'N':961,'point_estimate':ols['delta'][k],'ci_lower':ols['paired_CI'][0][k],'ci_upper':ols['paired_CI'][1][k],'uncertainty':'paired_two_stage'})
    for family in ('ElasticNet','XGBoost'):
        f=read(f'{family}_HRS_INTERNAL.csv');item=json.loads((CORR/f'results/{family}_HRS_INCREMENT.json').read_text())
        for r in f[f.record_type.eq('oof_summary')].itertuples(index=False):internal.append({'model_family':family,'model_layer':r.model_layer,'metric':r.metric,'N':int(r.N),'point_estimate':r.point_estimate,'ci_lower':r.ci_lower,'ci_upper':r.ci_upper,'uncertainty':'conditional_averaged_OOF'})
        for metric,value in item['delta_M1_minus_M0'].items():
            lo,hi=item['paired_conditional_CI'][metric];all_increments.append({'model_family':family,'metric':metric,'N':961,'point_estimate':value,'ci_lower':lo,'ci_upper':hi,'uncertainty':'conditional_averaged_OOF'})
    table(pd.DataFrame(internal),'TableS15_Internal_performance','Supplementary Table S15. All internal continuous performance metrics','All five metrics, both information sets and all three families. OLS and machine-learning uncertainty targets differ as stated in Supplementary Methods.')
    table(pd.DataFrame(all_increments),'TableS16_Internal_all_increments','Supplementary Table S16. All internal continuous increments','M1−M0 for all five metrics; calibration differences are descriptive diagnostics, without multiplicity adjustment.')
    mapping=[('CONTINUOUS_ELSA_EXTERNAL.csv','TableS2_External_performance'),('CONTINUOUS_CALIBRATION_BINS.csv','TableS3_Calibration_bins'),('ELSA_MISSINGNESS.csv','TableS4_Missingness'),('ATTRITION_WEIGHT_DIAGNOSTICS.csv','TableS5_Observation_weights'),('BINARY_DCA.csv','TableS6_DCA_source'),('ATTRITION_WEIGHTED_SENSITIVITY.csv','TableS8_Weighted_sensitivity'),('BINARY_ELSA_EXTERNAL.csv','TableS10_External_binary'),('BINARY_HRS_INTERNAL.csv','TableS11_Internal_binary'),('CORRECTED_TEMPORAL_SUMMARIES.csv','TableS12_Temporal_information'),('CONTINUOUS_MISSINGNESS_SENSITIVITY.csv','TableS13_Missingness_performance'),('CONTINUOUS_MISSINGNESS_INCREMENT.csv','TableS14_Missingness_increment')]
    for source,name in mapping:table(read(source),name,name.replace('_',' '),'Corrected aggregate source: '+source+'. See Supplementary Methods for analysis populations, definitions and uncertainty. No participant records are included.')
    for source,name in [('THRESHOLD_EQUIVALENCE.csv','TableS7_Threshold_equivalence'),('COHORT_OBSERVATION.csv','TableS9_Cohort_flow')]:table(pd.read_csv(OUT/'sources'/source),name,name.replace('_',' '),'New descriptive audit using the corrected cohort and the unchanged original endpoint/observation definitions; no model refit.')
    ess=read('ATTRITION_WEIGHT_DIAGNOSTICS.csv')[['cohort','weight_scheme','observed_N','effective_sample_size','ESS_fraction_of_observed']];ess['effective_sample_size']=ess.effective_sample_size.round(1);ess['ESS_fraction_of_observed']=(ess.ESS_fraction_of_observed*100).round(1);ess=ess.rename(columns={'ESS_fraction_of_observed':'ESS % of observed N'})
    table(ess,'TableS5a_ESS_display','Supplementary Table S5a. Observation-weight effective sample size','ESS as percentage of observed N. HRS weighted predictions are apparent fitted-model sensitivity results; ELSA predictions are external. ESS does not establish removal of selection bias.')
if __name__=='__main__':
    figures();tables();pd.DataFrame(CHECKS).to_csv(QA/'FIGURE_LAYOUT_QA.csv',index=False);print('V4_DISPLAYS_COMPLETE|FIGURES=6')
