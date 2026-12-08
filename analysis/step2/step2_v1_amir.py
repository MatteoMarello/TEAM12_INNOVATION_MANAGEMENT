"""Team 12, adapted from Prof. Ascione's tutorial 1/11 (blob 02b8985...)."""
import json, re, zipfile, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import homogeneity_completeness_v_measure
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
OUT=ROOT/'outputs_v1'
MIN,MAX,LAST,SPLIT,W= [CFG[x] for x in ('year_min','year_max','last_complete_year','split_year','window')]
PAST=(LAST-9,LAST-5); RECENT=(LAST-4,LAST)
LEGAL=set('INC INCORPORATED CORP CORPORATION CO COMPANY LTD LIMITED LLC LP PLC GMBH AG KG MBH SE SA SAS SPA SRL BV NV AB AS ASA OY OYJ KK KABUSHIKI KAISHA LTDA PTY THE AKTIENGESELLSCHAFT GESELLSCHAFT'.split())

def clean_name(s,method='dictionary'):
    if pd.isna(s) or not str(s).strip(): return ''
    s=str(s)
    if method=='first_token': return clean_name(s,'dotted').split()[0]
    if method=='psn': return s.strip()
    if method=='cleanco':
        from cleanco import basename
        s=basename(s)
    if method=='dotted':
        s=unicodedata.normalize('NFKD',s.upper()); s=''.join(c for c in s if not unicodedata.combining(c))
        s=re.sub(r'\b(?:[A-Z]\.\s*){2,}[A-Z]?\.?',lambda m:re.sub('[^A-Z]','',m.group())+' ',s)
    words=re.sub('[^A-Z0-9 ]',' ',s.upper()).split()
    while words and words[-1] in LEGAL: words.pop()
    while words and words[0] in LEGAL: words.pop(0)
    return ' '.join(words) or s.strip()

def pair_metrics(g,p):
    d=pd.DataFrame({'g':g,'p':p}); pairs=lambda a:int(((a*(a-1))//2).sum())
    tp=pairs(d.groupby(['g','p']).size()); pp=pairs(d.groupby('p').size()); gp=pairs(d.groupby('g').size())
    pr=tp/pp if pp else 1.; rec=tp/gp if gp else np.nan
    h,c,v=homogeneity_completeness_v_measure(g,p)
    return dict(groups=d.p.nunique(),TP=tp,FP=pp-tp,FN=gp-tp,precision=pr,recall=rec,F1=2*pr*rec/(pr+rec) if pr+rec else 0.,homogeneity=h,completeness=c,V_measure=v)

def gold_benchmark(path):
    gold=pd.read_csv(path).dropna(subset=['Group','comp']); rows=[]
    for method in ('psn','dictionary','dotted','cleanco','first_token'):
        try: pred=gold.comp.map(lambda s:clean_name(s,method))
        except ImportError: print('cleanco unavailable: install it to include method B'); continue
        rows.append(dict(method=method,n_names=len(gold),gold_groups=gold.Group.nunique(),**pair_metrics(gold.Group,pred)))
    d=pd.DataFrame(rows); d.to_csv(OUT/'name_benchmark.csv',index=False); return d

def load_families(path):
    cols=['docdb_family_id','final_label','p_relevant','family_earliest_filing_year','cpc_codes']
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z: d=pd.read_csv(z.open('PROD_RELEVANT_CORE_ENABLING_PRIMARY.csv'),usecols=cols)
    else: d=pd.read_csv(path,usecols=cols)
    assert d.docdb_family_id.is_unique and d.final_label.isin(['CORE','ENABLING']).all()
    return d.rename(columns={'docdb_family_id':'unit_id','family_earliest_filing_year':'year'})

def subfield(s):
    m=re.fullmatch(r'([A-HY]\d{2}[A-Z]\d+)/(\d{2,})',s)
    return f'{m[1]}/{m[2][:2]}' if m else None

def subfields(families,cpc=None,out=OUT):
    out.mkdir(exist_ok=True,parents=True)
    if cpc is None:
        cpc=families[['unit_id','cpc_codes']].assign(cpc=lambda x:x.cpc_codes.fillna('').str.split('|')).explode('cpc')[['unit_id','cpc']]
    cpc=cpc[['unit_id','cpc']].copy(); cpc['cpc']=cpc.cpc.fillna('').str.upper().str.replace(r'\s+','',regex=True)
    prefixes=tuple(set(CFG['direct']+CFG['broad']+CFG['grid']))
    cpc['subfield']=cpc.cpc.map(subfield)
    valid=cpc[cpc.subfield.notna()]; selected=valid[valid.cpc.str.startswith(prefixes)].copy()
    # Auxiliary tags kept in full table; separate substantive ranking.
    selected['auxiliary']=selected.subfield.str.startswith('Y') | selected.subfield.str.extract(r'^[A-Z]\d{2}[A-Z](\d+)/')[0].astype(int).ge(2000)
    tables=[]; coverage=[]; top=[]
    for scenario,f in [('primary',families),('core',families[families.final_label=='CORE']),('high_probability',families[families.p_relevant>=.9])]:
        f=f[f.year.between(MIN,MAX)]; links=selected.merge(f[['unit_id','year']],on='unit_id').drop_duplicates(['unit_id','subfield'])
        for period,(a,b) in [('past',PAST),('recent',RECENT)]:
            ids=f.loc[f.year.between(a,b),'unit_id']; coverage.append(dict(scenario=scenario,period=period,families=len(ids),any_cpc=valid.unit_id[valid.unit_id.isin(ids)].nunique(),in_scope_cpc=links.unit_id[links.unit_id.isin(ids)].nunique()))
        p=links[links.year.between(*PAST)].groupby('subfield').unit_id.nunique(); r=links[links.year.between(*RECENT)].groupby('subfield').unit_id.nunique()
        t=pd.concat([p.rename('past'),r.rename('recent')],axis=1).fillna(0).astype(int).reset_index()
        t['growth_pct']=100*(t.recent/t.past.replace(0,np.nan)-1); t['emerged']=t.past.eq(0)&t.recent.gt(0)
        t['share_change_pp']=100*(t.recent/max(1,f.year.between(*RECENT).sum())-t.past/max(1,f.year.between(*PAST).sum()))
        t['auxiliary']=t.subfield.str.startswith('Y') | t.subfield.str.extract(r'^[A-Z]\d{2}[A-Z](\d+)/')[0].astype(int).ge(2000)
        eligible=t[t.past.gt(0)]; median=eligible.recent.median()
        t['tutorial_eligible']=t.past.gt(0)&t.recent.ge(median); t['scenario']=scenario
        tables.append(t.sort_values('recent',ascending=False)); top.append(t[t.tutorial_eligible].nlargest(3,'growth_pct').assign(ranking='tutorial_all'))
        substantive=t[~t.auxiliary & t.past.ge(20)&t.recent.ge(20)]; top.append(substantive[substantive.recent.ge(substantive.recent.median())].nlargest(3,'growth_pct').assign(ranking='substantive_min20'))
        if scenario=='primary':
            for name,plot in [('tutorial',eligible),('substantive',substantive)]:
                fig,ax=plt.subplots(figsize=(11,6)); ax.scatter(plot.recent,plot.growth_pct,alpha=.55,s=30); ax.axhline(0,color='grey',lw=.8)
                annot=pd.concat([plot.nlargest(7,'recent'),plot[plot.recent.ge(plot.recent.median())].nlargest(5,'growth_pct')]).drop_duplicates('subfield')
                for _,x in annot.iterrows(): ax.annotate(x.subfield,(x.recent,x.growth_pct),xytext=(4,4),textcoords='offset points',fontsize=8)
                ax.set(xscale='linear' if name=='tutorial' else 'log',xlabel=f'Families {RECENT[0]}–{RECENT[1]}',ylabel=f'Growth vs {PAST[0]}–{PAST[1]}',title=f'Utility-scale storage: CPC subfields ({name})'); ax.yaxis.set_major_formatter(PercentFormatter(100)); fig.tight_layout(); fig.savefig(out/f'growth_{name}.png',dpi=180); plt.close(fig)
    all_=pd.concat(tables,ignore_index=True); all_.to_csv(out/'subfield_growth.csv',index=False); pd.DataFrame(coverage).to_csv(out/'subfield_coverage.csv',index=False); top=pd.concat(top,ignore_index=True); top.to_csv(out/'fastest_subfields.csv',index=False); return all_,top,pd.DataFrame(coverage)

def applicant_type(s):
    s=str(s).upper()
    for k,v in [('UNIVERSITY','university'),('COMPANY','firm'),('GOV','government / non-profit'),('HOSPITAL','hospital'),('INDIVIDUAL','individual')]:
        if k in s:return v
    return 'unknown'

def mode_known(s,unknown=''):
    s=s.dropna().astype(str); s=s[~s.isin(['', 'unknown'])]; return s.value_counts().sort_index().idxmax() if len(s) else unknown

def prepare(raw,first,families,mapping=None,method=CFG['name_method']):
    raw=raw.merge(families[['unit_id','year']],on='unit_id',how='inner',validate='many_to_one'); raw=raw[raw.year.between(1900,MAX)].copy()
    raw['applicant']=raw.psn_name.map(lambda s:clean_name(s,method))
    # Never collapse all unknown owners into one; PSN IDs fallback, otherwise exclude.
    mask=raw.applicant.eq('')&raw.psn_id.fillna(0).gt(0); raw.loc[mask,'applicant']='PSN:'+raw.loc[mask,'psn_id'].astype(int).astype(str)
    raw=raw[raw.applicant.ne('')].copy()
    if mapping is not None:
        assert mapping.psn_name.is_unique
        manual=raw.psn_name.map(mapping.set_index('psn_name').applicant); raw['applicant']=manual.where(manual.notna()&manual.ne(''),raw.applicant)
    raw['type']=raw.psn_sector.map(applicant_type); raw['ctry']=raw.ctry.fillna('').str.strip()
    meta=raw.drop_duplicates(['unit_id','applicant','ctry']).groupby('applicant').ctry.agg(mode_known).rename('country').to_frame()
    meta['type']=raw.drop_duplicates(['unit_id','applicant','type']).groupby('applicant').type.agg(lambda x:mode_known(x,'unknown'))
    hist=raw[['psn_id','applicant']].drop_duplicates().merge(first,on='psn_id',how='left'); hist['first_patent_year']=pd.to_numeric(hist.first_patent_year,errors='coerce'); hist.loc[~hist.first_patent_year.between(1900,MAX),'first_patent_year']=np.nan
    ever=hist.groupby('applicant').first_patent_year.min(); missing=hist.groupby('applicant').first_patent_year.apply(lambda s:s.isna().any()); ever=ever.mask(missing)
    links=raw[['unit_id','year','applicant']].drop_duplicates(['unit_id','applicant']).merge(meta,on='applicant'); review=raw.groupby(['psn_name','psn_id','applicant'],dropna=False).unit_id.nunique().rename('family_count').reset_index().sort_values('family_count',ascending=False); review.to_csv(OUT/'applicant_mapping_review.csv',index=False)
    return links,ever

def lorenz(x):
    x=np.sort(np.asarray(x,float)); return np.arange(len(x)+1)/len(x), np.r_[0,np.cumsum(x)/x.sum()]

def measures(x):
    x=np.asarray(x,float); x=x[x>0]
    if not len(x):return dict(applicants=0,credits=0,HH=np.nan,**{k:np.nan for k in ['CR4_pct','CR8_pct','effective_n','CV','Gini','Lotka_L','Lotka_p','Lotka_R2']})
    s=np.sort(x/x.sum())[::-1]; hh=(s*s).sum(); a,b=lorenz(x); f=pd.Series(x).value_counts().sort_index(); l=p=r2=np.nan
    if len(f)>=3 and np.allclose(x,np.round(x)):
        fit=stats.linregress(np.log(f.index),np.log(f.values)); l,p,r2=fit.slope,fit.pvalue,fit.rvalue**2
    return dict(applicants=len(x),credits=x.sum(),HH=hh,CR4_pct=100*s[:4].sum(),CR8_pct=100*s[:8].sum(),effective_n=1/hh,CV=x.std(ddof=1)/x.mean() if len(x)>1 else np.nan,Gini=1-2*np.sum(np.diff(a)*(b[1:]+b[:-1])/2),Lotka_L=l,Lotka_p=p,Lotka_R2=r2)

def credits(links,fractional=False):
    l=links.drop_duplicates(['unit_id','applicant']).copy(); l['weight']=1/l.groupby('unit_id').unit_id.transform('size') if fractional else 1.; return l.groupby('applicant').weight.sum()

def company_analysis(families,links,ever,out=OUT):
    out.mkdir(exist_ok=True,parents=True); complete=links[links.year.between(MIN,LAST)]; visible=links[links.year.between(1900,MAX)]; sector_first=visible.groupby('applicant').year.min(); sector_last=visible.groupby('applicant').year.max(); rows=[]; windows=[]
    for method in ['full','fractional']:
        frac=method=='fractional'; rows.append(dict(method=method,**measures(credits(complete,frac))))
        for end in range(MIN+W-1,LAST+1):
            z=complete[complete.year.between(end-W+1,end)]; windows.append(dict(method=method,start=end-W+1,end=end,**measures(credits(z,frac))))
    pd.DataFrame(rows).to_csv(out/'sector_concentration.csv',index=False); win=pd.DataFrame(windows); win.to_csv(out/'concentration_rolling.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(13,4));
    for method,z in win.groupby('method'):
        for a,key in zip(ax,['HH','CR4_pct','effective_n']): a.plot(z.end,z[key],label=method); a.set(title=key,xlabel='Window ending year')
    ax[0].legend(); fig.tight_layout(); fig.savefig(out/'concentration_rolling.png',dpi=160); plt.close(fig)
    g=complete.groupby('applicant'); top=g.unit_id.nunique().rename('families_complete').to_frame(); top['country']=g.country.first(); top['type']=g.type.first(); top['families_since_split']=complete[complete.year.ge(SPLIT)].groupby('applicant').unit_id.nunique().reindex(top.index,fill_value=0); top['first_sector_year']=sector_first; top['last_sector_year']=sector_last; top['first_patent_ever']=ever; top['status']=np.where(top.first_sector_year<SPLIT,'incumbent','entrant'); top['fractional_families']=credits(complete,True); top=top.sort_values('families_complete',ascending=False); top.to_csv(out/'top_applicants_all.csv'); top.head(CFG['top_n']).to_csv(out/'top15_applicants.csv'); top[top.type.eq('firm')].head(CFG['top_n']).to_csv(out/'top15_firms.csv')
    # Entrants' family share conditional on known applicants; report coverage against full sector.
    active=complete[['applicant','year']].drop_duplicates(); active['new_sector']=active.year.eq(active.applicant.map(sector_first)); active['new_patenting']=active.year.eq(active.applicant.map(ever)); active['first_ever_known']=active.applicant.map(ever).notna(); active['last_observed']=active.year.eq(active.applicant.map(sector_last))
    entry=active.groupby('year').agg(active_applicants=('applicant','size'),new_to_sector=('new_sector','sum'),new_to_patenting=('new_patenting','sum'),first_ever_known=('first_ever_known','sum'),leaving=('last_observed','sum'))
    entry['disappearance_pct']=100*entry.leaving/entry.active_applicants; entry.loc[entry.index>LAST-3,['leaving','disappearance_pct']]=np.nan
    entry['entrants_family_share_pct']=100*complete.assign(new=complete.year.eq(complete.applicant.map(sector_first))).groupby(['year','unit_id']).new.any().groupby('year').mean(); entry['families_with_applicant']=complete.groupby('year').unit_id.nunique(); entry['all_families']=families[families.year.between(MIN,LAST)].groupby('year').unit_id.nunique(); entry['applicant_coverage_pct']=100*entry.families_with_applicant/entry.all_families; entry.to_csv(out/'entry_exit.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,4)); entry[['active_applicants','new_to_sector','new_to_patenting']].plot(ax=ax[0]); entry[['entrants_family_share_pct','disappearance_pct']].plot(ax=ax[1]); ax[1].set_ylim(0,100); fig.tight_layout(); fig.savefig(out/'entry_exit.png',dpi=160); plt.close(fig)
    # Country extension of tutorial section 4: firms only, full counting, same sector.
    firm=complete[complete.type.eq('firm')&complete.country.ne('')]; countries=[]; lotka_rows=[]; fig,ax=plt.subplots(figsize=(6,6)); ax.plot([0,1],[0,1],ls='--',color='grey')
    for country,z in firm.groupby('country'):
        x=credits(z); m=measures(x); countries.append(dict(country=country,unique_families=z.unit_id.nunique(),mean=x.mean(),median=x.median(),minimum=x.min(),maximum=x.max(),**m)); f=x.value_counts().sort_index(); lotka_rows.extend(dict(country=country,n=n,observed=v,predicted=f.get(1,0)/n**2) for n,v in f.items())
    c=pd.DataFrame(countries); c.to_csv(out/'country_concentration.csv',index=False); pd.DataFrame(lotka_rows).to_csv(out/'lotka_observed_expected.csv',index=False)
    if not c.empty and c.applicants.ge(CFG['min_country_firms']).any():
        c=c[c.applicants.ge(CFG['min_country_firms'])].set_index('country'); names=['CV','CR4_pct','CR8_pct','HH','Lotka_L','Gini']; score=c[names].copy(); score.Lotka_L=-score.Lotka_L.abs(); rank=score.rank(ascending=False); rank.to_csv(out/'country_ranks.csv'); tau=score.corr(method='kendall'); tau.to_csv(out/'kendall_tau_b.csv'); pval=pd.DataFrame({a:{b:stats.kendalltau(score[a],score[b],nan_policy='omit').pvalue for b in names} for a in names}); pval.to_csv(out/'kendall_pvalues.csv'); xy=pd.DataFrame({'effective_size_rank':rank[['CR4_pct','CR8_pct','HH','Lotka_L']].mean(axis=1,skipna=False),'homogeneity_rank':rank[['CV','Gini']].mean(axis=1,skipna=False)}).dropna(); xy.to_csv(out/'country_two_dimensions.csv'); f2,a2=plt.subplots(figsize=(7,5)); a2.scatter(xy.effective_size_rank,xy.homogeneity_rank); a2.set(xlabel='Effective size rank (higher = more significant firms)',ylabel='Homogeneity rank (higher = more similar firms)');
        for k,r in xy.iterrows(): a2.annotate(k,(r.iloc[0],r.iloc[1]),fontsize=8)
        f2.tight_layout(); f2.savefig(out/'country_rank_map.png',dpi=160); plt.close(f2)
        for country in c.nlargest(5,'unique_families').index:
            a,b=lorenz(credits(firm[firm.country.eq(country)])); ax.plot(a,b,label=country)
    if len(complete):
        a,b=lorenz(credits(complete)); ax.plot(a,b,label='All applicants',lw=2,color='black')
    ax.set(xlabel='Cumulative applicants / firms',ylabel='Cumulative family credits'); ax.legend(); fig.tight_layout(); fig.savefig(out/'lorenz.png',dpi=160); plt.close(fig)
    return top,win,entry

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('--applicants'); p.add_argument('--first'); p.add_argument('--family-meta'); p.add_argument('--cpc'); p.add_argument('--gold'); p.add_argument('--mapping'); a=p.parse_args(); f=load_families(a.dataset)
    if a.family_meta:
        m=pd.read_csv(a.family_meta); assert m.unit_id.is_unique; f=f.drop(columns='year').merge(m[['unit_id','year']],on='unit_id',how='left',validate='one_to_one'); print('Families without PROD PI year:', f.year.isna().sum())
    all_,top,cov=subfields(f,pd.read_csv(a.cpc) if a.cpc else None); print(top[['scenario','ranking','subfield','past','recent','growth_pct']].to_string(index=False)); print(cov.to_string(index=False))
    if a.gold: print(gold_benchmark(a.gold))
    if a.applicants and a.first and a.family_meta:
        links,ever=prepare(pd.read_csv(a.applicants),pd.read_csv(a.first),f,pd.read_csv(a.mapping) if a.mapping else None); company_analysis(f,links,ever)
    else: print('Company analysis pending: PROD family metadata, applicants and first-ever exports required.')
