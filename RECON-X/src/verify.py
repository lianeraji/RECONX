"""Verify records with Python 3 standard library only. Does not train a model."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev, pstdev

ROOT = Path(__file__).resolve().parent
def read(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def values(group,name):
    return [float(r[name]) for r in group]
def same(x,y):
    if not math.isclose(x,y,abs_tol=0.000003,rel_tol=0.000003):
        raise ValueError((x,y))
def require(x,msg):
    if not x: raise ValueError(msg)

def main():
    trial=read('baseline_trials.csv')
    require(len(trial)==800,'expected five rows per trial')
    for condition in ['clean','fault','excl','excl_alt','skip_clean']:
        g=[r for r in trial if r['condition']==condition]
        require(len(g)==160 and len({r['seed'] for r in g})==160,'trials')
        x=values(g,'nre')
        print('Original', condition, 'mean NRE %.6f, population SD %.6f, mean r %.6f' %
              (fmean(x),pstdev(x),fmean(values(g,'correlation'))))
    s = json.loads((ROOT/'summary.json').read_text())
    h = read('heldout.csv')
    challenge = read('challenge.csv')
    healthy = [r for r in h if int(r['actual']) == 0]
    faulty = [r for r in h if int(r['actual']) != 0]
    ids = [r['scene'] for r in healthy]
    require(len(ids)==len(set(ids))==480,'test IDs')
    for cases in [faulty,challenge]:
        require(ids==[r['scene'] for r in cases], 'unpaired test IDs')
    require(s['split']==[1920,288,480],'unexpected split')
    for e in range(1,17):
        for fault in ['noise','attenuation','open']:
            require(sum(r['fault_class']==fault and int(r['actual'])==e
                        for r in faulty)==10,'unbalanced test')
    for col,name in [('rule','rule'), ('network','network'), ('selected','combined')]:
        correct = sum(r[col] == r['actual'] for r in faulty)
        missed = sum(int(r[col]) == 0 for r in faulty)
        wrong = len(faulty) - correct - missed
        false = sum(int(r[col]) != 0 for r in healthy)
        by = [sum(r[col] == r['actual'] and r['fault_class']==k for r in faulty)
              for k in ['noise','attenuation','open']]
        want = s[name]
        require([correct,missed,wrong,false,by]==[want['correct'],want['missed'],
            want['wrong_id'],want['false_positive'],want['by_fault']], 'counts: '+name)
        print(name, 'correct / missed / wrong / false:',correct,missed,wrong,false,
              '| by type:',by)
    for key,name in [('fixed_nre','combined_fixed'),('rule_gn','combined_rules_gn'),
                     ('selected_gn','combined_selected_gn'),('selected_ai','combined_selected_ai'),
                     ('display_nre','combined_display')]:
        x=values(h,key)
        for a,b in zip([fmean(x),stdev(x),median(x)],s[name]): same(a,b)
        print(key, 'mean %.6f, sample SD %.6f'%(fmean(x),stdev(x)))
    for r in h + challenge:
        flag = float(r['relative_residual']) > s['consistency_limit']
        require(int(r['flag'])==flag,'trust flag')
        if 'display_nre' in r:
            same(float(r['display_nre']),float(r['selected_gn' if flag else 'selected_ai']))
    for name,group in [('flag_healthy',healthy),('flag_bad',faulty),('flag_third',challenge)]:
        require(sum(values(group,'flag'))==s[name],name)
    worse=[r for r in challenge if float(r['ai_nre'])>float(r['gn_nre'])]
    passed=sum(int(r['flag'])==0 for r in worse)
    require((len(worse),passed)==(s['worse_third'],s['worse_passed']),'challenge')
    print('Challenge: higher AI error',len(worse),'of',len(challenge),
          '| passed among those',passed)
    missed=[r for r in faulty if r['selected']!=r['actual']]
    print('Incorrect IDs or misses also flagged by voltage check:',
          sum(int(r['flag']) for r in missed),'of',len(missed))
    # The complete rerun also includes row-level image statistics.
    # analyze.py regenerates both metrics files from the stored images.
    if (ROOT/'image_metrics.csv').exists() and (ROOT/'metrics.json').exists():
        image=read('image_metrics.csv')
        stats=json.loads((ROOT/'metrics.json').read_text())['metrics']
        for name,expected in stats.items():
            rows=[r for r in image if r['condition']==name]
            require(len(rows)==(960 if name.startswith('all_') else 480),'wrong image count')
            x=values(rows,'nre')
            got=[fmean(x),stdev(x),fmean(values(rows,'correlation')),
                 fmean(values(rows,'left_error_pp'))]
            for u,v in zip(got,expected): same(u,v)
            print(name,'mean NRE %.3f, SD %.3f, r %.3f, L-R %.2f'%tuple(got))
    print('PASS: 480 healthy/faulty pairs, 480 additional challenge frames.')
    print('Checks stored results only. Use analyze.py to verify images.')
if __name__ == '__main__': main()
