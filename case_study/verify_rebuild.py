"""READ-ONLY check: rebuild 2025 features/labels/text windows from the raw caches in memory and re-run the 7 frozen
models; compare with data/processed/test*.parquet and results/final_test_predictions.csv. Writes nothing.
    python case_study/verify_rebuild.py
"""
import sys, numpy as np, polars as pl, torch
sys.path.insert(0,'.')
torch.set_num_threads(2)
from pathlib import Path
from src.data_loader import load_historical_player_stats, load_schedules_cached, pbp_cache_path
from src.preprocessing import prepare_dataset, chronological_split
from src.feature_engineering import FEATURE_COLUMNS
from src import text_features as tf
from src.final_evaluation import FinalPaths, load_frozen_models, load_test_data
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_width_chars(300)

# --- 1. rebuild features + labels from the raw cache (in memory only)
seasons=[2022,2023,2024,2025]
stats=load_historical_player_stats(seasons); sched=load_schedules_cached(seasons)
full,report,_=prepare_dataset(stats,sched,verify_leakage=False)
splits=chronological_split(full)
test_saved=pl.read_parquet('data/processed/test.parquet')
t=splits['test']
print('rebuilt test rows',t.height,'saved',test_saved.height)
keys=['player_id','game_id']
cols=FEATURE_COLUMNS+['role_label','next_game_opportunities','role_threshold']
j=t.select(keys+cols).join(test_saved.select(keys+cols),on=keys,suffix='_s')
bad=0
for c in cols:
    d=j.filter(~pl.col(c).eq_missing(pl.col(c+'_s')))
    if d.height: print('DIFF',c,d.height); bad+=d.height
print('feature/label rebuild mismatches:',bad,'rows joined',j.height)

# --- 2. rebuild the text window from cached pbp and compare to the saved text_test
pbp=pl.concat([pl.read_parquet(pbp_cache_path(s)) for s in seasons],how='diagonal_relaxed')
plays=tf.build_player_plays(pbp)
valid=full.select('player_id','game_id')
docs,info=tf.build_player_game_documents(plays,valid)
win=tf.add_window_documents(full,docs)
text_saved=pl.read_parquet('data/processed/text_test.parquet')
jj=win.join(text_saved.select(keys+['text']),on=keys,suffix='_s')
print('text windows compared',jj.height,'text mismatches',jj.filter(pl.col('text')!=pl.col('text_s')).height)

# --- 3. re-run the 7 frozen models on the saved test frame; compare with results/final_test_predictions.csv
paths=FinalPaths()
test,_=load_test_data(paths,None)
models=load_frozen_models(paths)
csv=pl.read_csv('results/final_test_predictions.csv')
assert csv.select(keys).rows()==test.select(keys).rows()
maxdiff=0; mism=0
with torch.no_grad():
    for k,m in models.items():
        lab,pr=m.predict(test)
        mism+=int((np.asarray(lab)!=csv[f'pred_{k}'].to_numpy()).sum())
        for i,L in enumerate(['Decreasing','Stable','Increasing']):
            maxdiff=max(maxdiff,float(np.abs(pr[:,i]-csv[f'p_{k}_{L}'].to_numpy()).max()))
print('label mismatches vs saved CSV:',mism,'max |prob diff|:',maxdiff)
