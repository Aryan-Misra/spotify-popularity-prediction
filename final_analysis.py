# CMSC 535 final project: What makes a song popular?
# One script makes every number (results.json) and figure in the final report from the raw CSV.
#
#   py final_analysis.py            (about an hour on 16 threads; nested CV results are cached in cache/)
#
# Data: data/spotify_tracks.csv (Hugging Face: maharshipandya/spotify-tracks-dataset, 114,000 rows)
# Steps: cleaning -> EDA -> H1-H3 tests -> chi-square tables -> explicit within genres -> grouped dev/test split
#        -> feature engineering and selection -> nested CV tuning (H4) -> one final test-set check
#        -> regression of the 0-100 score -> per-genre error analysis -> figures

import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, precision_recall_curve, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = 'data/spotify_tracks.csv'
SEED = 0
ALPHA = 0.05
N_ITER = 8                      # random-search candidates per tree model
FEATS = ['danceability', 'energy', 'valence', 'tempo', 'loudness', 'speechiness',
         'acousticness', 'instrumentalness', 'liveness', 'duration_ms']
AUDIO = FEATS + ['mode', 'key', 'time_signature', 'explicit']
STUDY_GENRES = ['pop', 'rock', 'hip-hop', 'country', 'classical', 'jazz', 'edm', 'r-n-b', 'latin', 'metal']
os.makedirs('cache', exist_ok=True)
os.makedirs('figures', exist_ok=True)
R = {}
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def cohen_d(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled


def cached(name, fn):
    path = f'cache/{name}.pkl'
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    out = fn()
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


# ================================================================ 1. cleaning
raw = pd.read_csv(DATA).drop(columns=['Unnamed: 0'])
R['raw_rows'] = len(raw)
df = raw.dropna().copy()
R['rows_after_na'] = len(df)
R['unique_ids'] = int(df.track_id.nunique())
R['rows_sharing_id'] = int(df.duplicated('track_id', keep=False).sum())
R['tracks_multi_genre_ids'] = int((df.groupby('track_id').size() > 1).sum())

# a song = name + artists; keep its most popular release and give it every genre any release was listed under
song_key = ['track_name', 'artists']
genres_of_song = df.groupby(song_key).track_genre.agg(lambda s: sorted(set(s)))
tracks = (df.sort_values('popularity', ascending=False, kind='stable')
          .drop_duplicates(song_key).set_index(song_key))
tracks['genres'] = genres_of_song
tracks = tracks.reset_index().drop(columns=['track_genre'])
tracks['first_artist'] = tracks.artists.str.split(';').str[0]
tracks['explicit'] = tracks.explicit.astype(bool)
R['songs'] = len(tracks)
R['extra_release_rows'] = R['unique_ids'] - len(tracks)
R['artists'] = int(tracks.first_artist.nunique())
R['max_genres'] = int(tracks.genres.map(len).max())

pairs = tracks.explode('genres').rename(columns={'genres': 'genre'})
R['pairs'] = len(pairs)

q75 = tracks.popularity.quantile(0.75)
tracks['popular'] = (tracks.popularity >= q75).astype(int)
R['threshold'] = float(q75)
R['positive_rate'] = float(tracks.popular.mean())
R['pop_mean'], R['pop_median'], R['pop_sd'] = [float(x) for x in
                                               (tracks.popularity.mean(), tracks.popularity.median(), tracks.popularity.std())]
R['pop_zero_share'] = float((tracks.popularity == 0).mean())
log('cleaned', len(tracks), 'songs')

# ================================================================ 2. H1
rows, within = [], {}
sub = tracks[tracks.popularity > 0]
for f in FEATS:
    rho, p = stats.spearmanr(tracks[f], tracks.popularity)
    rho0, _ = stats.spearmanr(sub[f], sub.popularity)
    rows.append((f, rho, p, rho0))
h1 = pd.DataFrame(rows, columns=['feature', 'rho', 'p', 'rho_no_zero'])
h1['p_holm'] = holm(h1.p)
h1 = h1.reindex(h1.rho.abs().sort_values(ascending=False).index)
R['h1'] = h1.to_dict('records')

for g in STUDY_GENRES:
    s = pairs[pairs.genre == g]
    out = [stats.spearmanr(s[f], s.popularity) for f in FEATS]
    adj = holm([o.pvalue for o in out])
    within[g] = {f: (o.statistic, a) for f, o, a in zip(FEATS, out, adj)}
rho_tab = pd.DataFrame({g: {f: v[0] for f, v in within[g].items()} for g in STUDY_GENRES}).T[FEATS]
sig_tab = pd.DataFrame({g: {f: v[1] < ALPHA for f, v in within[g].items()} for g in STUDY_GENRES}).T[FEATS]
R['within_n'] = {g: int((pairs.genre == g).sum()) for g in STUDY_GENRES}
R['within_rho'] = rho_tab.round(3).to_dict()
R['within_sig_cells'] = int(sig_tab.values.sum())
R['within_max_abs'] = float(rho_tab.abs().values.max())
idx = np.unravel_index(np.abs(rho_tab.values).argmax(), rho_tab.shape)
R['within_max_cell'] = [STUDY_GENRES[idx[0]], FEATS[idx[1]], float(rho_tab.values[idx])]
R['sign_flip_feats'] = [f for f in FEATS if (sig_tab[f] & (rho_tab[f] > 0)).any() and (sig_tab[f] & (rho_tab[f] < 0)).any()]

# ================================================================ 3. H2, explicit overall and within genres
maj, mino = tracks[tracks['mode'] == 1].popularity, tracks[tracks['mode'] == 0].popularity
t, p = stats.ttest_ind(maj, mino, equal_var=False)
R['h2'] = dict(n_major=len(maj), n_minor=len(mino), mean_major=float(maj.mean()), mean_minor=float(mino.mean()),
               t=float(t), p=float(p), d=float(cohen_d(maj, mino)))
s0 = tracks[tracks.popularity > 0]
a, b = s0[s0['mode'] == 1].popularity, s0[s0['mode'] == 0].popularity
R['h2_no_zero'] = dict(mean_major=float(a.mean()), mean_minor=float(b.mean()),
                       p=float(stats.ttest_ind(a, b, equal_var=False).pvalue), d=float(cohen_d(a, b)))
rows = []
for g in STUDY_GENRES:
    s = pairs[pairs.genre == g]
    a, b = s[s['mode'] == 1].popularity, s[s['mode'] == 0].popularity
    rows.append((g, len(a), len(b), a.mean(), b.mean(), stats.ttest_ind(a, b, equal_var=False).pvalue, cohen_d(a, b)))
h2g = pd.DataFrame(rows, columns=['genre', 'n_major', 'n_minor', 'major', 'minor', 'p', 'd'])
h2g['p_holm'] = holm(h2g.p)
R['h2_genres'] = h2g.to_dict('records')

ex, nex = tracks[tracks.explicit].popularity, tracks[~tracks.explicit].popularity
R['explicit'] = dict(n=len(ex), share=float(tracks.explicit.mean()), mean=float(ex.mean()), mean_not=float(nex.mean()),
                     p=float(stats.ttest_ind(ex, nex, equal_var=False).pvalue), d=float(cohen_d(ex, nex)))

# explicit within genres: is the overall gap just a genre effect? (tested in study genres with >= 20 explicit songs)
rows = []
for g in STUDY_GENRES:
    s = pairs[pairs.genre == g]
    a, b = s[s.explicit].popularity, s[~s.explicit].popularity
    rows.append(dict(genre=g, n=len(s), n_explicit=len(a), share=float(len(a) / len(s)),
                     mean_explicit=float(a.mean()) if len(a) else float('nan'), mean_clean=float(b.mean()),
                     p=float(stats.ttest_ind(a, b, equal_var=False).pvalue) if len(a) >= 20 else float('nan'),
                     d=float(cohen_d(a, b)) if len(a) >= 20 else float('nan')))
exg = pd.DataFrame(rows)
tested = exg.n_explicit >= 20
exg.loc[tested, 'p_holm'] = holm(exg.loc[tested, 'p'])
R['explicit_genres'] = exg.to_dict('records')
# share of explicit songs per genre over all 114 genres, and the gap after adjusting for genre (stratified mean difference)
share_by_genre = pairs.groupby('genre').explicit.mean()
R['explicit_genre_share'] = dict(n_genres_over_10pct=int((share_by_genre > 0.10).sum()),
                                 top=share_by_genre.sort_values().tail(5).round(3).to_dict())
diffs, weights = [], []
for g, s in pairs.groupby('genre'):
    a, b = s[s.explicit].popularity, s[~s.explicit].popularity
    if len(a) >= 5 and len(b) >= 5:
        diffs.append(a.mean() - b.mean())
        weights.append(len(a))
R['explicit_within_weighted_gap'] = dict(gap=float(np.average(diffs, weights=weights)), genres=len(diffs),
                                         share_positive=float(np.mean(np.array(diffs) > 0)))

# ================================================================ 4. H3
groups = {g: s.popularity.values for g, s in pairs.groupby('genre')}
vals = list(groups.values())
F, pF = stats.f_oneway(*vals)
H, pH = stats.kruskal(*vals)
all_pop = pairs.popularity.values
ss_between = sum(len(v) * (v.mean() - all_pop.mean()) ** 2 for v in vals)
ss_total = ((all_pop - all_pop.mean()) ** 2).sum()
gm = pairs.groupby('genre').popularity.mean().sort_values()
tuk = stats.tukey_hsd(*vals)
upper = np.triu_indices(len(vals), 1)
R['h3'] = dict(F=float(F), p=float(pF), H=float(H), p_kw=float(pH), eta2=float(ss_between / ss_total),
               k=len(vals), n_min=int(min(map(len, vals))), n_max=int(max(map(len, vals))),
               lowest=gm.head(3).round(1).to_dict(), highest=gm.tail(3).round(1).to_dict(),
               tukey_pairs=int(len(upper[0])), tukey_sig=int((tuk.pvalue[upper] < ALPHA).sum()))

# ================================================================ 5. chi-square tables
rows = []
for name, col in [('mode', tracks['mode']), ('explicit', tracks.explicit), ('time signature', tracks.time_signature)]:
    tab = pd.crosstab(col, tracks.popular)
    chi, pc, dof, exp = stats.chi2_contingency(tab, correction=False)
    v = np.sqrt(chi / (tab.values.sum() * (min(tab.shape) - 1)))
    rows.append(dict(table=name, chi2=float(chi), df=int(dof), p=float(pc), cramers_v=float(v), min_expected=float(exp.min())))
for r, a in zip(rows, holm([r['p'] for r in rows])):
    r['p_holm'] = float(a)
R['chi2'] = rows
R['popular_rate_by_mode'] = {'major': float(tracks[tracks['mode'] == 1].popular.mean()),
                             'minor': float(tracks[tracks['mode'] == 0].popular.mean())}
log('hypothesis tests done')

# ================================================================ 6. held-out test set (same split as the progress review)
y_all = tracks.popular.values
artist = tracks.first_artist.values
outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
dev_idx, test_idx = next(outer.split(tracks, y_all, artist))
dev, test = tracks.iloc[dev_idx].reset_index(drop=True), tracks.iloc[test_idx].reset_index(drop=True)
assert not set(dev.first_artist) & set(test.first_artist)
R['dev_n'], R['test_n'] = len(dev), len(test)
R['dev_pos'], R['test_pos'] = float(dev.popular.mean()), float(test.popular.mean())
R['dev_artists'], R['test_artists'] = int(dev.first_artist.nunique()), int(test.first_artist.nunique())
tracks.assign(split=np.where(np.isin(np.arange(len(tracks)), test_idx), 'test', 'dev'))[
    ['track_id', 'track_name', 'artists', 'popularity', 'popular', 'split']].to_csv('split_assignment.csv', index=False)

all_genres = sorted(gm.index)


def genre_matrix(frame):
    return pd.DataFrame([[g in gs for g in all_genres] for gs in frame.genres], columns=all_genres).astype(float)


# ================================================================ 7. feature engineering
# "typical but different" (Askin and Mauskapf): how far a song sits from the usual sound of its genre(s).
# Genre medians use only the audio of the development songs (no labels), and are reused unchanged for the test set.
dev_pairs = dev.explode('genres')
med = dev_pairs.groupby('genres')[FEATS].median()
spread = dev[FEATS].std()


def engineered(frame):
    centre = np.vstack([med.loc[[g for g in gs if g in med.index]].mean().values for gs in frame.genres])
    dev_ = frame[FEATS].values - centre
    out = pd.DataFrame(dev_, columns=[f'{f}_vs_genre' for f in FEATS])
    out['typicality_distance'] = np.sqrt(((dev_ / spread.values) ** 2).mean(axis=1))
    return out


A_dev, A_test = dev[AUDIO].astype(float), test[AUDIO].astype(float)
G_dev, G_test = genre_matrix(dev), genre_matrix(test)
E_dev, E_test = engineered(dev), engineered(test)
ENG = list(E_dev.columns)
SETS = {
    'audio': (A_dev, A_test),
    'genre': (G_dev, G_test),
    'audio + genre': (pd.concat([A_dev, G_dev], axis=1), pd.concat([A_test, G_test], axis=1)),
    'audio + genre + engineered': (pd.concat([A_dev, G_dev, E_dev], axis=1), pd.concat([A_test, G_test, E_test], axis=1)),
}
ydev, ytest = dev.popular.values, test.popular.values
gdev = dev.first_artist.values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(A_dev, ydev, gdev))   # same folds as progress
R['typicality_rho'] = float(stats.spearmanr(E_dev.typicality_distance, dev.popularity).statistic)
R['tempo_vs_genre_rho'] = float(stats.spearmanr(E_dev.tempo_vs_genre, dev.popularity).statistic)

# ================================================================ 8. feature analysis and selection
cont = dev[FEATS].astype(float)
corr = cont.corr(method='spearman')
pairs_corr = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATS) for b in FEATS[i + 1:]]
pairs_corr.sort(key=lambda x: -abs(x[2]))
R['feature_corr_top'] = [dict(a=a, b=b, rho=float(r)) for a, b, r in pairs_corr[:4]]

X_ae = pd.concat([A_dev, E_dev], axis=1)
discrete = [c in ('mode', 'key', 'time_signature', 'explicit') for c in X_ae.columns]
mi = cached('mi', lambda: mutual_info_classif(X_ae, ydev, discrete_features=discrete, random_state=SEED))
R['mutual_info'] = dict(sorted(zip(X_ae.columns, map(float, mi)), key=lambda kv: -kv[1]))
R['mutual_info_genre'] = float(mutual_info_classif(dev.genres.str[0].astype('category').cat.codes.values.reshape(-1, 1),
                                                   ydev, discrete_features=True, random_state=SEED)[0])


def run_rfecv():
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, max_samples=0.5, n_jobs=-1, random_state=SEED)
    sel = RFECV(rf, step=1, cv=list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_ae, ydev, gdev)),
                scoring='roc_auc', min_features_to_select=3, n_jobs=1)
    sel.fit(X_ae, ydev)
    return dict(n=int(sel.n_features_), kept=list(X_ae.columns[sel.support_]),
                ranking=dict(zip(X_ae.columns, map(int, sel.ranking_))),
                curve=list(map(float, sel.cv_results_['mean_test_score'])),
                n_features=list(map(int, sel.cv_results_['n_features'])))


R['rfecv'] = cached('rfecv', run_rfecv)
log('feature selection done; RFECV kept', R['rfecv']['n'])


# ================================================================ 9. nested CV tuning (H4)
def make(model, cols):
    if model == 'logistic regression':
        scale = ColumnTransformer([('s', StandardScaler(), [c for c in cols if c in AUDIO or c in ENG])],
                                  remainder='passthrough')
        est = make_pipeline(scale, LogisticRegression(max_iter=3000))
        grid = {'logisticregression__C': [0.01, 0.1, 1.0, 10.0], 'logisticregression__class_weight': [None, 'balanced']}
        return est, grid, 'grid'
    if model == 'random forest':
        est = RandomForestClassifier(n_jobs=-1, random_state=SEED)
        grid = {'n_estimators': [200, 400], 'max_depth': [None, 12, 20], 'min_samples_leaf': [1, 3, 5, 10, 20],
                'max_features': ['sqrt', 0.3], 'class_weight': [None, 'balanced_subsample'], 'max_samples': [None, 0.5]}
        return est, grid, 'random'
    est = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)
    grid = {'learning_rate': [0.03, 0.05, 0.1], 'max_iter': [200, 400], 'max_leaf_nodes': [15, 31, 63],
            'min_samples_leaf': [20, 50, 100], 'l2_regularization': [0.0, 1.0], 'class_weight': [None, 'balanced']}
    return est, grid, 'random'


def search(model, X, y, groups, k):
    est, grid, kind = make(model, list(X.columns))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=SEED + 1)
    if kind == 'grid':
        s = GridSearchCV(est, grid, scoring='roc_auc', cv=cv, n_jobs=1)
    else:
        s = RandomizedSearchCV(est, grid, n_iter=N_ITER, scoring='roc_auc', cv=cv, n_jobs=1, random_state=SEED)
    s.fit(X, y, groups=groups)
    return s


MODELS = ['logistic regression', 'random forest', 'gradient boosting']


def nested(sname, model):
    X = SETS[sname][0]
    aucs, aps, params, oof = [], [], [], np.zeros(len(X))
    for k, (tr, va) in enumerate(folds):
        s = search(model, X.iloc[tr], ydev[tr], gdev[tr], 3)
        pr = s.predict_proba(X.iloc[va])[:, 1]
        oof[va] = pr
        aucs.append(roc_auc_score(ydev[va], pr))
        aps.append(average_precision_score(ydev[va], pr))
        params.append({kk.split('__')[-1]: vv for kk, vv in s.best_params_.items()})
        log(f'  {sname} | {model} | fold {k + 1}: AUC {aucs[-1]:.4f}')
    return dict(auc=aucs, ap=aps, params=params, oof=oof)


NEST = {}
for sname in SETS:
    for model in MODELS:
        NEST[(sname, model)] = cached(f'nested_{sname}_{model}'.replace(' ', '_').replace('+', 'p'),
                                      lambda: nested(sname, model))
R['nested'] = [dict(features=s, model=m, auc=float(np.mean(v['auc'])), auc_sd=float(np.std(v['auc'], ddof=1)),
                    pr_auc=float(np.mean(v['ap'])), fold_auc=list(map(float, v['auc'])), params=v['params'])
               for (s, m), v in NEST.items()]
log('nested CV done')

auc = {k: np.array(v['auc']) for k, v in NEST.items()}
best_key = max(auc, key=lambda k: auc[k].mean())
R['best'] = list(best_key)
main = ('audio + genre', 'gradient boosting')
h4 = {}
h4['vs_half'] = stats.ttest_1samp(auc[best_key], 0.5, alternative='greater')
h4['gb_vs_lr'] = stats.ttest_rel(auc[main], auc[('audio + genre', 'logistic regression')])
h4['rf_vs_lr'] = stats.ttest_rel(auc[('audio + genre', 'random forest')], auc[('audio + genre', 'logistic regression')])
h4['gb_vs_rf'] = stats.ttest_rel(auc[main], auc[('audio + genre', 'random forest')])
h4['audio_added'] = stats.ttest_rel(auc[main], auc[('genre', 'gradient boosting')])
h4['eng_added'] = stats.ttest_rel(auc[('audio + genre + engineered', 'gradient boosting')], auc[main])
h4['eng_added_lr'] = stats.ttest_rel(auc[('audio + genre + engineered', 'logistic regression')],
                                     auc[('audio + genre', 'logistic regression')])
keys = list(h4)
adj = holm([h4[k].pvalue for k in keys])
R['h4'] = {k: dict(t=float(h4[k].statistic), p=float(h4[k].pvalue), p_holm=float(a)) for k, a in zip(keys, adj)}
R['h4_gains'] = dict(audio_added=float((auc[main] - auc[('genre', 'gradient boosting')]).mean()),
                     eng_added=float((auc[('audio + genre + engineered', 'gradient boosting')] - auc[main]).mean()),
                     gb_vs_lr=float((auc[main] - auc[('audio + genre', 'logistic regression')]).mean()))
R['untuned_reference'] = {'audio + genre | gradient boosting': 0.861, 'audio | random forest': 0.696}   # progress review

# ================================================================ 10. final models: tune on all dev songs, then one test check
def final_fit(sname, model):
    Xd, Xt = SETS[sname]
    s = search(model, Xd, ydev, gdev, 3)
    return dict(params={k.split('__')[-1]: v for k, v in s.best_params_.items()}, cv_auc=float(s.best_score_),
                test_prob=s.predict_proba(Xt)[:, 1], model=s.best_estimator_)


FINAL = {}
for sname in SETS:
    for model in MODELS:
        FINAL[(sname, model)] = cached(f'final_{sname}_{model}'.replace(' ', '_').replace('+', 'p'),
                                       lambda: final_fit(sname, model))
log('final fits done')


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return dict(auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), accuracy=float(accuracy_score(y, yhat)),
                precision=float(precision_score(y, yhat, zero_division=0)), recall=float(recall_score(y, yhat)),
                f1=float(f1_score(y, yhat)), threshold=float(thr))


# decision threshold: maximise F1 on the out-of-fold development predictions of the chosen model, never on the test set
oof = NEST[best_key]['oof']
prec, rec, thr = precision_recall_curve(ydev, oof)
f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
best_thr = float(thr[np.argmax(f1s)])
R['threshold_dev'] = dict(threshold=best_thr, dev_f1=float(f1s.max()))
R['test'] = []
for (sname, model), v in FINAL.items():
    R['test'].append(dict(features=sname, model=model, **metrics(ytest, v['test_prob'], 0.5), params=v['params'],
                          dev_cv_auc=v['cv_auc']))
pbest = FINAL[best_key]['test_prob']
R['test_best_default'] = metrics(ytest, pbest, 0.5)
R['test_best_tuned'] = metrics(ytest, pbest, best_thr)
R['test_confusion_tuned'] = confusion_matrix(ytest, (pbest >= best_thr).astype(int)).tolist()
R['test_majority_accuracy'] = float(1 - ytest.mean())
nz = test.popularity.values > 0
R['test_auc_no_zero'] = float(roc_auc_score(ytest[nz], pbest[nz]))
R['test_auc_single_genre'] = float(roc_auc_score(ytest[test.genres.map(len).values == 1],
                                                 pbest[test.genres.map(len).values == 1]))
frac_pos, mean_pred = calibration_curve(ytest, pbest, n_bins=10, strategy='quantile')
R['calibration_max_gap'] = float(np.abs(frac_pos - mean_pred).max())
# bootstrap 95% CI for the test AUC (resampling artists, so songs of one artist stay together)
rng = np.random.default_rng(SEED)
arts = test.first_artist.values
uniq = np.unique(arts)
pos_of = pd.Series(np.arange(len(test))).groupby(arts).apply(np.array)
boot = []
for _ in range(500):
    pick = np.concatenate(pos_of.loc[rng.choice(uniq, len(uniq))].values)
    if ytest[pick].min() != ytest[pick].max():
        boot.append(roc_auc_score(ytest[pick], pbest[pick]))
R['test_auc_ci'] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


# permutation importance of the final model on the test set (all 114 genre columns permuted together as one block)
def perm_importance():
    Xt = SETS[best_key[0]][1]
    mdl = FINAL[best_key]['model']
    base = roc_auc_score(ytest, mdl.predict_proba(Xt)[:, 1])
    blocks = {c: [c] for c in Xt.columns if c not in all_genres}
    if any(c in Xt.columns for c in all_genres):
        blocks['genre (all 114 columns)'] = [c for c in all_genres if c in Xt.columns]
    r = np.random.default_rng(SEED)
    out = {}
    for name, cols in blocks.items():
        drops = []
        for _ in range(5):
            Xp = Xt.copy()
            perm = r.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]
            drops.append(base - roc_auc_score(ytest, mdl.predict_proba(Xp)[:, 1]))
        out[name] = (float(np.mean(drops)), float(np.std(drops)))
    return dict(base=float(base), drop=out)


R['perm_importance'] = cached('perm_importance', perm_importance)
log('test evaluation done')

# ================================================================ 11. regression of the 0-100 score (secondary task)
def regression():
    out = {}
    for sname in ['audio', 'audio + genre', 'audio + genre + engineered']:
        Xd, Xt = SETS[sname]
        regs = {'ridge': make_pipeline(ColumnTransformer([('s', StandardScaler(), [c for c in Xd.columns if c in AUDIO or c in ENG])],
                                                         remainder='passthrough'), RidgeCV(alphas=np.logspace(-2, 3, 11))),
                'random forest': RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3, n_jobs=-1,
                                                       random_state=SEED),
                'gradient boosting': HistGradientBoostingRegressor(learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                                                   min_samples_leaf=50, early_stopping=False,
                                                                   random_state=SEED)}
        yd, yt = dev.popularity.values.astype(float), test.popularity.values.astype(float)
        for rname, reg in regs.items():
            maes, r2s = [], []
            for tr, va in folds:
                m = clone(reg).fit(Xd.iloc[tr], yd[tr])
                pr = m.predict(Xd.iloc[va])
                maes.append(mean_absolute_error(yd[va], pr))
                r2s.append(r2_score(yd[va], pr))
            m = clone(reg).fit(Xd, yd)
            pt = m.predict(Xt)
            out[(sname, rname)] = dict(cv_mae=float(np.mean(maes)), cv_r2=float(np.mean(r2s)),
                                       test_mae=float(mean_absolute_error(yt, pt)), test_r2=float(r2_score(yt, pt)))
            log('  regression', sname, rname, round(np.mean(r2s), 3))
    yd, yt = dev.popularity.values, test.popularity.values
    base = dict(test_mae=float(mean_absolute_error(yt, np.full(len(yt), yd.mean()))), test_r2=0.0)
    return out, base


reg_res, reg_base = cached('regression', regression)
R['regression'] = [dict(features=s, model=m, **v) for (s, m), v in reg_res.items()]
R['regression_baseline'] = reg_base

# ================================================================ 12. error analysis by genre (test set)
tp = test.assign(prob=pbest).explode('genres')
rows = []
for g, s in tp.groupby('genres'):
    npos = int(s.popular.sum())
    if npos >= 15 and len(s) - npos >= 15:
        rows.append(dict(genre=g, n=len(s), pos_rate=float(s.popular.mean()), mean_prob=float(s.prob.mean()),
                         auc=float(roc_auc_score(s.popular, s.prob))))
ge = pd.DataFrame(rows).sort_values('auc')
R['genre_errors'] = dict(n_genres=len(ge), median_auc=float(ge.auc.median()), min=ge.head(5).to_dict('records'),
                         max=ge.tail(5).to_dict('records'), share_below_07=float((ge.auc < 0.7).mean()),
                         mean_abs_calib_gap=float((ge.mean_prob - ge.pos_rate).abs().mean()))
R['test_genre_counts'] = dict(genres_in_test=int(tp.genres.nunique()))

with open('results.json', 'w') as f:
    json.dump(R, f, indent=1, default=float)
log('results.json written')

# ================================================================ 13. figures
BLUE, ORANGE, GREEN, PURPLE, INK, MUTED, GRID = '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#222222', '#666666', '#dddddd'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'font.family': 'DejaVu Sans'})


def clean_axes(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(f'figures/{name}.pdf')
    fig.savefig(f'figures/{name}.png', dpi=200)
    plt.close(fig)


# Fig. 1: pipeline
fig, ax = plt.subplots(figsize=(3.5, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis('off')
steps = [('Raw data', '114,000 rows, 114 genres', '#d9e8f5'),
         ('Cleaning and de-duplication', '81,343 songs, 100,209 song-genre pairs', '#d9e8f5'),
         ('EDA and hypothesis tests', 'H1-H3, chi-square, explicit by genre', '#fbe7c6'),
         ('Grouped split by artist', 'dev 65,074 songs | test 16,269 songs', '#d4efe4'),
         ('Features', 'audio, multi-hot genre, engineered', '#d4efe4'),
         ('Nested cross-validation (H4)', 'LR, RF, GB tuned in the inner loop', '#ead7e6'),
         ('Final model and one test check', 'AUC, PR-AUC, F1, calibration, by genre', '#ead7e6')]
for i, (head, sub_, col) in enumerate(steps):
    y0 = 12.0 - i * 1.78
    ax.add_patch(FancyBboxPatch((0.6, y0 - 1.15), 8.8, 1.2, boxstyle='round,pad=0.02,rounding_size=0.25',
                                fc=col, ec='#888888', lw=0.6))
    ax.text(5, y0 - 0.33, head, ha='center', va='center', fontsize=7.6, weight='bold', color=INK)
    ax.text(5, y0 - 0.80, sub_, ha='center', va='center', fontsize=6.5, color='#333333')
    if i < len(steps) - 1:
        ax.annotate('', xy=(5, y0 - 1.17 - 0.55), xytext=(5, y0 - 1.17),
                    arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9))
fig.tight_layout(pad=0.1)
save(fig, 'fig1_pipeline')

# Fig. 2: EDA
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={'width_ratios': [1, 1.1]})
ax1.hist(tracks.popularity, bins=np.arange(0, 102, 2), color=BLUE, edgecolor='white', linewidth=0.3)
ax1.axvline(q75, color=INK, lw=0.9, ls='--')
ax1.text(q75 + 1.5, ax1.get_ylim()[1] * 0.9, f'"popular" cutoff\n(popularity $\\geq$ {q75:.0f})', fontsize=7, color=INK, va='top')
ax1.set_xlabel('popularity (0-100)')
ax1.set_ylabel('number of songs')
ax1.set_title('(a) Popularity of the cleaned songs', fontsize=8.5, loc='left')
clean_axes(ax1, 'y')
show = pd.concat([gm.head(6), gm.tail(6)])
ypos = np.r_[0:6, 7:13]
ax2.barh(ypos, show.values, color=[ORANGE] * 6 + [BLUE] * 6, height=0.68)
ax2.set_yticks(ypos, show.index)
ax2.tick_params(axis='y', labelsize=7, length=0)
ax2.set_xlabel('mean popularity')
ax2.set_title('(b) Lowest and highest genres (6 of 114 each)', fontsize=8.5, loc='left')
clean_axes(ax2, 'x')
fig.tight_layout(w_pad=2.0)
save(fig, 'fig2_eda')

# Fig. 3: within-genre correlations
names = {f: f for f in FEATS}
names.update(duration_ms='duration', instrumentalness='instrumental.')
fig, ax = plt.subplots(figsize=(7.0, 2.9))
lim = 0.45
im = ax.imshow(rho_tab.values, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
ax.set_xticks(range(len(FEATS)), [names[f] for f in FEATS], rotation=30, ha='right')
ax.set_yticks(range(len(STUDY_GENRES)), STUDY_GENRES)
ax.tick_params(length=0)
for i in range(rho_tab.shape[0]):
    for j in range(rho_tab.shape[1]):
        v = rho_tab.values[i, j]
        ax.text(j, i, f'{v:+.2f}' + ('*' if sig_tab.values[i, j] else ''), ha='center', va='center', fontsize=6.5,
                color='white' if abs(v) > 0.3 else INK)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
cb.set_label('Spearman $\\rho$ with popularity')
cb.outline.set_visible(False)
fig.tight_layout()
save(fig, 'fig3_within_genre')

# Fig. 4: nested CV model comparison
fig, ax = plt.subplots(figsize=(3.45, 2.6))
set_labels = ['audio', 'genre', 'audio +\ngenre', 'audio + genre\n+ engineered']
for i, (mname, c) in enumerate(zip(MODELS, (BLUE, ORANGE, GREEN))):
    ys = [auc[(s, mname)].mean() for s in SETS]
    es = [auc[(s, mname)].std(ddof=1) for s in SETS]
    ax.bar(np.arange(4) + (i - 1) * 0.27, ys, 0.25, color=c, label=mname, yerr=es, error_kw=dict(lw=0.6, capsize=1.5))
ax.axhline(0.5, color=INK, lw=0.8, ls='--', label='chance (0.5)')
ax.set_xticks(range(4), set_labels, fontsize=6.8)
ax.set_ylim(0.45, 1.05)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_ylabel('ROC-AUC (nested CV, 5 outer folds)')
ax.legend(frameon=False, fontsize=6.3, loc='upper left', ncol=2)
clean_axes(ax, 'y')
fig.tight_layout()
save(fig, 'fig4_models')

# Fig. 5: permutation importance of the final model (test set) and RFECV curve
pi = R['perm_importance']['drop']
order = sorted(pi, key=lambda k: pi[k][0])
order = order[-12:]
labels = [k.replace('_vs_genre', ' vs genre').replace('duration_ms', 'duration').replace('_', ' ') for k in order]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={'width_ratios': [1.25, 1]})
ax1.barh(range(len(order)), [pi[k][0] for k in order], xerr=[pi[k][1] for k in order],
         color=[ORANGE if k.startswith('genre') else (PURPLE if k in ENG else BLUE) for k in order], height=0.65,
         error_kw=dict(lw=0.6))
ax1.set_yticks(range(len(order)), labels, fontsize=7)
ax1.tick_params(axis='y', length=0)
ax1.set_xlabel('drop in test ROC-AUC when shuffled')
ax1.set_title('(a) Permutation importance, final model', fontsize=8.5, loc='left')
clean_axes(ax1, 'x')
rc = R['rfecv']
ax2.plot(rc['n_features'], rc['curve'], color=BLUE, marker='o', ms=2.5, lw=1)
ax2.axvline(rc['n'], color=INK, ls='--', lw=0.8)
ax2.text(rc['n'] + 0.3, min(rc['curve']) + 0.002, f'{rc["n"]} kept', fontsize=7)
ax2.set_xlabel('number of audio + engineered features')
ax2.set_ylabel('ROC-AUC (5 folds by artist)')
ax2.set_title('(b) Recursive feature elimination', fontsize=8.5, loc='left')
clean_axes(ax2, 'y')
fig.tight_layout(w_pad=2.0)
save(fig, 'fig5_features')

# Fig. 6: test-set ROC, PR, and calibration
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45))
show_sets = [('audio', BLUE), ('genre', ORANGE), (best_key[0], GREEN)]
for sname, c in show_sets:
    p_ = FINAL[(sname, best_key[1])]['test_prob']
    fpr, tpr, _ = roc_curve(ytest, p_)
    axs[0].plot(fpr, tpr, color=c, lw=1.1, label=f'{sname} ({roc_auc_score(ytest, p_):.3f})')
    pr_, rc_, _ = precision_recall_curve(ytest, p_)
    axs[1].plot(rc_, pr_, color=c, lw=1.1, label=f'{sname} ({average_precision_score(ytest, p_):.3f})')
axs[0].plot([0, 1], [0, 1], color=MUTED, ls='--', lw=0.7)
axs[1].axhline(ytest.mean(), color=MUTED, ls='--', lw=0.7)
axs[0].set_xlabel('false positive rate')
axs[0].set_ylabel('true positive rate')
axs[0].set_title('(a) ROC (test)', fontsize=8.5, loc='left')
axs[1].set_xlabel('recall')
axs[1].set_ylabel('precision')
axs[1].set_title('(b) Precision-recall (test)', fontsize=8.5, loc='left')
for a_ in axs[:2]:
    a_.legend(frameon=False, fontsize=5.6, loc='lower right' if a_ is axs[0] else 'upper right')
    clean_axes(a_, 'both')
axs[2].plot([0, 1], [0, 1], color=MUTED, ls='--', lw=0.7)
axs[2].plot(mean_pred, frac_pos, color=GREEN, marker='o', ms=3, lw=1.1)
axs[2].set_xlabel('mean predicted probability')
axs[2].set_ylabel('fraction actually popular')
axs[2].set_title('(c) Calibration (test)', fontsize=8.5, loc='left')
clean_axes(axs[2], 'both')
fig.tight_layout(w_pad=1.2)
save(fig, 'fig6_test')

# Fig. 7: per-genre test AUC
fig, ax = plt.subplots(figsize=(3.45, 2.3))
ax.hist(ge.auc, bins=np.arange(0.3, 1.01, 0.05), color=BLUE, edgecolor='white', linewidth=0.4)
ax.axvline(ge.auc.median(), color=INK, ls='--', lw=0.8)
ax.text(ge.auc.median() + 0.01, ax.get_ylim()[1] * 0.92, f'median {ge.auc.median():.2f}', fontsize=7)
ax.set_xlabel('ROC-AUC of the final model inside one genre (test)')
ax.set_ylabel('number of genres')
ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
clean_axes(ax, 'y')
fig.tight_layout()
save(fig, 'fig7_genre_auc')
log('figures written; done')
