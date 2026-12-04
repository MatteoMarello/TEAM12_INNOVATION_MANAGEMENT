"""Re-implementation of Dani's Step 0 decision rule (step0_dani.ipynb) applied to OUR candidate rows,
so that both methods can be compared on the same family IDs and the same representative texts.
Constants/anchors are extracted verbatim (dani_constants.py). Tier-2 thresholds = Dani's saved TEST selection
(min_similarity 0.60, min_margin 0.075). Approximations: English check uses PATSTAT language fields of our
representative application; Dani picked an English title from any family member.
"""
import numpy as np, pandas as pd, re
import dani_constants as K

T2_SIM, T2_MARGIN = 0.60, 0.075


def has(s, prefixes):
    codes = [c.replace(' ', '') for c in str(s or '').split('|') if c]
    return any(c.startswith(p) for c in codes for p in prefixes)


def text_for_nlp(d):
    en_t = np.where(d['title_language'].astype(str).str.lower().eq('en'), d['appln_title'].astype(str), '')
    en_a = np.where(d['abstract_language'].astype(str).str.lower().eq('en'), d['appln_abstract'].astype(str), '')
    raw = np.where((en_t != '') & (en_a != ''), pd.Series(en_t) + '. ' + pd.Series(en_a), np.where(en_a != '', en_a, en_t))
    return pd.Series(raw, index=d.index).str.replace(K.COMPUTER_STORAGE_BOILERPLATE, ' ', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()


def stages(d):
    t = text_for_nlp(d); cpc = d['cpc_codes']
    core_strict = cpc.map(lambda s: has(s, K.CPC_CORE_STRICT)); mech = cpc.map(lambda s: has(s, ('Y02E60/16',)))
    noise = cpc.map(lambda s: has(s, K.MECHANICAL_NOISE_PREFIXES)); core_cpc = core_strict | (mech & ~noise)
    ev = cpc.map(lambda s: has(s, K.CPC_EV_GRID)); excl = cpc.map(lambda s: has(s, K.CPC_EXCLUDE_PREFIXES))
    no_en = t.eq('')
    cpc_ex = ~no_en & (ev | (excl & ~core_strict)); dom_ex = ~no_en & ~cpc_ex & t.str.contains(K.DOMAIN_EXCLUSION)
    keep = ~no_en & ~cpc_ex & ~dom_ex
    tier1 = keep & core_cpc & t.str.contains(K.CORE_STORAGE_TEXT_RE) & ~excl
    store = t.str.contains(K.STORAGE_PRESENCE_RE)
    tier2 = keep & ~tier1 & store
    stage = np.select([no_en, cpc_ex, dom_ex, keep & ~tier1 & ~store, tier1, tier2],
                      ['excluded_no_english', 'excluded_cpc', 'excluded_domain_regex', 'excluded_no_storage_word', 'tier1', 'tier2'], 'other')
    return t, pd.Series(stage, index=d.index)


def anchor_scores(model, txt, batch=64):
    A = {k: model.encode(v, normalize_embeddings=True, convert_to_numpy=True) for k, v in
         [('phys', K.ANCHORS_PHYSICAL_PLANT), ('soft', K.ANCHORS_GRID_SOFTWARE), ('neg', K.ANCHORS_OUT_OF_SCOPE)]}
    E = model.encode(list(txt), batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return {k: (E @ v.T).max(1) for k, v in A.items()}


def decide(stage, s):
    phys_m = s['phys'] - s['neg']; soft_m = s['soft'] - s['neg']
    t1 = (stage == 'tier1') & (((s['phys'] >= K.CORE_MIN_SIM) & (phys_m >= K.CORE_MIN_MARGIN)) | ((s['soft'] >= K.CORE_MIN_SIM) & (soft_m >= K.CORE_MIN_MARGIN)))
    t2 = (stage == 'tier2') & (((s['phys'] >= T2_SIM) & (phys_m >= T2_MARGIN)) | ((s['soft'] >= T2_SIM) & (soft_m >= T2_MARGIN)))
    return (t1 | t2)
