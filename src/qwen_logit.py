"""Fast local-LLM teacher: one forward pass per patent, label read from next-token logits (no free-text generation).

The shared prefix (policy + optional few-shot examples) is encoded ONCE; its KV cache is reused for every batch, so
per-patent cost is only the patent's own tokens. Output: p_core, p_enabling, p_irrelevant (softmax over the three
label tokens) + optional per-class logit bias calibrated on ref_dev.

python qwen_logit.py --input X.csv --out Y.csv [--model Qwen/Qwen3-4B-Instruct-2507] [--quant 4bit] [--fewshot 0|1] [--batch 8]
"""
import argparse, json, os, sys, time, copy, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

POLICY = (ROOT / 'data/qwen_policy.txt').read_text()
POLICY = POLICY.split('6. Output fields')[0].rstrip()  # keep the decision policy, drop the JSON output spec
INSTR = ('\n\n6. Output: answer with exactly ONE word, the label: CORE, ENABLING or IRRELEVANT. '
         'Remember: ENABLING = both gates pass and the invention operates, controls, sizes, interconnects, protects, diagnoses or maintains a qualifying store '
         '(e.g. dispatch/control/sizing/monitoring of a grid or plant battery/storage station). CORE = both gates pass and the invention changes the physical storage '
         'means, medium or integrated charge/store/discharge architecture. IRRELEVANT = a gate fails or is unestablished.')
MARK = '<<<PATENT>>>'


def fewshot_block(n_per=(2, 4, 3)):
    """Deterministic few-shot examples from the AI-teacher cohort with the highest human agreement (codex_web),
    never from ref300 and never from evaluation splits."""
    t, ref, _ = load_teachers(); t = t[(t.teacher_source == 'codex_web') & ~t[ID].isin(ref[ID])].copy()
    t['L'] = t[ABSTRACT].str.len(); t = t[(t.L > 300) & (t.L < 700)].sort_values(ID)
    ex = []
    for c, k in zip(CLASSES, n_per): ex += t[t[LABEL] == c].sample(k, random_state=7).to_dict('records')
    ex = sorted(ex, key=lambda r: r[ID] % 97)
    return '\n\nWorked examples (label only):\n' + '\n'.join(f'- Title: {r[TITLE]}\n  Abstract: {r[ABSTRACT]}\n  Label: {r[LABEL]}' for r in ex), [r[ID] for r in ex]


def build(tok, fewshot):
    fs, ids = fewshot_block() if fewshot else ('', [])
    sys_msg = POLICY + INSTR + fs
    msgs = [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': 'Classify this patent family.\n' + MARK}]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = full.split(MARK)
    return pre, post, ids


def label_token_ids(tok):
    out = []
    for c in CLASSES:
        ids = tok.encode(c, add_special_tokens=False); out.append(ids[0])
    assert len(set(out)) == 3, out
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-4B-Instruct-2507'); ap.add_argument('--quant', default=None); ap.add_argument('--fewshot', type=int, default=1)
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--max_tokens', type=int, default=700)
    a = ap.parse_args()
    d = read_csv(a.input).fillna('')
    out = Path(a.out); done = read_csv(out) if out.exists() else pd.DataFrame(columns=[ID])
    todo = d[~d[ID].isin(done[ID])]
    print('todo', len(todo), 'done', len(done), flush=True)
    if not len(todo): return
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = dict(device_map={'': 0})
    if a.quant == '4bit':
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
    else: kw['dtype'] = torch.float16
    t0 = time.time(); m = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval(); load_s = time.time() - t0
    pre, post, fs_ids = build(tok, a.fewshot); lab = label_token_ids(tok)
    pre_ids = tok(pre, return_tensors='pt', add_special_tokens=False).input_ids.to(0); P = pre_ids.shape[1]
    with torch.inference_mode(): base = m.model(pre_ids, use_cache=True).past_key_values
    print(json.dumps(dict(model=a.model, quant=a.quant, fewshot=a.fewshot, prefix_tokens=P, load_s=round(load_s, 1), fewshot_ids=fs_ids)), flush=True)
    rows = todo.to_dict('records'); order = np.argsort([len(str(r[ABSTRACT])) for r in rows]); res = []; t0 = time.time()
    for s in range(0, len(rows), a.batch):
        b = [rows[i] for i in order[s:s + a.batch]]
        suf = [tok.encode(json.dumps({'title': r[TITLE], 'abstract': r[ABSTRACT], 'cpc_codes': ' '.join(str(r.get('cpc_codes', '')).split('|')[:15])}, ensure_ascii=False) + post,
                          add_special_tokens=False)[-a.max_tokens:] for r in b]
        L = max(map(len, suf)); B = len(b)
        ids = torch.full((B, L), tok.pad_token_id or 0, dtype=torch.long); mask = torch.zeros((B, L), dtype=torch.long)
        for i, x in enumerate(suf): ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        cache = copy.deepcopy(base); cache.batch_repeat_interleave(B)
        att = torch.cat([torch.ones((B, P), dtype=torch.long), mask], 1).to(0)
        with torch.inference_mode():  # run the decoder body only; apply the LM head to the B last positions (avoids B*L*vocab logits)
            hs = m.model(input_ids=ids.to(0), attention_mask=att, past_key_values=cache, use_cache=True).last_hidden_state
            last = torch.tensor([len(x) - 1 for x in suf], device=hs.device)
            z = m.lm_head(hs[torch.arange(B, device=hs.device), last])[:, lab].float().cpu().numpy()
        for r, zz in zip(b, z): res.append({ID: r[ID], 'z_core': zz[0], 'z_enabling': zz[1], 'z_irrelevant': zz[2]})
        del cache, hs
        if (s // a.batch) % 25 == 0: print('done', len(res), '/', len(rows), round((time.time() - t0) / len(res), 3), 's/case', flush=True)
    r = pd.DataFrame(res); z = r[['z_core', 'z_enabling', 'z_irrelevant']].to_numpy(); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    r['p_core'], r['p_enabling'], r['p_irrelevant'] = p[:, 0], p[:, 1], p[:, 2]; r['teacher_label'] = CLASSES[p.argmax(1)]
    r = pd.concat([done, r], ignore_index=True); save_csv(out, r)
    dump(Path(str(out) + '.meta.json'), dict(model=a.model, quant=a.quant, fewshot=a.fewshot, prefix_tokens=P, cases=len(res), sec_per_case=round((time.time() - t0) / max(1, len(res)), 4),
                                         gpu=torch.cuda.get_device_name(0), vram_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2), fewshot_ids=fs_ids))
    print('DONE', len(res), round((time.time() - t0) / max(1, len(res)), 3), 's/case', flush=True)


if __name__ == '__main__': main()
