"""Local open-weight Qwen reviewer (no API). Resumable SQLite checkpoint, verbatim-evidence validation.

python qwen_run.py --input cases.csv --out /content/qwen_eval --max 200 --batch 8
Input CSV columns: docdb_family_id, appln_title, appln_abstract, cpc_codes.
"""
import argparse, json, os, sys, time, sqlite3, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import review
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(name, quant=None):
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = 'left'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    kw = dict(device_map={'': 0})
    if quant == '4bit':
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
    else:
        kw['dtype'] = torch.float16
    m = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    return m, tok


def normalize(raw):
    """Formatting-only repair before validation: strip code fences and map an invalid/empty segment of an
    IRRELEVANT decision to OUT_OF_SCOPE (the policy's only allowed segment for exclusions). No semantic change."""
    s = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip(), flags=re.I)
    try: v = json.loads(s)
    except Exception: return raw
    if isinstance(v, dict) and v.get('label') == 'IRRELEVANT' and v.get('technology_segment') not in review.SEGMENTS:
        v['technology_segment'] = 'OUT_OF_SCOPE'
    return json.dumps(v, ensure_ascii=False)


def gen(m, tok, rows, retry=False, max_new=300):
    prompts = [review.request_text(tok, r, retry) for r in rows]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(m.device)
    with torch.inference_mode():
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True), int(enc['input_ids'].shape[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-4B-Instruct-2507'); ap.add_argument('--quant', default=None)
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--max', type=int, default=None)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = read_csv(a.input).fillna('')
    for c in (TITLE, ABSTRACT, 'cpc_codes'):
        if c not in d: d[c] = ''
    cfg = dict(model=a.model, quant=a.quant, policy_sha256=sha(review.POLICY), input_sha256=sha(a.input))
    lock = out / 'qwen_config.json'
    if lock.exists():
        old = json.loads(lock.read_text()); assert {k: old[k] for k in ('model', 'quant', 'policy_sha256')} == {k: cfg[k] for k in ('model', 'quant', 'policy_sha256')}, 'config changed: use a new --out'
    else: dump(lock, cfg)
    db = sqlite3.connect(out / 'qwen_checkpoint.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, valid INTEGER, payload TEXT, raw TEXT, error TEXT, seconds REAL, prompt_tokens INTEGER)'); db.commit()
    done = {r[0] for r in db.execute('SELECT id FROM reviews WHERE valid=1')}
    todo = d[~d[ID].isin(done)]
    if a.max: todo = todo.head(a.max)
    print('todo', len(todo), 'done', len(done), flush=True)
    if not len(todo): return
    t0 = time.time(); m, tok = load(a.model, a.quant); print('load_s', round(time.time() - t0, 1), 'vram_GB', round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
    t0 = time.time(); n = 0
    rows = todo.to_dict('records')
    # sort by length to reduce padding waste
    rows.sort(key=lambda r: len(str(r[ABSTRACT])))
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]; s = time.time()
        try: raws, plen = gen(m, tok, b)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache(); raws, plen = [], 0
            for r in b: x, plen = gen(m, tok, [r]); raws += x
        res = {}
        for r, raw in zip(b, raws):
            raw = normalize(raw)
            try: res[r[ID]] = (review.validate(raw, r), raw, '')
            except Exception as e: res[r[ID]] = (None, raw, str(e)[:300])
        bad = [r for r in b if res[r[ID]][0] is None]
        if bad:  # one batched retry with the corrective instruction
            try: raws2, _ = gen(m, tok, bad, retry=True)
            except torch.cuda.OutOfMemoryError: gc.collect(); torch.cuda.empty_cache(); raws2 = [gen(m, tok, [r], retry=True)[0][0] for r in bad]
            for r, raw2 in zip(bad, raws2):
                raw2 = normalize(raw2); err = res[r[ID]][2]
                try: res[r[ID]] = (review.validate(raw2, r), raw2, 'retry_ok: ' + err)
                except Exception as e2: res[r[ID]] = (None, raw2, err + ' | retry: ' + str(e2)[:300])
        el = (time.time() - s) / len(b)
        for r in b:
            v, raw, err = res[r[ID]]
            db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?,?)', (int(r[ID]), int(v is not None), json.dumps(v, ensure_ascii=False) if v else '', raw, err, el, plen))
        db.commit(); n += len(b)
        if (i // a.batch) % 5 == 0:
            print(json.dumps(dict(processed=n, of=len(rows), sec_per_case=round((time.time() - t0) / n, 2), valid=db.execute('SELECT SUM(valid),COUNT(*) FROM reviews').fetchone(), vram_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2))), flush=True)
    tot = time.time() - t0
    dump(out / 'throughput.json', dict(cases=n, seconds=round(tot, 1), sec_per_case=round(tot / max(n, 1), 3), batch=a.batch, model=a.model, quant=a.quant,
                                      gpu=torch.cuda.get_device_name(0), vram_peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
    rows = db.execute('SELECT id,valid,payload,error,seconds FROM reviews').fetchall()
    res = pd.DataFrame(rows, columns=[ID, 'valid', 'payload', 'error', 'seconds'])
    res['qwen_label'] = [json.loads(p)['label'] if p else '' for p in res.payload]
    save_csv(out / 'qwen_results.csv', res); print('DONE', n, round(tot, 1), flush=True)


if __name__ == '__main__': main()
