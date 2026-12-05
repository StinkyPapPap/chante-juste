# Chante Juste : calage automatique des syllabes par reconnaissance vocale (alignement forcé).
# Entrée : un paquet chanson (.json) qui contient la voix isolée et les paroles découpées en syllabes.
# Sortie : le même paquet, avec une partition syllabe par syllabe.
import base64, io, json, re, tempfile, numpy as np

SYL_MIN = 0.08          # durée minimale d'une syllabe (s)

# ---------- 1. Lecture du paquet
def read_pack(raw_bytes):
    pk = json.loads(raw_bytes.decode('utf-8'))
    assert pk.get('format') == 'chante-juste-song', "ce fichier n'est pas un paquet chanson"
    assert pk.get('voice'), 'le paquet ne contient pas la voix isolée'
    assert pk.get('lyrics', '').strip(), 'le paquet ne contient pas les paroles'
    return pk

def voice_audio(pk, sr):
    import librosa
    b64 = pk['voice'].split(',', 1)[1]
    with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
        f.write(base64.b64decode(b64)); path = f.name
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y

# ---------- 2. Paroles -> suite de lettres pour le modèle
def parse_lyrics(text, vocab):
    """Renvoie les syllabes (texte affiché, ligne) et, pour le modèle, la suite de lettres
    avec pour chaque syllabe l'indice de sa première et de sa dernière lettre."""
    syls, toks = [], []
    lines = [l for l in text.split('\n') if l.strip()]
    for li, line in enumerate(lines):
        for w in line.split():
            parts = [p for p in w.split('-') if p]
            if toks and '|' in vocab: toks.append('|')            # séparateur de mots du modèle
            for k, p in enumerate(parts):
                letters = [c for c in p.upper() if c in vocab and c != '|']
                first = len(toks); toks += letters
                syls.append({'text': p + ('~' if k < len(parts) - 1 else ''), 'line': li,
                             'a': first if letters else None, 'b': len(toks) - 1 if letters else None})
    return syls, toks

# ---------- 3. Alignement CTC (Viterbi) : chaque lettre reçoit ses trames
def ctc_align(logp, tok_ids, blank):
    """logp : (T, V) log-probabilités du modèle ; tok_ids : lettres du texte.
    Renvoie, pour chaque lettre, sa première et sa dernière trame."""
    T, L = logp.shape[0], len(tok_ids)
    S = 2 * L + 1
    lab = np.full(S, blank); lab[1::2] = tok_ids
    skip = np.zeros(S, bool)
    skip[3::2] = np.array(tok_ids[1:]) != np.array(tok_ids[:-1])  # on peut sauter le blanc entre deux lettres différentes
    NEG = -1e30
    dp = np.full(S, NEG); dp[0] = logp[0, blank]; dp[1] = logp[0, lab[1]]
    bp = np.zeros((T, S), np.int8)
    for t in range(1, T):
        c0 = dp
        c1 = np.concatenate([[NEG], dp[:-1]])
        c2 = np.where(skip, np.concatenate([[NEG, NEG], dp[:-2]]), NEG)
        stack = np.stack([c0, c1, c2])
        arg = stack.argmax(0)
        dp = stack[arg, np.arange(S)] + logp[t, lab]
        bp[t] = arg
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] < NEG / 2: raise RuntimeError("l'alignement a échoué (paroles trop longues pour l'audio ?)")
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= int(bp[t, s])
    span = [[None, None] for _ in range(L)]
    for t, st in enumerate(path):
        if st % 2:
            i = st // 2
            if span[i][0] is None: span[i][0] = t
            span[i][1] = t
    return span

# ---------- 4. Émissions du modèle, par morceaux de 20 s
def emissions(y16, model_name='facebook/wav2vec2-large-960h-lv60-self', log=print):
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f'Chargement du modèle de reconnaissance vocale ({dev})…')
    proc = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id
    sr, win, ov = 16000, 20 * 16000, 2 * 16000                 # morceaux de 20 s, 2 s de recouvrement
    outs, pos = [], 0
    while pos < len(y16):
        seg = y16[max(0, pos - ov):pos + win + ov]
        x = proc(seg, sampling_rate=sr, return_tensors='pt').input_values.to(dev)
        with torch.inference_mode():
            lp = torch.log_softmax(model(x).logits[0], -1).cpu().numpy()
        fps = lp.shape[0] / (len(seg) / sr)
        a = int(round((pos - max(0, pos - ov)) / sr * fps))
        b = a + int(round(min(win, len(y16) - pos) / sr * fps))
        outs.append(lp[a:b]); pos += win
        log(f'  écoute : {min(pos, len(y16)) / sr:.0f} / {len(y16) / sr:.0f} s')
    lp = np.concatenate(outs)
    return lp, len(y16) / sr / lp.shape[0], vocab, blank

# ---------- 5. Syllabes -> notes
ADVANCE = 0.10   # mesuré sur Roulette : la voix démarre ~0,1 s avant la lettre détectée


def build_notes(syls, span, sec, pitch_fn, act=None):
    times = []
    for s in syls:
        if s['a'] is None or span[s['a']][0] is None: times.append(None); continue
        st = max(0.0, span[s['a']][0] * sec - ADVANCE)   # le modèle repère la lettre un peu après l'attaque réelle
        en = (span[s['b']][1] + 1) * sec
        times.append([st, en])
    # syllabe sans lettre reconnue : placée entre ses voisines
    for i, t in enumerate(times):
        if t is None:
            prv = next((times[j][1] for j in range(i - 1, -1, -1) if times[j]), 0.0)
            nxt = next((times[j][0] for j in range(i + 1, len(times)) if times[j]), prv + 0.4)
            times[i] = [prv, max(prv + SYL_MIN, min(nxt, prv + 0.3))]
    out = []
    for i, (s, t) in enumerate(zip(syls, times)):
        st, en = t
        nxt = times[i + 1][0] if i + 1 < len(times) else en + 1
        # une syllabe dure tant que la voix continue (voyelle tenue), sans dépasser la suivante
        if s['text'].endswith('~'): en = max(en, nxt - 0.02)
        elif act is not None:
            f = int(en * 100)
            while f < len(act) and act[f] and f / 100 < min(nxt - 0.02, st + 4): f += 1
            en = max(en, f / 100)
        en = min(max(en, st + SYL_MIN), max(nxt - 0.01, st + SYL_MIN))
        out.append({'s': round(st, 3), 'd': round(en - st, 3), 'm': pitch_fn(st, en), 'syl': s['text'], 'line': s['line']})
    for k, o in enumerate(out):                                  # syllabe sans note nette : note voisine
        if o['m'] is None:
            o['m'] = next((x['m'] for x in out[k + 1:] if x['m'] is not None), None) or \
                     next((x['m'] for x in out[:k][::-1] if x['m'] is not None), 55)
    med = lambda v: float(np.median(v))
    ctr = med([o['m'] for o in out])                             # chaque phrase dans l'octave principale
    for L in set(o['line'] for o in out):
        ph = [o for o in out if o['line'] == L]
        k = round((ctr - med([o['m'] for o in ph])) / 12)
        for o in ph: o['m'] += 12 * k
    return out

# ---------- 4. Hauteur des notes
def pitch_track(y16):
    """Courbe de hauteur à 100 trames/s. FCPE (modèle entraîné sur du chant, robuste aux restes
    d'instruments) si disponible, sinon pYIN. Renvoie fn(st, en) -> note MIDI de la syllabe."""
    import librosa
    T = len(y16) // 160
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        mdl = spawn_bundled_infer_model(dev)
        with torch.no_grad():
            f0 = mdl.infer(torch.from_numpy(y16).float()[None, :, None].to(dev),
                           sr=16000, decoder_mode='local_argmax', threshold=0.006, f0_min=60, f0_max=1000,
                           interp_uv=False, output_interp_target_length=T)
        f0 = f0.squeeze().cpu().numpy(); how = 'fcpe'
    except Exception as e:
        print('FCPE indisponible, pYIN à la place :', e)
        f, vf, _ = librosa.pyin(y16, fmin=60, fmax=1000, sr=16000, frame_length=1600, hop_length=160)
        f0 = np.where(vf, np.nan_to_num(f), 0)[:T]; how = 'pyin'
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    db = 20 * np.log10(librosa.feature.rms(y=y16, frame_length=640, hop_length=160)[0][:T] + 1e-6)
    act = db > np.percentile(db[db > -60], 20) if np.any(db > -60) else db > -40
    def core(st, en):
        # la voyelle : on saute l'attaque (consonne, glissé) et la toute fin
        d = en - st; a = int((st + min(0.25 * d, 0.12)) * 100); b = max(a + 2, int((en - min(0.1 * d, 0.05)) * 100))
        return midi[a:b]
    def fn(st, en):
        m = core(st, en); m = m[~np.isnan(m)]
        if not len(m): return None
        votes = {}
        for x in m: r = int(round(x)); votes[r] = votes.get(r, 0) + 1 - abs(x - r)
        return max(votes, key=votes.get)
    fn.act, fn.midi, fn.how = act, midi, how
    return fn

def _steps(x, lam=4.0, minlen=7):
    """Découpe une courbe de hauteur (demi-tons, 100 trames/s) en paliers par programmation dynamique :
    coût = écart au palier + pénalité par palier. Une petite ondulation (vibrato) reste dans un palier,
    une vraie note de passage, même brève (70 ms), devient un palier."""
    n = len(x); c1 = np.concatenate([[0], np.cumsum(x)]); c2 = np.concatenate([[0], np.cumsum(x * x)])
    best = np.full(n + 1, np.inf); best[0] = 0; arg = np.zeros(n + 1, int)
    for j in range(minlen, n + 1):
        i = np.arange(0, j - minlen + 1)
        v = best[i] + (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / (j - i) + lam
        k = int(np.argmin(v)); best[j] = v[k]; arg[j] = i[k]
    if not np.isfinite(best[n]): return [[0, n, int(round(float(np.median(x))))]]
    out, j = [], n
    while j > 0: i = arg[j]; out.append([i, j, int(round(float(np.median(x[i:j]))))]); j = i
    return out[::-1]

def split_melismas(notes, midi, min_note=0.08):
    """Une syllabe tenue qui change de hauteur (vocalise, petit arpège) devient plusieurs notes liées."""
    out = []
    for n in notes:
        a, b = int(n['s'] * 100), int((n['s'] + n['d']) * 100)
        x = midi[a:b].copy(); ok = ~np.isnan(x)
        if b - a < 2 * 7 or ok.mean() < 0.5: out.append(n); continue
        x = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
        st = _steps(x)
        def merge():
            k = 0
            while k < len(st) - 1:                       # deux paliers voisins sur la même note : un seul
                if st[k][2] == st[k + 1][2]: st[k][1] = st[k + 1][1]; del st[k + 1]
                else: k += 1
        merge()
        changed = True
        while changed and len(st) > 1:
            changed = False
            for k, (i, j, m) in enumerate(st):
                short = (j - i) / 100 < min_note
                scoop = k == 0 and (j - i) / 100 < 0.15 and 0 < st[1][2] - m <= 3          # attaque par en dessous
                droop = k == len(st) - 1 and (j - i) / 100 < 0.15 and 0 < st[k - 1][2] - m <= 3   # voix qui retombe en fin de note
                jump = abs(m - st[k - 1 if k else 1][2]) > 7                              # saut aberrant
                if short or scoop or droop or jump:
                    nb = k - 1 if k and (k == len(st) - 1 or st[k - 1][1] - st[k - 1][0] >= st[k + 1][1] - st[k + 1][0]) else k + 1
                    if nb < k: st[nb][1] = j
                    else: st[nb][0] = i
                    del st[k]; merge(); changed = True; break
        if len(st) < 2: out.append(n); continue
        for k, (i, j, m) in enumerate(st):
            s0 = n['s'] if k == 0 else n['s'] + i / 100
            s1 = n['s'] + n['d'] if k == len(st) - 1 else n['s'] + j / 100
            o = dict(n, s=round(s0, 3), d=round(s1 - s0, 3), m=m)
            if k: o.update(syl='', cont=True)
            out.append(o)
    return out

def fold_outliers(notes):
    """Une note isolée à plus d'une demi-octave du reste de sa phrase est presque toujours une
    erreur d'octave (souffle, attaque) : on la ramène dans l'octave de la phrase."""
    from collections import defaultdict
    by = defaultdict(list)
    for n in notes: by[n['line']].append(n)
    for ns in by.values():
        med = float(np.median([n['m'] for n in ns]))
        for n in ns:
            while n['m'] - med > 7: n['m'] -= 12
            while med - n['m'] > 7: n['m'] += 12

def harmonize_repeats(notes):
    """Les refrains reviennent plusieurs fois : là où la majorité des répétitions s'accorde
    sur une note, on l'applique aux autres (une erreur isolée est corrigée)."""
    from collections import Counter, defaultdict
    lines = defaultdict(list)
    for n in notes:
        if not n.get('cont'): lines[n['line']].append(n)
    groups = defaultdict(list)
    for L, ns in lines.items():
        groups[' '.join(re.sub(r'[^a-z~]', '', n['syl'].lower()) for n in ns)].append(ns)
    fixed = 0
    for reps in groups.values():
        if len(reps) < 3: continue
        for i in range(len(reps[0])):
            col = [r[i]['m'] for r in reps]
            val, c = Counter(col).most_common(1)[0]
            if c * 2 > len(col):
                for r in reps:
                    if r[i]['m'] != val and not any(x.get('cont') for x in notes if x['line'] == r[i]['line'] and x['s'] > r[i]['s'] and x['s'] < r[i]['s'] + r[i]['d'] + 0.01):
                        r[i]['m'] = val; fixed += 1
    return fixed

def run(raw_bytes, log=print, emit=emissions):
    import librosa
    pk = read_pack(raw_bytes)
    log(f"Paquet : {pk['title']}")
    y16 = voice_audio(pk, 16000)
    lp, sec, vocab, blank = emit(y16, log=log)
    syls, toks = parse_lyrics(pk['lyrics'], vocab)
    log(f'{len(syls)} syllabes, {len(toks)} lettres à placer sur {lp.shape[0]} trames')
    span = ctc_align(lp, [vocab[c] for c in toks], blank)
    log('Calcul des notes…')
    pf = pitch_track(y16)
    notes = build_notes(syls, span, sec, pf, pf.act)
    notes = split_melismas(notes, pf.midi)
    fold_outliers(notes)
    fixed = harmonize_repeats(notes)
    log(f'Hauteur : {pf.how}, {sum(1 for n in notes if n.get("cont"))} vocalises découpées, {fixed} notes de refrain harmonisées')
    pk['notes'] = notes; pk['version'] = 7; pk['aligned_by'] = 'wav2vec2-ctc + ' + pf.how
    return pk
