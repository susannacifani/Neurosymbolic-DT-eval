"""Trajectory Transformer (Janner, Li, Levine, NeurIPS 2021) per la griglia 7x7, sugli stessi dataset, test e
grounder del DT (DT/decision_transformer.py).

Stato: l'osservazione passa in un autoencoder allenato offline solo sulle osservazioni delle traiettorie di
training (TT/observation_ae.py, senza reward e senza simboli) e poi congelato; il latente (D numeri) e' lo
stato del TT. Come nel TT ogni dimensione e' discretizzata in N_BINS bin per quantili.
Una traiettoria di T azioni sono T+1 righe di token (l'ultima e' l'osservazione finale, senza azione):
  z_1 .. z_D   latente dell'osservazione s_t
  q            solo TT+Oracle / TT+NRM: stato dell'automa dopo aver letto il simbolo di s_t. Non lo prevede il
               TT: lo calcola l'automa, sui dati veri e negli stati immaginati (simbolo vero dell'osservazione
               decodificata per l'Oracle, simbolo del grounder per NRM). Nessuna loss su q.
  r            reward r_(t-1) dell'azione che ha portato in s_t (0 per t = 0); un token per valore distinto
  V            valore di s_t: sum_k gamma^k r_(t+k) (0 nell'osservazione finale), N_BINS bin per quantili
  a            azione a_t (nell'ultima riga non c'e': esclusa dalla loss)
Rispetto al TT originale (ordine s, a, r, R) il reward e' spostato dopo lo stato in cui porta: la sequenza ha
le stesse informazioni, ognuna dove diventa osservabile, ma il reward si prevede dopo aver immaginato lo stato
successivo (e, con l'automa, il suo stato q), invece di dover indovinare dall'azione dove si finisce.
Dopo una traiettoria che termina (successo o fallimento, flag terminals del dataset) si aggiungono HORIZON
righe assorbenti: stessa osservazione finale, reward 0, valore 0, azione esclusa dalla loss. Senza, il modello
non ha mai visto cosa succede dopo la fine e nella pianificazione immagina altri reward dopo il successo.
V e' solo un obiettivo: in input lo slot V ha sempre lo stesso token. Altrimenti il modello impara
V_t = r_t + gamma V_(t+1) e copia i valori dal contesto, che nella pianificazione contiene valori previsti:
un solo valore sbagliato blocca tutti i successivi.
Training: teacher forcing su tutti i token (cross-entropy; azioni con peso ACTION_WEIGHT come nel codice
ufficiale), finestre di CONTEXT + HORIZON righe che partono da ogni passo (come nel codice ufficiale).
Azione: beam search. Da ogni fascio si espandono le azioni che coprono la frazione CDF_ACT della probabilita';
lo stato successivo si genera con il token piu' probabile (k_obs = 1); reward e valore sono stimati con il
valore atteso dei loro token; si tengono i BEAM_WIDTH fasci con reward scontato cumulato + valore piu' alti;
si esegue la prima azione del fascio migliore e si ripianifica a ogni passo.

Output come il DT, in TT/<State>/<reward>/task<N>/seed<S>/ (TT) oppure
TT/automaton_state/<true|grounder>/<State>/<reward>/task<N>/seed<S>/ (TT+Oracle, TT+NRM):
  tt_model/tt_<dataset>.pth, log/train_log_<dataset>.txt, eval/eval_<dataset>.csv, eval/eval_summary_<dataset>.txt
"""
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

TT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TT_DIR.parent / "DT"))
from decision_transformer import (GridWorldEnv, cell_codes, dataset_path, device, formulas,  # noqa: E402
                                  grounder_path, make_tracker, test_path)
from observation_ae import decode_codes, decode_images, encode_codes, load_or_train_ae  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

NUM_ACTIONS = 4
NUM_EVAL_EPISODES = 500
GAMMA = 0.99
# iperparametri del codice ufficiale (config/offline.py; n_embd 32 per head x 4 head = 128, come nel paper)
N_BINS = 100
N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.1
BATCH_SIZE = 256
LR = 6e-4
WARMUP_FRAC = 0.1            # lr lineare da 0 a LR nel primo 10% degli step, poi coseno fino a LR / 10
ACTION_WEIGHT = 5.0
CONTEXT = 20                 # righe di contesto, compresa quella attuale: come K del DT (il TT originale usa 5
                             # transizioni, ma in MuJoCo lo stato e' markoviano; qui senza automa il reward no)
HORIZON = 5                  # transizioni pianificate
BEAM_WIDTH = 32
CDF_ACT = 0.6
MAX_EPOCHS = 50              # un'epoch = tutte le finestre (una per ogni passo iniziale)
SAVE_EPOCHS = (20, 30, 40)
IMAG_EVAL = 1000             # transizioni di validation per l'accuratezza degli stati immaginati
EVAL_CHUNK = 100             # episodi pianificati insieme (con la cache a prefisso condiviso ~3.7 GB a contesto
                             # 20; oltre la memoria della GPU, su WSL il driver la resetta)
MICRO_TOKENS = 64 * 500      # token per pezzo di batch: oltre, il batch si divide e i gradienti si accumulano
                             # (stesso batch effettivo; kernel piu' corti, che il driver di Windows/WSL non
                             # interrompe per timeout)


# ---------------------------------------------------------------------------
# Percorsi
# ---------------------------------------------------------------------------
# cartella dei risultati: TT/ (oppure TT_RESULTS_DIR, per esempio per prove che non vanno tra i risultati)
RESULTS_DIR = Path(os.environ.get("TT_RESULTS_DIR", TT_DIR))


def run_dir(state_type, reward_type, task, seed, automaton=None):
    base = RESULTS_DIR if automaton is None else RESULTS_DIR / "automaton_state" / automaton
    return base / state_type.capitalize() / reward_type / f"task{task}" / f"seed{seed}"


def output_paths(state_type, reward_type, task, dataset, seed, automaton=None, out_dir=None):
    d = Path(out_dir) if out_dir else run_dir(state_type, reward_type, task, seed, automaton)
    return {"model": d / "tt_model" / f"tt_{dataset}.pth", "log": d / "log" / f"train_log_{dataset}.txt",
            "csv": d / "eval" / f"eval_{dataset}.csv", "summary": d / "eval" / f"eval_summary_{dataset}.txt"}


# ---------------------------------------------------------------------------
# Discretizzazione
# ---------------------------------------------------------------------------
class Quantile:
    """N_BINS bin per dimensione con lo stesso numero di passi in ognuno; un valore torna alla media del bin"""

    def __init__(self, x):                     # x: (n, D)
        x = np.asarray(x, dtype=np.float64)
        self.edges = np.quantile(x, np.linspace(0, 1, N_BINS + 1), axis=0).T      # (D, N+1)
        idx = self.encode(x)
        self.centers = np.zeros((x.shape[1], N_BINS))
        for j in range(x.shape[1]):
            mid = (self.edges[j, :-1] + self.edges[j, 1:]) / 2
            sums = np.bincount(idx[:, j], x[:, j], N_BINS)
            cnt = np.bincount(idx[:, j], minlength=N_BINS)
            self.centers[j] = np.where(cnt > 0, sums / np.maximum(cnt, 1), mid)

    def encode(self, x):
        x = np.asarray(x, dtype=np.float64)
        return np.stack([np.clip(np.searchsorted(self.edges[j], x[:, j], side="right") - 1, 0, N_BINS - 1)
                         for j in range(x.shape[1])], 1)

    def decode(self, idx):
        idx = np.asarray(idx)
        return np.stack([self.centers[j][idx[:, j]] for j in range(idx.shape[1])], 1)


# ---------------------------------------------------------------------------
# Modello: GPT con cache di chiavi e valori per la beam search
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD),
                                 nn.Dropout(DROPOUT))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, N_HEAD, C // N_HEAD).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        # attenzione fusa di PyTorch: stessi risultati di quella esplicita (differenze ~1e-6), deterministica
        # (verificato: gradienti identici bit per bit fra due esecuzioni), ~6 volte piu' veloce nel training.
        # Senza cache e' causale; con la cache si aggiunge un token alla volta, che vede tutti i precedenti
        assert cache is None or T == 1
        y = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=DROPOUT if self.training else 0.0,
                                                       is_causal=cache is None)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        return x + self.mlp(self.ln2(x)), (k, v)


class GPT(nn.Module):
    def __init__(self, slot_sizes, block_size, v_slot):
        super().__init__()
        self.slot_sizes = list(slot_sizes)                 # valori possibili di ogni token della riga
        self.tdim = len(self.slot_sizes)
        self.v_slot = v_slot                               # V: in input sempre il token 0
        self.block_size = block_size
        self.tok = nn.Embedding(self.tdim * N_BINS, N_EMBD)
        self.pos = nn.Parameter(torch.zeros(1, block_size, N_EMBD))
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, N_BINS)
        valid = torch.zeros(self.tdim, N_BINS, dtype=torch.bool)
        for s, n in enumerate(self.slot_sizes):
            valid[s, :n] = True
        self.register_buffer("valid", valid)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, values, start=0, cache=None):
        """values: (B, T) valori dei token a partire dalla posizione start della sequenza; restituisce i
        logits del token successivo a ogni posizione (solo i valori ammessi per il suo slot) e la cache"""
        B, T = values.shape
        pos = torch.arange(start, start + T, device=values.device)
        slot = pos % self.tdim
        values = values.masked_fill(slot == self.v_slot, 0)
        x = self.drop(self.tok(values + slot * N_BINS) + self.pos[:, start:start + T])
        new_cache = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, None if cache is None else cache[i])
            new_cache.append(kv)
        logits = self.head(self.ln(x))
        nxt = (slot + 1) % self.tdim
        return logits.masked_fill(~self.valid[nxt], float("-inf")), new_cache


def topk_per_group(group, score, k):
    """indici dei k punteggi piu' alti di ogni gruppo, ordinati per gruppo (gruppi = interi 0..G-1)"""
    order = torch.argsort(score, descending=True, stable=True)
    order = order[torch.argsort(group[order], stable=True)]
    g = group[order]
    rank = torch.arange(len(g), device=g.device) - torch.searchsorted(g, g)
    return order[rank < k]


def transition_table(tracker):
    """(stati, simboli + 1): stato canonico dopo aver letto il simbolo; l'ultima colonna (indice -1, nessun
    simbolo) lascia lo stato com'e'"""
    inv = {c: q for q, c in tracker.canonical.items()}
    n_sym = len(tracker.env.dictionary_symbols)
    return np.array([[tracker.canonical[tracker.step(inv[c], s)] for s in range(n_sym)] + [c]
                     for c in range(tracker.num_states)], dtype=np.int64)


# ---------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------
def split_keys(h5_path, seed):
    """stesso split del DT: 80% delle traiettorie al training, 20% alla validation"""
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f.keys(), key=int)
    random.Random(seed).shuffle(keys)
    s = int(0.8 * len(keys))
    return keys[:s], keys[s:]


def load_trajectories(h5_path, keys):
    """codici delle T+1 osservazioni (compresa la finale), T azioni, T reward"""
    out = []
    with h5py.File(h5_path, "r") as f:
        for k in keys:
            g = f[k]
            grid, pos = g["grid"][:].astype(np.int64), g["positions"][:].astype(np.int64)
            out.append({"codes": cell_codes(grid, pos), "actions": g["actions"][:].astype(np.int64),
                        "rewards": g["rewards"][:].astype(np.float64), "terminal": bool(g["terminals"][-1])})
    return out


def state_values(rewards):
    """V_t = sum_k gamma^k r_(t+k) per t = 0..T (V_T = 0)"""
    v = np.zeros(len(rewards) + 1)
    for t in range(len(rewards) - 1, -1, -1):
        v[t] = rewards[t] + GAMMA * v[t + 1]
    return v


class Tokenizer:
    """dai dati alle righe di token; si costruisce sulle traiettorie di training"""

    def __init__(self, ae, state_type, trajs, tracker, absorb=HORIZON):
        self.ae, self.state_type, self.tracker = ae, state_type, tracker
        self.absorb = absorb
        z = encode_codes(ae, np.concatenate([t["codes"] for t in trajs]))
        self.z = Quantile(z)
        self.rewards = np.unique(np.concatenate([[0.0]] + [t["rewards"] for t in trajs]))
        self.v = Quantile(np.concatenate([state_values(t["rewards"]) for t in trajs])[:, None])
        self.D = z.shape[1]
        n_q = [tracker.num_states] if tracker else []
        self.q_slot = self.D if tracker else None
        self.r_slot = self.D + len(n_q)
        self.v_slot = self.r_slot + 1
        self.a_slot = self.r_slot + 2
        self.slot_sizes = [N_BINS] * self.D + n_q + [len(self.rewards), N_BINS, NUM_ACTIONS]
        self.tdim = len(self.slot_sizes)

    def reward_token(self, r):
        return np.abs(self.rewards[None] - np.asarray(r, dtype=np.float64).reshape(-1)[:, None]).argmin(1)

    def state_tokens(self, codes):
        return self.z.encode(encode_codes(self.ae, codes))

    def trajectory(self, t):
        """(righe (T+1, tdim), maschera della loss (T+1, tdim))"""
        T = len(t["actions"])
        cols = [self.state_tokens(t["codes"])]
        if self.tracker:
            cols.append(self.tracker.states_from_symbols(self.tracker.symbols(t["codes"]))[:, None])
        cols += [self.reward_token(np.concatenate([[0.0], t["rewards"]]))[:, None],
                 self.v.encode(state_values(t["rewards"])[:, None]),
                 np.concatenate([t["actions"], [0]])[:, None]]
        rows = np.concatenate(cols, 1).astype(np.int64)
        mask = np.ones((T + 1, self.tdim), dtype=bool)
        mask[T, self.a_slot] = False               # l'osservazione finale non ha azione
        if t["terminal"]:
            # righe assorbenti: dopo la fine niente piu' reward
            absorb = np.repeat(rows[-1:], self.absorb, axis=0)
            absorb[:, self.r_slot] = self.reward_token([0.0])[0]
            absorb[:, self.v_slot] = self.v.encode(np.zeros((1, 1)))[0, 0]
            absorb[:, self.a_slot] = 0
            am = np.ones_like(absorb, dtype=bool)
            am[:, self.a_slot] = False
            rows, mask = np.concatenate([rows, absorb]), np.concatenate([mask, am])
        return rows, mask

    def config(self):
        return {"z_edges": self.z.edges, "z_centers": self.z.centers, "rewards": self.rewards,
                "v_edges": self.v.edges, "v_centers": self.v.centers, "slot_sizes": self.slot_sizes,
                "v_slot": self.v_slot}


def loss_weights(tok):
    w = np.ones(tok.tdim, dtype=np.float32)
    w[tok.a_slot] = ACTION_WEIGHT
    if tok.tracker:
        w[tok.q_slot] = 0.0                # q lo calcola l'automa: nessuna loss
    return torch.from_numpy(w)


@torch.no_grad()
def imagined_accuracy(model, tok, seqs, k=4):
    """stato successivo immaginato (D token generati col piu' probabile, come nella beam search) dopo k
    righe vere: percentuale di stati esatti e di osservazioni decodificate giuste"""
    seqs = [s for s, _ in seqs if len(s) > k][:IMAG_EVAL]
    X = np.stack([s[:k + 1].reshape(-1) for s in seqs])
    pre = torch.from_numpy(X[:, :k * tok.tdim]).to(device)
    true_z = X[:, k * tok.tdim:k * tok.tdim + tok.D]
    logits, cache = model(pre)
    gen, pos = [], k * tok.tdim
    for _ in range(tok.D):
        t_ = logits[:, -1].argmax(-1)
        gen.append(t_)
        logits, cache = model(t_[:, None], pos, cache)
        pos += 1
    gen = torch.stack(gen, 1).cpu().numpy()
    obs = decode_codes(tok.ae, tok.z.decode(gen)) == decode_codes(tok.ae, tok.z.decode(true_z))
    return 100 * (gen == true_z).all(1).mean(), 100 * obs.reshape(len(gen), -1).all(1).mean()


def batch_windows(seqs, L, starts):
    """finestre di L righe di seqs[i] = (righe, maschera) dalla riga starts[i]; padding a destra"""
    B, tdim = len(seqs), seqs[0][0].shape[1]
    x = np.zeros((B, L * tdim), dtype=np.int64)
    m = np.zeros((B, L * tdim), dtype=bool)
    for i, (s, mk) in enumerate(seqs):
        w, wm = s[starts[i]:starts[i] + L].reshape(-1), mk[starts[i]:starts[i] + L].reshape(-1)
        x[i, :len(w)], m[i, :len(w)] = w, wm
    return torch.from_numpy(x), torch.from_numpy(m)


# bfloat16 solo dove la GPU lo supporta in hardware (compute capability >= 8, es. RTX 4090 del server); sulle GPU
# piu' vecchie (es. Quadro RTX 6000 del cluster, 7.5) e' emulato e ~30 volte piu' lento, quindi si resta in float32
AMP = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def window_loss(model, x, m, w, per_slot=False, total_weight=None):
    """loss pesata; con total_weight la somma dei pesi e' quella dell'intero batch (accumulo dei gradienti)"""
    x, m = x.to(device), m.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        logits, _ = model(x[:, :-1])
    logits = logits.float()
    target, mask = x[:, 1:], m[:, 1:]
    slot = (torch.arange(1, x.shape[1], device=device) % model.tdim).expand_as(target)
    ce = nn.functional.cross_entropy(logits.reshape(-1, N_BINS), target.reshape(-1), reduction="none")
    wt = w.to(device)[slot].reshape(-1) * mask.reshape(-1)
    loss = (ce * wt).sum() / (wt.sum().clamp(min=1e-8) if total_weight is None else total_weight)
    if not per_slot:
        return loss
    sl, mk = slot.reshape(-1), mask.reshape(-1)
    return loss, {s: (ce[(sl == s) & mk].sum().item(), ((sl == s) & mk).sum().item()) for s in range(model.tdim)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(state_type, reward_type, task, dataset, seed=0, automaton=None, max_epochs=MAX_EPOCHS,
          save_epochs=SAVE_EPOCHS, out_dir=None, horizon=HORIZON, context=CONTEXT):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    paths = output_paths(state_type, reward_type, task, dataset, seed, automaton, out_dir)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    h5 = dataset_path(reward_type, task, dataset)
    tr_keys, va_keys = split_keys(h5, seed)
    tr, va = load_trajectories(h5, tr_keys), load_trajectories(h5, va_keys)
    ae = load_or_train_ae(state_type, task, dataset, seed, np.concatenate([t["codes"] for t in tr]))
    grounder = str(grounder_path(state_type, reward_type, task, dataset, seed)) if automaton == "grounder" else None
    tracker = make_tracker(automaton, state_type, reward_type, task, grounder)
    tok = Tokenizer(ae, state_type, tr, tracker, absorb=horizon)
    tr_seq, va_seq = [tok.trajectory(t) for t in tr], [tok.trajectory(t) for t in va]
    L = context + horizon
    torch.manual_seed(seed)
    model = GPT(tok.slot_sizes, L * tok.tdim, tok.v_slot).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    # tutte le finestre: una per ogni riga iniziale di ogni traiettoria di training
    windows = np.array([(i, st) for i, (q, _) in enumerate(tr_seq) for st in range(len(q))], dtype=np.int64)
    steps_per_epoch = -(-len(windows) // BATCH_SIZE)
    total = max_epochs * steps_per_epoch
    warm = max(1, int(WARMUP_FRAC * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    w = loss_weights(tok)
    micro = max(1, min(BATCH_SIZE, MICRO_TOKENS // (L * tok.tdim)))
    rng = np.random.default_rng(seed)
    # validation fissa: ogni traiettoria a blocchi di L righe dall'inizio
    va_starts = [(i, s) for i, (q, _) in enumerate(va_seq) for s in range(0, len(q), L)]
    names = {tok.r_slot: "r", tok.v_slot: "V", tok.a_slot: "a"}
    config = {"state_type": state_type, "reward_type": reward_type, "task": task, "dataset": dataset,
              "seed": seed, "automaton": automaton, "grounder": grounder, "context": context, "horizon": horizon,
              "n_layer": N_LAYER, "n_head": N_HEAD, "n_embd": N_EMBD, "batch_size": BATCH_SIZE, "lr": LR,
              "action_weight": ACTION_WEIGHT, "n_bins": N_BINS, "gamma": GAMMA, "max_epochs": max_epochs,
              "latent_dim": tok.D, "absorbing_rows": tok.absorb}
    t_start = time.time()
    with open(paths["log"], "w") as log:
        def write(msg):
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        write(f"Dataset: {h5}")
        write("Config: " + ", ".join(f"{k}={v}" for k, v in config.items()))
        write(f"Trajectories train: {len(tr_seq)} | val: {len(va_seq)} | windows/epoch: {len(windows)} | "
              f"steps/epoch: {steps_per_epoch} | tokens/row: {tok.tdim} | "
              f"parameters: {sum(p.numel() for p in model.parameters()):,}")
        for epoch in range(1, max_epochs + 1):
            t0 = time.time()
            model.train()
            order = windows[rng.permutation(len(windows))]
            losses = []
            for b in range(0, len(order), BATCH_SIZE):
                part = order[b:b + BATCH_SIZE]
                x, m = batch_windows([tr_seq[i] for i in part[:, 0]], L, part[:, 1])
                # peso totale del batch (per accumulare i gradienti dei pezzi con la stessa normalizzazione)
                slot = torch.arange(1, x.shape[1]) % tok.tdim
                tw = (w[slot][None] * m[:, 1:]).sum().clamp(min=1e-8).to(device)
                opt.zero_grad()
                loss = 0.0
                for mb in range(0, len(x), micro):
                    l_ = window_loss(model, x[mb:mb + micro], m[mb:mb + micro], w, total_weight=tw)
                    l_.backward()
                    loss += l_.detach()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                vl, n, ps = 0.0, 0, {}
                vb = max(1, 4 * micro)
                for b in range(0, len(va_starts), vb):
                    part = va_starts[b:b + vb]
                    x, m = batch_windows([va_seq[i] for i, _ in part], L, [s for _, s in part])
                    l_, d_ = window_loss(model, x, m, w, per_slot=True)
                    vl += l_.item() * len(part)
                    n += len(part)
                    for s, (a_, c_) in d_.items():
                        ps[s] = (ps.get(s, (0, 0))[0] + a_, ps.get(s, (0, 0))[1] + c_)
                img_state, img_obs = imagined_accuracy(model, tok, va_seq)
            per = " ".join(f"{names[s]} {ps[s][0] / max(1, ps[s][1]):.3f}" for s in names)
            write(f"Epoch {epoch:03d} | Train loss: {np.mean(losses):.4f} | Val loss: {vl / n:.4f} ({per}) | "
                  f"imagined next state: {img_state:.1f}% exact, {img_obs:.1f}% obs | {time.time() - t0:.1f}s")
            if epoch in save_epochs or epoch == max_epochs:
                mp = paths["model"] if epoch == max_epochs else output_paths(
                    state_type, reward_type, task, dataset, seed, automaton,
                    paths["model"].parents[1] / f"epoch{epoch:03d}")["model"]
                mp.parent.mkdir(parents=True, exist_ok=True)
                tmp = mp.with_suffix(".pth.tmp")
                torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            "config": config, "tokenizer": tok.config(), "epoch": epoch}, tmp)
                os.replace(tmp, mp)
        write(f"Training time: {(time.time() - t_start) / 60:.1f} min")
    return paths["model"]


# ---------------------------------------------------------------------------
# Pianificazione e valutazione
# ---------------------------------------------------------------------------
class PrefixBeamCache:
    """Cache della beam search. Il contesto reale (prefisso) e' lo stesso per tutti i fasci di un episodio: le sue
    chiavi e valori si tengono una volta per episodio, e per ogni fascio solo quelli dei token immaginati.
    L'attenzione di un fascio e' la softmax sulle chiavi del prefisso del suo episodio piu' le sue: identica a
    quella con la cache copiata per ogni fascio, ma legge il prefisso una volta per episodio invece che una per
    fascio (la lettura della cache e' quasi tutto il tempo della pianificazione)."""

    def __init__(self, model, prefix_cache):
        self.m = model
        self.pk = [k for k, _ in prefix_cache]                 # (E, head, P, d)
        self.pv = [v for _, v in prefix_cache]
        self.E = self.pk[0].shape[0]
        self.sk = [None] * len(self.pk)                         # (N, head, S, d), token immaginati
        self.sv = [None] * len(self.pk)
        self.ep = torch.arange(self.E, device=self.pk[0].device)

    def select(self, idx):
        """tiene (e ripete) i fasci idx; i fasci devono restare raggruppati per episodio, in ordine"""
        self.ep = self.ep[idx]
        if self.sk[0] is not None:
            self.sk = [k[idx] for k in self.sk]
            self.sv = [v[idx] for v in self.sv]

    def step(self, values, pos):
        """un token per fascio (values: (N,)) alla posizione pos; logits (N, 1, N_BINS) del token successivo"""
        m, ep, N = self.m, self.ep, len(values)
        slot = pos % m.tdim
        if slot == m.v_slot:
            values = torch.zeros_like(values)
        x = (m.tok(values + slot * N_BINS) + m.pos[0, pos])[:, None]          # (N, 1, C)
        counts = torch.bincount(ep, minlength=self.E)
        M = int(counts.max())
        within = torch.arange(N, device=ep.device) - (torch.cumsum(counts, 0) - counts)[ep]
        C = x.shape[-1]
        d = C // N_HEAD
        for i, blk in enumerate(m.blocks):
            q, k, v = blk.qkv(blk.ln1(x)).view(N, 1, 3, N_HEAD, d).permute(2, 0, 3, 1, 4)   # (N, head, 1, d)
            self.sk[i] = k if self.sk[i] is None else torch.cat([self.sk[i], k], 2)
            self.sv[i] = v if self.sv[i] is None else torch.cat([self.sv[i], v], 2)
            scale = d ** -0.5
            # prefisso: query raggruppate per episodio (E, M, head, d), una lettura del prefisso per episodio
            qpad = q.new_zeros(self.E, M, N_HEAD, d)
            qpad[ep, within] = q[:, :, 0]
            s_pre = torch.einsum("emhd,ehpd->ehmp", qpad, self.pk[i])[ep, :, within] * scale   # (N, head, P)
            s_suf = (q @ self.sk[i].transpose(-1, -2))[:, :, 0] * scale                      # (N, head, S)
            w = torch.cat([s_pre, s_suf], -1).softmax(-1)
            P = s_pre.shape[-1]
            wpad = w.new_zeros(self.E, N_HEAD, M, P)
            wpad[ep, :, within] = w[..., :P]
            o = (wpad @ self.pv[i])[ep, :, within] + (w[..., P:, None] * self.sv[i]).sum(2)   # (N, head, d)
            x = x + blk.proj(o.reshape(N, 1, C))
            x = x + blk.mlp(blk.ln2(x))
        logits = m.head(m.ln(x))
        return logits.masked_fill(~m.valid[(slot + 1) % m.tdim], float("-inf"))


class Planner:
    def __init__(self, model, tok, horizon):
        self.m, self.tok, self.H = model, tok, horizon
        self.r_values = torch.tensor(tok.rewards, dtype=torch.float32, device=device)
        self.v_values = torch.tensor(tok.v.centers[0], dtype=torch.float32, device=device)
        self.table = transition_table(tok.tracker) if tok.tracker else None
        self.debug = None          # lista: per ogni chiamata, dettagli del primo episodio (solo diagnosi)

    def imagined_q(self, z_tokens, q):
        """stato (canonico) dell'automa negli stati immaginati: si decodifica il latente e se ne da' il
        simbolo all'automa.
        NRM, image: il grounder riceve l'immagine decodificata (come le osservazioni vere, senza passare
        per la griglia). Oracle e symbolic: simbolo dei codici decodificati (per l'Oracle in image, codici
        della casella piu' simile: l'Oracle e' privilegiato per definizione); se nei codici decodificati
        non c'e' l'agente (simbolo < 0) l'automa resta fermo."""
        z = self.tok.z.decode(z_tokens)
        g = self.tok.tracker.grounder
        if self.tok.state_type == "image" and g is not None:
            img = decode_images(self.tok.ae, z)
            with torch.no_grad():
                syms = torch.cat([g.classifier(g.features(img[i:i + 2048])).argmax(-1)
                                  for i in range(0, len(img), 2048)]).cpu().numpy()
        else:
            syms = np.asarray(self.tok.tracker.symbols(decode_codes(self.tok.ae, z)), dtype=np.int64)
        return self.table[q, np.where(syms < 0, -1, syms)]

    @torch.no_grad()
    def plan(self, prefix, q=None):
        """prefix: (E, P) token del contesto, che finisce con la riga attuale senza l'azione (z, [q], r, V);
        q: stato canonico dell'automa di ogni episodio (solo con l'automa). Restituisce la prima azione del
        fascio migliore di ogni episodio."""
        E, P = prefix.shape
        tok, H = self.tok, self.H
        logits, cache = self.m(prefix)
        bc = PrefixBeamCache(self.m, cache)
        last = logits[:, -1]                                 # prevede l'azione
        ep = torch.arange(E, device=device)                  # episodio di ogni fascio
        cum = torch.zeros(E, device=device)
        first_a = torch.full((E,), -1, device=device, dtype=torch.long)
        pos = P
        dbg = {}
        for h in range(H):
            # azioni: quelle che coprono CDF_ACT della probabilita' (almeno la piu' probabile)
            pa = last[:, :NUM_ACTIONS].softmax(-1)
            sp, order = pa.sort(-1, descending=True)
            keep_sorted = (sp.cumsum(-1) - sp) < CDF_ACT
            keep = torch.zeros_like(keep_sorted).scatter(1, order, keep_sorted)
            beam, act = keep.nonzero(as_tuple=True)
            bc.select(beam)
            ep, cum, first_a = ep[beam], cum[beam], first_a[beam]
            if q is not None:
                q = q[beam.cpu().numpy()]
            first_a = torch.where(first_a < 0, act, first_a)
            logits = bc.step(act, pos)
            pos += 1
            # stato successivo, token per token, il piu' probabile
            z = []
            for _ in range(tok.D):
                t_ = logits[:, -1].argmax(-1)
                z.append(t_)
                logits = bc.step(t_, pos)
                pos += 1
            if self.debug is not None and h == 0:
                zz = torch.stack(z, 1).cpu().numpy()
                cc = decode_codes(tok.ae, tok.z.decode(zz)).reshape(len(zz), -1).argmax(1)
                sel0 = (ep == 0).cpu().numpy()
                dbg_pos = dict(zip(act[ep == 0].tolist(), [divmod(int(c), 7) for c in cc[sel0]]))
            if tok.tracker:
                q = self.imagined_q(torch.stack(z, 1).cpu().numpy(), q)
                if self.debug is not None and h == 0:
                    dbg_q = dict(zip(act[ep == 0].tolist(), q[(ep == 0).cpu().numpy()].tolist()))
                logits = bc.step(torch.from_numpy(q).to(device), pos)
                pos += 1
            # reward dell'azione (dopo lo stato in cui porta) e valore del nuovo stato
            pr = logits[:, -1, :len(tok.rewards)].softmax(-1)
            r_tok = pr.argmax(-1)
            exp_r = pr @ self.r_values
            logits = bc.step(r_tok, pos)
            pos += 1
            exp_v = logits[:, -1].softmax(-1) @ self.v_values
            cum = cum + GAMMA ** h * exp_r
            score = cum + GAMMA ** (h + 1) * exp_v
            if self.debug is not None and h == 0:
                sel = ep == 0
                dbg = {"r0": dict(zip(act[sel].tolist(), exp_r[sel].tolist())),
                       "v0": dict(zip(act[sel].tolist(), exp_v[sel].tolist())), "pos": dbg_pos,
                       "q": dbg_q if tok.tracker else {}}
            keep_idx = topk_per_group(ep, score, BEAM_WIDTH)
            ep, cum, first_a, score = ep[keep_idx], cum[keep_idx], first_a[keep_idx], score[keep_idx]
            if h == H - 1:
                break
            bc.select(keep_idx)
            if q is not None:
                q = q[keep_idx.cpu().numpy()]
            logits = bc.step(torch.zeros(len(keep_idx), dtype=torch.long, device=device), pos)
            pos += 1                                          # token V (in input sempre 0)
            last = logits[:, -1]
        if self.debug is not None:
            sel = ep == 0
            best = {}
            for a_, sc in zip(first_a[sel].tolist(), score[sel].tolist()):
                best[a_] = max(best.get(a_, float("-inf")), sc)
            dbg["best_score_by_first_action"] = best
            self.debug.append(dbg)
        j = topk_per_group(ep, score, 1)              # un fascio per episodio, in ordine di episodio
        assert len(j) == E
        return first_a[j].cpu().numpy()


def load_model(path):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c, tc = ckpt["config"], ckpt["tokenizer"]
    model = GPT(tc["slot_sizes"], (c["context"] + c["horizon"]) * len(tc["slot_sizes"]), tc["v_slot"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, c, tc


def evaluate(state_type, reward_type, task, dataset, seed=0, automaton=None, num_episodes=NUM_EVAL_EPISODES,
             out_dir=None, max_steps=None):
    paths = output_paths(state_type, reward_type, task, dataset, seed, automaton, out_dir)
    model, c, tc = load_model(paths["model"])
    h5 = dataset_path(reward_type, task, dataset)
    tr_keys, _ = split_keys(h5, seed)
    tr = load_trajectories(h5, tr_keys)
    ae = load_or_train_ae(state_type, task, dataset, seed, None)
    grounder = str(grounder_path(state_type, reward_type, task, dataset, seed)) if automaton == "grounder" else None
    tracker = make_tracker(automaton, state_type, reward_type, task, grounder)
    tok = Tokenizer(ae, state_type, tr, tracker)
    assert np.allclose(tok.z.edges, tc["z_edges"]) and tok.slot_sizes == tc["slot_sizes"]
    planner = Planner(model, tok, c["horizon"])

    env = GridWorldEnv(formulas[task - 1], state_type="symbolic", reward_type=reward_type)
    test = np.load(test_path(reward_type, task, dataset))
    t_start = time.time()
    rows = []
    chunk = EVAL_CHUNK
    for c0 in range(0, num_episodes, chunk):
        # senza, la memoria riservata cresce di blocco in blocco (frammentazione: in image con l'Oracle da 10.4
        # a oltre 12 GB e la GPU va in "device not ready"). Non cambia i calcoli
        torch.cuda.empty_cache()
        js = list(range(c0, min(num_episodes, c0 + chunk)))
        eps = []
        for j in js:
            env.reset(grid=test["grid"][j], start_pos=test["start"][j])
            eps.append({"j": j, "grid": env.grid.copy(), "pos": env._agent_location.copy(),
                        "q": env.curr_automaton_state, "step": 0, "start": tuple(int(v) for v in env._agent_location),
                        "reward": 0.0, "disc": 0.0, "last_r": 0.0, "chosen": [], "hist": [], "done": False})
        while True:
            active = [e for e in eps if not e["done"]]
            if not active or (max_steps and active[0]["step"] >= max_steps):
                break
            # riga attuale senza l'azione: z, [q], r (reward dell'ultima azione), V (in input sempre 0)
            codes = np.stack([cell_codes(e["grid"], e["pos"][None])[0] for e in active])
            cur = [tok.state_tokens(codes)]
            q_can = None
            if tracker:
                syms = tracker.symbols(codes)
                for e, s in zip(active, syms):
                    e["qa"] = tracker.step(e.get("qa", 0), s)
                q_can = np.array([tracker.canonical[e["qa"]] for e in active])
                cur.append(q_can[:, None])
            cur.append(tok.reward_token([e["last_r"] for e in active])[:, None])
            cur.append(np.zeros((len(active), 1), dtype=np.int64))
            cur = np.concatenate(cur, 1)
            hist = np.stack([np.concatenate(e["hist"][-(c["context"] - 1):]) if e["hist"] else np.zeros(0, np.int64)
                             for e in active])
            prefix = torch.from_numpy(np.concatenate([hist, cur], 1)).to(device)
            acts = planner.plan(prefix, q_can)
            for e, a, row in zip(active, acts, cur):
                env.grid, env._agent_location = e["grid"], e["pos"].copy()
                env.curr_automaton_state, env.curr_step = e["q"], e["step"]
                _, reward, done, truncated, _ = env.step(int(a))
                e["pos"], e["q"], e["step"] = env._agent_location.copy(), env.curr_automaton_state, env.curr_step
                e["chosen"].append(int(a))
                e["disc"] += GAMMA ** (e["step"] - 1) * reward
                e["reward"] += reward
                e["last_r"] = reward
                e["hist"].append(np.concatenate([row, [a]]).astype(np.int64))
                e["done"] = done or truncated
        for e in eps:
            if env.automaton.acceptance[e["q"]]:
                outcome = "success"
            elif env.automaton.rewards[e["q"]] == -100:
                outcome = "failure"
            else:
                outcome = "timeout"
            rows.append({"env_seed": int(test["layout"][e["j"]]), "start_pos": str(e["start"]), "outcome": outcome,
                         "success": int(outcome == "success"), "reward_puro": e["reward"],
                         "discounted_reward": e["disc"], "episode_length": e["step"], "action": str(e["chosen"]),
                         "seen_start": int(test["seen"][e["j"]])})
    df = pd.DataFrame(rows)
    paths["csv"].parent.mkdir(parents=True, exist_ok=True)
    tmp = paths["csv"].with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, paths["csv"])
    sec = time.time() - t_start
    summary = (f"Episodes: {len(df)} | success rate: {100 * df['success'].mean():.1f}% | "
               f"failure: {100 * (df['outcome'] == 'failure').mean():.1f}% | "
               f"timeout: {100 * (df['outcome'] == 'timeout').mean():.1f}% | reward: {df['reward_puro'].mean():.2f} | "
               f"CDR: {df['discounted_reward'].mean():.2f} | length: {df['episode_length'].mean():.1f} | "
               f"time: {sec / 60:.1f} min")
    paths["summary"].write_text(summary + "\n")
    print(summary, flush=True)
    return df


if __name__ == "__main__":
    # python3 TT/trajectory_transformer.py <symbolic|image> <reward> <task> <dataset> <seed> [none|true|grounder] [epochs]
    st, rt, task, ds, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    aut = None if len(sys.argv) <= 6 or sys.argv[6] == "none" else sys.argv[6]
    ep = int(sys.argv[7]) if len(sys.argv) > 7 else MAX_EPOCHS
    train(st, rt, task, ds, seed, aut, max_epochs=ep)
    evaluate(st, rt, task, ds, seed, aut)
