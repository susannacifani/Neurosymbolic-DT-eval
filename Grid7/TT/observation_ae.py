"""Autoencoder delle osservazioni per il Trajectory Transformer: il suo latente e' lo stato del TT.

Si allena offline solo sulle osservazioni delle traiettorie di training del dataset (niente reward, niente
simboli) e poi resta fisso. Non dipende dalla reward: i dataset three_value e distance hanno le stesse
traiettorie, quindi c'e' un autoencoder per tipo di stato, task, dataset e seed.
Architettura e loss sono quelle verificate con WorldModel/latent_check.py:
  symbolic: latente 12 (il piu' piccolo che ricostruisce il 100% degli stati dopo la discretizzazione), cross-entropy sul codice di ogni casella
  image:    latente 32, MSE sui pixel + media del 2% dei pixel ricostruiti peggio (senza, il decoder ignora
            l'agente, che e' il 2% dell'immagine); gradient clipping. L'allenamento a volte collassa (il decoder
            smette di disegnare l'agente, con una loss ~30 volte piu' alta): si allena RESTARTS volte e si tiene
            il modello con la loss finale piu' bassa (criterio senza etichette).
File: TT/autoencoder/<State>/task<N>/seed<S>/ae_<dataset>_d<latente>.pth
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TT_DIR.parent / "WorldModel"))
import latent_check as lc  # noqa: E402

LATENT = {"symbolic": 12, "image": 32}
EPOCHS = {"symbolic": 300, "image": 300}
HARD_FRAC = {"symbolic": 0.0, "image": 0.02}
LR = {"symbolic": 1e-3, "image": 1e-3}
CLIP = 1.0
RESTARTS = {"symbolic": 1, "image": 3}
CHUNK = 1024


def ae_path(state_type, task, dataset, seed):
    return (TT_DIR / "autoencoder" / state_type.capitalize() / f"task{task}" / f"seed{seed}"
            / f"ae_{dataset}_d{LATENT[state_type]}.pth")


def train_ae(state_type, codes, seed):
    """codes: (n, 7, 7) osservazioni di training (anche ripetute); si allena sugli stati distinti, RESTARTS
    volte, e si tiene il modello con la loss finale piu' bassa"""
    best = None
    for r in range(RESTARTS[state_type]):
        out = _train_once(state_type, codes, seed * 1000 + r)
        print(f"   autoencoder {state_type}, tentativo {r}: loss finale {out[3]:.6f}, ricostruzione {out[1]}", flush=True)
        if best is None or out[3] < best[3]:
            best = out
    return best


def _train_once(state_type, codes, seed):
    lc.HARD_FRAC = HARD_FRAC[state_type]
    uniq = np.unique(codes.reshape(len(codes), -1), axis=0).reshape(-1, *codes.shape[1:])
    torch.manual_seed(seed)
    ae = lc.AE(state_type, LATENT[state_type]).to(lc.device)
    opt = torch.optim.Adam(ae.parameters(), lr=LR[state_type])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS[state_type])
    X = torch.from_numpy(uniq.astype(np.int64)).to(lc.device)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS[state_type]):
        ae.train()
        for b in torch.randperm(len(X), generator=g).split(lc.BATCH):
            loss = ae.loss(X[b.to(lc.device)])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ae.parameters(), CLIP)
            opt.step()
        sched.step()
    ae.eval()
    with torch.no_grad():
        acc = lc.metrics(ae.decoded_codes(ae.encode(X)), X)
        # loss finale su tutti gli stati distinti, con il modello in valutazione
        final = float(np.mean([ae.loss(X[i:i + CHUNK]).item() for i in range(0, len(X), CHUNK)]))
    return ae, acc, len(uniq), final


def load_or_train_ae(state_type, task, dataset, seed, codes):
    """carica l'autoencoder; se non c'e' lo allena su codes (osservazioni di training) e lo salva"""
    path = ae_path(state_type, task, dataset, seed)
    ae = lc.AE(state_type, LATENT[state_type]).to(lc.device)
    if path.exists():
        ae.load_state_dict(torch.load(path, map_location=lc.device)["state_dict"])
    else:
        if codes is None:
            raise FileNotFoundError(f"autoencoder non trovato: {path}")
        ae, acc, n, last = train_ae(state_type, codes, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pth.tmp")
        torch.save({"state_dict": ae.state_dict(), "accuracy": acc, "n_states": n, "final_loss": last}, tmp)
        os.replace(tmp, path)
        print(f"Autoencoder {state_type} task{task} {dataset} seed{seed}: {n} stati, ricostruzione {acc}", flush=True)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


@torch.no_grad()
def encode_codes(ae, codes):
    codes = torch.from_numpy(np.asarray(codes, dtype=np.int64))
    return torch.cat([ae.encode(codes[i:i + CHUNK].to(lc.device)).cpu() for i in range(0, len(codes), CHUNK)]).numpy()


@torch.no_grad()
def decode_codes(ae, z):
    # image: la tile piu' vicina si cerca con un tensore (n, 7, 7, tile, pixel) da ~2 MB per stato: blocchi piccoli
    # (con 1024 stati ~4 GB e su Windows la GPU va in "device not ready"). Il calcolo e' per stato: stesso risultato
    chunk = 64 if ae.state_type == "image" else CHUNK
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    return torch.cat([ae.decoded_codes(z[i:i + chunk].to(lc.device)).cpu()
                      for i in range(0, len(z), chunk)]).numpy()


@torch.no_grad()
def decode_images(ae, z):
    """solo image: immagini decodificate (n, 3, 112, 112), sulla GPU"""
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    return torch.cat([ae.decode(z[i:i + CHUNK].to(lc.device)) for i in range(0, len(z), CHUNK)])
