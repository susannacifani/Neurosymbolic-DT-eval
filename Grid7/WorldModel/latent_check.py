"""Verifica per il Trajectory Transformer: un autoencoder delle osservazioni (allenato offline, solo sulle
osservazioni di un dataset, senza reward e senza simboli) da' un latente piccolo da cui si ricostruisce lo stato?
E regge la discretizzazione del TT (N bin per dimensione, per quantili)?

Osservazioni: le stesse del DT (symbolic: mappe (5, 7, 7); image: immagine (3, 112, 112)), costruite dai codici
delle caselle. Le 50 disposizioni sono le stesse per tutti i task e dataset: gli stati possibili sono
50 disposizioni x 49 posizioni dell'agente.
Loss: symbolic, cross-entropy sul codice di ogni casella (l'osservazione stessa); image, MSE sui pixel.
Per misurare (solo qui) dall'immagine decodificata si ricava il codice di ogni casella con la tile piu' vicina.
Metriche, sugli stati visti nel dataset e su tutti i 2450 stati possibili:
  griglia: tutte le 49 caselle giuste; posizione: casella dell'agente giusta; contenuto: posizione giusta e
  contenuto della casella dell'agente giusto (e' quello che serve all'automa).
Uso: python3 WorldModel/latent_check.py <symbolic|image> <task> <dataset> <d1,d2,...> [seed] [epochs]
"""
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "DT"))
from decision_transformer import (GRID_SIZE, NUM_CONTENTS, ObservationEncoder, cell_codes, dataset_path,  # noqa: E402
                                  device)

N_BINS = 100
N_CODES = 2 * NUM_CONTENTS       # contenuto + 5 * agente
BATCH = 128
LR = float(os.environ.get("LR", "1e-3"))
CLIP = float(os.environ.get("CLIP", "0"))   # 0 = senza gradient clipping
HARD_FRAC = float(os.environ.get("HARD_FRAC", "0"))   # 0 = MSE semplice


def dataset_states(task, dataset):
    """(stati distinti visti nel dataset, frequenza di ognuno, griglie delle 50 disposizioni)"""
    seen, layouts = {}, {}
    with h5py.File(dataset_path("distance", task, dataset), "r") as f:
        for k in f:
            grid, pos = f[k]["grid"][:], f[k]["positions"][:]
            layouts[int(f[k].attrs["layout"])] = grid
            for c in cell_codes(grid, pos):
                b = c.tobytes()
                seen[b] = seen.get(b, 0) + 1
    states = np.stack([np.frombuffer(b, dtype=np.int64).reshape(GRID_SIZE, GRID_SIZE) for b in seen])
    return states, np.array(list(seen.values())), layouts


def all_states(layouts):
    xs, ys = np.meshgrid(range(GRID_SIZE), range(GRID_SIZE), indexing="ij")
    pos = np.stack([xs.ravel(), ys.ravel()], 1)
    return np.concatenate([cell_codes(g, pos) for _, g in sorted(layouts.items())])


class AE(nn.Module):
    def __init__(self, state_type, d):
        super().__init__()
        self.state_type = state_type
        self.enc = ObservationEncoder(state_type, d)
        if state_type == "image":
            self.fc = nn.Linear(d, 64 * 7 * 7)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),     # 14
                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),     # 28
                nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),     # 56
                nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())   # 112
        else:
            self.dec = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                     nn.Linear(256, GRID_SIZE * GRID_SIZE * N_CODES))

    def encode(self, codes):
        return self.enc(codes)

    def decode(self, z):
        if self.state_type == "image":
            return self.dec(self.fc(z).view(-1, 64, 7, 7))
        return self.dec(z).view(-1, GRID_SIZE, GRID_SIZE, N_CODES)

    def loss(self, codes):
        out = self.decode(self.encode(codes))
        if self.state_type == "image":
            err = ((out - self.enc.observation(codes)) ** 2).flatten(1)
            if HARD_FRAC == 0:
                return err.mean()
            # hard pixel mining: in piu' la media del HARD_FRAC dei pixel ricostruiti peggio di ogni immagine
            # (niente etichette: serve a non ignorare l'agente, che e' il 2% dei pixel)
            k = max(1, int(HARD_FRAC * err.shape[1]))
            return err.mean() + err.topk(k, dim=1).values.mean()
        return nn.functional.cross_entropy(out.reshape(-1, N_CODES), codes.reshape(-1))

    def decoded_codes(self, z):
        """codici (B, 7, 7) [x, y] dall'uscita del decoder (per image: tile piu' vicina in ogni casella)"""
        out = self.decode(z)
        if self.state_type != "image":
            return out.argmax(-1)
        B, n, c = out.shape[0], GRID_SIZE, self.enc.cell
        cells = out.view(B, 3, n, c, n, c).permute(0, 4, 2, 1, 3, 5).reshape(B, n, n, -1)   # (B, x, y, 3cc)
        tiles = self.enc.tiles.reshape(N_CODES, -1)
        return ((cells[..., None, :] - tiles) ** 2).mean(-1).argmin(-1)


def metrics(pred, true):
    agent_t, agent_p = true >= NUM_CONTENTS, pred >= NUM_CONTENTS
    pos_ok = (agent_p == agent_t).flatten(1).all(1)
    i = agent_t.flatten(1).float().argmax(1, keepdim=True)          # casella vera dell'agente
    same = (pred % NUM_CONTENTS).flatten(1).gather(1, i) == (true % NUM_CONTENTS).flatten(1).gather(1, i)
    content_ok = pos_ok & same[:, 0]
    return {"griglia": 100 * (pred == true).flatten(1).all(1).float().mean().item(),
            "posizione": 100 * pos_ok.float().mean().item(),
            "contenuto": 100 * content_ok.float().mean().item()}


def quantile_round(z, z_data, weights):
    """discretizzazione del TT: N_BINS bin per dimensione con lo stesso numero di passi del dataset in ogni bin;
    ogni valore torna al centro del suo bin"""
    out = torch.empty_like(z)
    w = torch.as_tensor(weights, dtype=torch.float64, device=z.device)
    for j in range(z.shape[1]):
        order = torch.argsort(z_data[:, j])
        v, cw = z_data[order, j].double(), torch.cumsum(w[order], 0) / w.sum()
        edges = torch.stack([v[torch.searchsorted(cw, torch.tensor(q, dtype=torch.float64, device=z.device)).clamp(max=len(v) - 1)]
                             for q in np.linspace(0, 1, N_BINS + 1)])
        idx = (torch.searchsorted(edges, z[:, j].double().contiguous()) - 1).clamp(0, N_BINS - 1)
        out[:, j] = ((edges[idx] + edges[idx + 1]) / 2).float()
    return out


def run(state_type, task, dataset, d, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    states, freq, layouts = dataset_states(task, dataset)
    every = all_states(layouts)
    X = torch.from_numpy(states).to(device)
    A = torch.from_numpy(every).to(device)
    ae = AE(state_type, d).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for _ in range(epochs):
        ae.train()
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            loss = ae.loss(X[b.to(device)])
            opt.zero_grad()
            loss.backward()
            if CLIP > 0:
                nn.utils.clip_grad_norm_(ae.parameters(), CLIP)
            opt.step()
        sched.step()
    ae.eval()
    with torch.no_grad():
        zx, za = ae.encode(X), ae.encode(A)
        res = {"seen": metrics(ae.decoded_codes(zx), X), "all": metrics(ae.decoded_codes(za), A),
               "seen_q": metrics(ae.decoded_codes(quantile_round(zx, zx, freq)), X),
               "all_q": metrics(ae.decoded_codes(quantile_round(za, zx, freq)), A)}
    return res, len(states), len(every), time.time() - t0, loss.item()


if __name__ == "__main__":
    state_type, task, dataset = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    dims = [int(x) for x in sys.argv[4].split(",")]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 300
    for d in dims:
        res, n_seen, n_all, sec, last = run(state_type, task, dataset, d, seed, epochs)
        print(f"{state_type} task{task} {dataset} seed{seed} d={d}: stati visti {n_seen}/{n_all}, {sec:.0f}s, "
              f"loss finale {last:.5f}", flush=True)
        for k, v in res.items():
            print(f"   {k:7s} " + "  ".join(f"{m} {x:6.2f}%" for m, x in v.items()), flush=True)
