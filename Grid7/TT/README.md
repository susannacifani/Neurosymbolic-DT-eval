# Trajectory Transformer: TT, TT+Oracle, TT+NRM

Il Trajectory Transformer (Janner et al., 2021) usa un autoencoder delle osservazioni, che resta fisso durante il training del TT.
Tre varianti:

- **TT**: nessun automa (`none`).
- **TT+Oracle**: stato vero dell'automa (`true`).
- **TT+NRM**: stato dell'automa calcolato con il grounder (`grounder`).

## Cosa serve prima di lanciare

- **Docker, con GPU NVIDIA.** Dalla cartella `NRM`, costruisci l'immagine:
  ```bash
  docker build -t nrm-dt docker/
  ```
  Servono il driver >= 570 e il NVIDIA Container Toolkit.
- **Dataset** in `Grid7/Dataset/<reward>/task<N>/`.
- **Grounder** in `Grid7/Grounding/<State>/<reward>/task<N>/seed<S>/grounder/`, per TT+NRM. Sono gli stessi del DT. Se mancano, si allenano con `Grid7/Grounding/experiments_grounding.py`.
- **Autoencoder delle osservazioni** in `Grid7/TT/autoencoder/`: non serve prepararli.
  - Se mancano, il primo run che ne ha bisogno li allena e i run successivi li riusano.
  - Ci vogliono pochi minuti ciascuno.
  - I tre metodi devono usare gli stessi autoencoder: non mescolare run fatti con autoencoder diversi.

## Lancio

Il numero di epoche si sceglie con `TT_EPOCHS` (default 50). I checkpoint si salvano ogni 10 epoche.
Con un numero di epoche diverso dal default usa anche `TT_RESULTS_DIR`, così i risultati vanno in un'altra cartella.

Le variabili vanno passate con `env` dentro il comando, perché `docker/run.sh` non le trasmette al container.

Questi comandi lanciano tutti e tre i metodi a 200 epoche, per symbolic e seed 0, con 4 processi su 2 GPU. Vanno lanciati dalla cartella `NRM`:

```bash
mkdir -p Grid7/TT/epochs200/logs
E="env TT_EPOCHS=200 TT_RESULTS_DIR=/workspace/Grid7/TT/epochs200 python3 Grid7/TT/experiments_tt.py none,grounder,true"
D=medium_expert,medium,medium_replay
ST=symbolic      # oppure image
S=0              # seed, anche piu' di uno: 0,1,2
GPU=0 nohup docker/run.sh $E three_value 1,2,3,4,5  $D $ST $S > Grid7/TT/epochs200/logs/${ST}_tv_1-5.log 2>&1 &
GPU=0 nohup docker/run.sh $E three_value 6,7,8,9,10 $D $ST $S > Grid7/TT/epochs200/logs/${ST}_tv_6-10.log 2>&1 &
GPU=1 nohup docker/run.sh $E distance 1,2,3,4,5    $D $ST $S > Grid7/TT/epochs200/logs/${ST}_dist_1-5.log 2>&1 &
GPU=1 nohup docker/run.sh $E distance 6,7,8,9,10   $D $ST $S > Grid7/TT/epochs200/logs/${ST}_dist_6-10.log 2>&1 &
```

Argomenti di `experiments_tt.py`, nell'ordine: `[automi] [reward] [task] [dataset] [stato] [seed]`.
Ogni argomento può contenere più valori separati da virgole.

Non lanciare due processi sugli stessi casi.

## Avanzamento, interruzione e ripresa

```bash
find Grid7/TT/epochs200 -name "eval_summary_*.txt" | wc -l   # run finiti: 180 per seed e stato
grep -l "ERRORE" Grid7/TT/epochs200/logs/*.log               # non deve stampare niente
docker stop $(docker ps -q --filter label=nrm.cifani)        # ferma solo questi container
```

Dopo un'interruzione si rilanciano gli stessi comandi:

- i run completati vengono saltati;
- quelli interrotti ripartono da zero.

## Tempi indicativi

Valgono per 200 epoche, 180 run per seed, 4 processi su 2 RTX 4090.

| stato | per seed |
|---|---|
| symbolic | circa 3 giorni |
| image | circa 8–9 giorni |

Su GPU con compute capability < 8 (prima delle RTX 30xx/A100) non c'è bf16 e il training è molto più lento.

## Risultati

Per ogni run:

- `<cartella>/<State>/<reward>/task<N>/seed<S>/` per il TT senza automa;
- `<cartella>/automaton_state/<true|grounder>/<State>/...` per TT+Oracle e TT+NRM.

In ogni run:

- `tt_model/`: il modello finale;
- `epoch<E>/tt_model/`: i checkpoint intermedi;
- `log/`: il training;
- `eval/`: la valutazione su 500 episodi, con un riepilogo `.txt` e un `.csv` episodio per episodio.

### Checkpoint

I checkpoint non vengono valutati in automatico. Per le curve di convergenza si valutano dopo, scegliendo le epoche:

```bash
docker/run.sh env TT_RESULTS_DIR=/workspace/Grid7/TT/epochs200 \
    python3 Grid7/TT/evaluate_tt_checkpoints.py none,grounder,true three_value,distance \
    1,2,3,4,5,6,7,8,9,10 medium_expert,medium,medium_replay symbolic 0 50,100,150
```

Tabelle e grafici:

- `latex_tt_overview.py`: tabella riassuntiva;
- `plot_tt_convergence.py`: curve di convergenza.
