<div align="center">

# ⚡ TEAM 12 · Patent Landscape: utility-scale electricity storage

**Innovation Management · Politecnico di Torino · cliente: Enel**

Una pipeline riproducibile che parte da **PATSTAT PROD** e arriva a un dataset di brevetti classificati
**CORE / ENABLING / IRRELEVANT**, con validazione umana in cieco, a **costo zero**.

![PATSTAT](https://img.shields.io/badge/PATSTAT-PROD-1f6feb)
![famiglie](https://img.shields.io/badge/famiglie_classificate-159%2C187-2ea44f)
![rilevanti](https://img.shields.io/badge/CORE%2BENABLING-57%2C283-8250df)
![F1](https://img.shields.io/badge/F1_campione_cieco-0.69-orange)
![costo](https://img.shields.io/badge/costo-0_€-lightgrey)

</div>

---

## In breve

| | |
|---|---|
| **Universo analizzato** | 159.187 famiglie DOCDB estratte da PATSTAT **PROD**: l'unione dei criteri di ricerca di tutto il team |
| **Classificatore** | PatentSBERTa *fine-tuned* sulle 4.070 etichette storiche, poi adattato alla popolazione PROD con *active learning* e un LLM locale (Qwen3-4B) |
| **Risultato** | **57.283** famiglie CORE + ENABLING nel set principale (17.975 CORE) |
| **Validazione** | 250 brevetti PROD annotati **in cieco**: 150 estratti a caso e 100 casi difficili |
| **Confronto** | Sullo stesso campione cieco i metodi precedenti del team ottengono F1 0,43 e 0,57; il nostro **0,69** |
| **Calcolo** | EPO TIP per l'estrazione, GPU T4 gratuite (Colab / Kaggle) per il resto, nessuna API a pagamento |

> 📖 **Spiegazione del metodo (in italiano):** [`docs/METODO.md`](docs/METODO.md)
> 📊 **Report tecnico completo (in inglese):** [`docs/REPORT_TECNICO.md`](docs/REPORT_TECNICO.md)

---

## Step 1–3: settore, panorama competitivo, valore attuale delle imprese

Analisi sulle 57.283 famiglie dello Step 0, finestra **2020–2023** (confronto con 2016–2019), seguendo i tutorial TIP della prof. Ascione e il libro di testo (cap. 8). Codice e notebook eseguiti in [`analysis/`](analysis); scelte, test e risultati argomentati in [`docs/STEPS_1_3.md`](docs/STEPS_1_3.md) (inglese).

| Step | Domanda | Risultato principale |
|---|---|---|
| **1 · Descrizione** ([notebook](analysis/step1/01_step1_sector_description.ipynb)) | Quanto è grande e quanto cresce il settore? Quali tecnologie, dove, quanto conta il brevetto? | CAGR 2010–23 **18,8%** (tutto PATSTAT 6,1%, Y02E 9,0%); +115% tra le due finestre, ma solo per le prime domande depositate in Cina (+199%; altrove +1%). Cresce soprattutto il controllo/gestione in rete (+194%) e lo storage non a batteria (aria compressa, gravità, pompaggio, termico); calano flow, sodio e supercondensatori. Richiedenti 80% cinesi. Fuori dalla Cina il 43–49% delle famiglie ha una PCT (4 volte la media): il brevetto conta; gli integratori proteggono il know-how col segreto |
| **2 · Panorama competitivo** ([notebook](analysis/step2/02_step2_competitive_landscape.ipynb)) | Quanto è concentrato? Chi entra, chi guida? PEST | Risoluzione dei nomi testata sul gold standard del corso (F1 0,93) e con audit cieco di 160 coppie (precisione 0,96). HHI 0,0245, CR4 23%: **State Grid ha il 17%** delle famiglie; la concentrazione cresce dal 2010 (Mann-Kendall p < 0,001) ma **solo per i gruppi statali**. Leader acquisibili: Toyota/PPES, Sungrow, Huawei, CATL. PEST con due fattori nuovi (regole USA sui fornitori cinesi, controlli cinesi all'export) |
| **3 · Valore attuale** ([notebook](analysis/step3/03_step3_present_value.ipynb)) | Quali imprese hanno il portafoglio più prezioso oggi? | Quattro dimensioni Clarivate normalizzate per coorte, autocitazioni escluse, RRF. Tra le acquisibili: **Toyota/PPES** prima in tutte le simulazioni, poi **Huawei** e **Sungrow**, poi LG, CATL, Honda. Classifica stabile (Spearman 0,82–0,99 con 12 varianti; intervalli Monte Carlo e bootstrap per ogni rango). Tesla, 10% del mercato BESS 2025, non ha famiglie nel set 2020–23 |

## Risultati sul campione cieco

I 150 brevetti sono stati **estratti a caso da tutta la popolazione PROD** e annotati senza vedere le predizioni. È la stima più onesta di come si comporta ogni metodo sui dati reali.

| Metodo (stessi 150 brevetti) | Precision | Recall | **F1** | Brevetti rilevanti trovati |
|---|---|---|---|---|
| **Nostro metodo (set primario)** | 0,76 | **0,67** | **0,71** | 42 su 63 |
| Nostro metodo (etichetta finale) | 0,72 | **0,67** | **0,69** | 42 su 63 |
| Regola a livelli + ancore (Dani) | **0,90** | 0,29 | 0,43 | 18 su 63 |
| Ancore semantiche, soglie calibrate sui 300 casi del team (Luca) | 0,56 | 0,57 | 0,57 | 36 su 63 |
| Ancore semantiche, *soglie ottimali scelte a posteriori* (Luca, limite superiore) | 0,64 | 0,56 | 0,59 | 35 su 63 |

Differenze di F1, con intervallo bootstrap al 95% su 5.000 ricampionamenti appaiati:
- **contro Dani: +0,26 [+0,12; +0,40]**, e il recall sale di +0,38 [+0,25; +0,52];
- **contro Luca: +0,13 [+0,02; +0,23]**;
- contro Luca con soglie ottimali a posteriori: +0,10 [−0,01; +0,21].

**Secondo test**, con 250 brevetti nuovi e un protocollo registrato prima: annotazione AI rigorosa, soglie di tutti ri-tarate. Con le impostazioni originali il nostro F1 è 0,62, contro 0,44 per Dani e 0,43 per Luca, e il nostro recall è 0,89. I dettagli sono in [`docs/METODO.md` §3b](docs/METODO.md).

Sui 100 casi difficili il distacco cresce: F1 0,65 contro 0,18 (Dani) e 0,55 (Luca).
Il dettaglio è in [`results/blind_eval_metrics.json`](results/blind_eval_metrics.json); per ricalcolare tutto c'è [`evaluation/eval_blind.py`](evaluation/eval_blind.py).

<details>
<summary><b>Dove si perdono i brevetti rilevanti</b> (114 rilevanti nel campione di 250)</summary>

| Fase | Dani | Luca | Noi |
|---|---|---|---|
| Esclusi da filtri rigidi (CPC, regex di dominio, solo inglese, parola "storage") | **32** | **15** | 0 |
| Scartati dalla soglia di similarità o di probabilità | 59 | 37 | 37 |
| **Totale persi** | **91** | **52** | **37** |

Tutti i 37 brevetti che perdiamo hanno una probabilità tra 0,09 e 0,21, cioè appena sotto la soglia (0,21), e 28 di questi sono già segnalati nella coda di revisione.
</details>

---

## Come funziona

```mermaid
flowchart LR
    A[PATSTAT PROD<br/>EPO TIP] -->|unione dei criteri del team<br/>nessuna esclusione rigida| B[159.187 famiglie]
    B --> C[PatentSBERTa fine-tuned<br/>4.070 etichette storiche]
    C --> D{Active learning<br/>3 round su PROD}
    Q[Qwen3-4B locale<br/>insegnante, solo se confidenza ≥ 0,9] --> D
    D -->|regola di adozione<br/>fissata prima| E[Modello adottato]
    E --> F[Classificazione di tutto PROD]
    F --> G[Set primario<br/>57.283 CORE+ENABLING]
    F --> H[Coda di revisione<br/>2.445 casi prioritari]
    F --> I[Campione cieco<br/>250 → metriche reali]
```

1. **Estrazione larga.** Ricerca per CPC e per parole chiave che unisce i criteri di tutti, senza scartare a priori domini come l'accumulo termico.
2. **Uno studente forte.** Un modello brevettuale (PatentSBERTa) ri-addestrato sulle 4.070 etichette storiche, con i codici CPC aggiunti al testo. Nei confronti interni batte TF-IDF ed embedding congelati con una differenza statisticamente significativa.
3. **Adattamento a PROD.** Il modello iniziale sovrastimava i brevetti termici nuovi: ne marcava rilevanti il 48–58% contro un 3% atteso. Lo abbiamo corretto con l'*active learning*: Qwen, che gira in locale, etichetta solo i casi più informativi e diversi tra loro, e solo le sue etichette molto sicure vengono usate.
4. **Decisioni pre-registrate.** La regola per scegliere il modello era fissata prima di vedere i risultati, e il test umano non viene mai usato per prendere decisioni.
5. **Niente scompare.** I casi dubbi restano nel dataset, segnalati e ordinati per priorità di revisione.

---

## Struttura del repository

```
├── src/                 # codice della pipeline (estrazione, training, AL, inferenza, export)
├── notebooks/           # 01 TIP · 02 training · 03 inferenza · 04 run Kaggle end-to-end
├── scripts/kaggle_run.sh  # esecuzione completa non presidiata, riparte dai checkpoint
├── evaluation/          # valutazione in cieco + riapplicazione dei metodi Dani/Luca
├── results/             # metriche: campione cieco, round di AL, routing, stato finale
├── data/                # ID, etichette e probabilità (senza testi), policy, specifiche di estrazione
├── analysis/            # Step 1–3: common/ (nomi, gruppi, segmenti) · tip/ · step1/ · step2/ · step3/
└── docs/                # METODO.md (italiano) · REPORT_TECNICO.md (inglese) · STEPS_1_3.md (inglese)
```

## Riprodurre

```bash
# 1) EPO TIP: notebooks/01_TIP_PROD_RETRIEVAL_V2.ipynb  (src/tip_retrieval_v2.py)
# 2) Kaggle, GPU T4×2, Internet ON, dataset privato con i testi:
bash scripts/kaggle_run.sh     # retraining → 3 round AL → adozione → inferenza → export
# 3) Valutazione in cieco
python evaluation/eval_blind.py
```
Dettagli, versioni e tempi sono in [`docs/REPORT_TECNICO.md`](docs/REPORT_TECNICO.md). Il run completo dura circa 2 h 25 min su una 2×T4 gratuita.

## Dati e condizioni d'uso

Questo repository è **pubblico**, quindi contiene **solo ID, etichette, probabilità e codici CPC**: nessun titolo né abstract. I testi PATSTAT provengono da EPO TIP: i Terms of Use (art. 4) ne limitano l'uso fuori dalla piattaforma, quindi il dataset completo con i testi circola solo all'interno del team. Vedi [`data/README.md`](data/README.md).

## Crediti

Lavoro del **Team 12**. La pipeline V2 riutilizza la tassonomia CPC, le parole chiave e le regole del lavoro di Step 0 di Dani e Luca, le 300 etichette manuali del team e la policy ASTRA V4 condivisa. Il dettaglio di cosa è stato ripreso da ciascuno è in [`docs/METODO.md`](docs/METODO.md#cosa-abbiamo-preso-dal-lavoro-del-team).
