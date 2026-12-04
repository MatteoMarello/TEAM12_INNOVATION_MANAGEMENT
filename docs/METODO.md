# Il metodo, spiegato senza troppa tecnica

Questo documento spiega **cosa fa la pipeline V2, perché è costruita così e come sappiamo che funziona meglio**. I numeri completi sono nel [report tecnico](REPORT_TECNICO.md).

---

## 1. Il problema da risolvere

Vogliamo l'insieme dei brevetti che riguardano l'**accumulo di elettricità su scala utility**: impianti di stoccaggio connessi alla rete e le tecnologie che li rendono possibili. La definizione è quella della policy ASTRA V4 che abbiamo condiviso:

- **CORE**: l'invenzione è il sistema di accumulo stesso, per esempio un impianto BESS, i pompaggi, il CAES, le batterie a flusso o le Carnot battery.
- **ENABLING**: l'invenzione serve a far funzionare quell'accumulo, per esempio il controllo, la gestione, la conversione o l'integrazione con la rete.
- **IRRELEVANT**: tutto il resto.

Ci sono due difficoltà. La prima è che **la ricerca deve essere larga**, perché le tecnologie emergenti non hanno ancora codici CPC puliti. La seconda è che **la classificazione deve essere precisa** su centinaia di migliaia di testi.

## 2. Le idee chiave

### a) Prima si cerca largo, poi si decide con un modello, senza filtri rigidi
L'estrazione da PATSTAT **PROD** unisce i criteri di ricerca di tutti noi: codici CPC diretti, combinazioni accumulo + rete, parole chiave nel titolo e nell'abstract. Il risultato sono **159.187 famiglie**.
Non abbiamo messo **nessuna esclusione automatica** per dominio. L'esempio tipico è l'accumulo termico: molti brevetti termici sono fuori perimetro, ma quelli che riconvertono il calore in elettricità, come le Carnot battery o il CSP con sali fusi, sono CORE. Un filtro "termico = fuori" li perderebbe tutti.

### b) Un modello che *legge* il brevetto, invece di confrontarlo con delle frasi
I metodi a "ancore" confrontano ogni brevetto con alcune frasi di esempio e decidono in base a una soglia di similarità. È semplice e trasparente, ma rigido: un brevetto rilevante scritto in modo diverso dalle ancore viene perso.

Noi abbiamo preso **PatentSBERTa**, lo stesso modello brevettuale usato da Dani, e lo abbiamo **ri-addestrato (fine-tuning)** sulle **4.070 etichette storiche**, aggiungendo al testo i codici CPC.
Nei confronti interni, con validazione incrociata e con le stesse famiglie mai presenti sia nel training sia nel test, questo modello batte sia TF-IDF sia gli embedding usati "così come sono". La differenza resta significativa anche con il bootstrap.

### c) Adattamento alla popolazione reale con l'active learning
Le 4.070 etichette storiche vengono dalla vecchia popolazione, ma PROD contiene **100.000 famiglie nuove**. Il primo modello sbagliava in modo sistematico sui brevetti termici nuovi: ne marcava rilevanti il **48–58%**, quando quelli veramente rilevanti erano intorno al **3%**.

Non lo abbiamo corretto con una regola a mano, perché sarebbe stata un'altra esclusione rigida. Abbiamo fatto così:
1. Il modello sceglie i brevetti PROD **più informativi**: quelli incerti, quelli lontani da ciò che ha già visto, quelli con CPC rari. Tra questi ne prende di diversi tra loro, così non si spreca lavoro su 400 quasi-duplicati.
2. **Qwen3-4B**, un LLM open-source che gira in locale su una GPU gratuita, li etichetta. Teniamo solo le etichette su cui Qwen è **molto sicuro** (confidenza ≥ 0,9).
3. Il modello viene ri-addestrato e il ciclo si ripete per **3 round**.

Prima di usare Qwen ne abbiamo misurato l'affidabilità sui casi annotati a mano. La versione "che scrive una risposta in JSON" è stata **scartata** (accuratezza 0,50, troppo lenta). Abbiamo tenuto una versione che legge direttamente le probabilità delle classi: è circa 12 volte più veloce e molto più affidabile. Qwen fa da **insegnante**: le sue etichette non vengono mai trattate come verità.

### d) Decisioni prese prima di vedere i risultati
La regola per scegliere quale round adottare era **scritta prima** di guardare i numeri. Dice che non si devono perdere più di 0,01–0,02 punti sui casi di controllo e che, tra i round che rispettano questo vincolo, vince quello migliore sulla popolazione nuova.
I 150 casi umani di test **non sono mai stati usati per decidere nulla**. Per questo i numeri finali sono credibili.

### e) Nessun brevetto sparisce
Ogni famiglia riceve un'etichetta, una probabilità e i motivi di eventuale dubbio: incertezza, disaccordo tra modelli, testo anomalo, CPC raro, lingua non inglese, disaccordo con la regola di Dani. I **2.445 casi più dubbi** formano una coda di revisione ordinata per priorità. Anche i brevetti termici tenuti fuori dal set principale per prudenza restano nel file completo.

---

## 3. Perché è meglio: la prova sul campione cieco

Per confrontare i metodi in modo equo abbiamo preso **250 brevetti di PROD**:
- **150 estratti completamente a caso**, che danno una stima onesta delle prestazioni sui dati reali;
- **100 casi difficili**, per mettere sotto stress i metodi.

Sono stati annotati **senza vedere le predizioni di nessun metodo**. Poi abbiamo **ri-applicato i metodi di Dani e Luca, con le loro costanti, ancore e modelli copiati tali e quali**, agli stessi brevetti. Le soglie di Luca le abbiamo calibrate con la sua stessa procedura sui 300 casi manuali del team. Per scrupolo abbiamo calcolato anche le soglie *migliori possibili*, scelte a posteriori sul campione stesso: è un vantaggio che il nostro metodo non ha avuto.

**Sui 150 brevetti casuali:**

| Metodo | Precision | Recall | F1 |
|---|---|---|---|
| **Nostro** | 0,72 | **0,67** | **0,69** |
| Dani | **0,90** | 0,29 | 0,43 |
| Luca | 0,56 | 0,57 | 0,57 |
| Luca con soglie ottimali a posteriori | 0,64 | 0,56 | 0,59 |

Come leggerla:
- **Il metodo di Dani è il più preciso.** Quando dice "rilevante" ha ragione 9 volte su 10. Però trova meno di 3 brevetti rilevanti su 10, mentre noi ne troviamo quasi 7 su 10. Per un *landscape* perdere il 70% del settore è il problema più grave.
- **Il metodo di Luca è più bilanciato**, ma resta sotto sia in precision sia in recall, anche con le soglie migliori possibili.
- Le differenze di F1 sono **statisticamente solide**: +0,26 su Dani e +0,13 su Luca, con intervalli di confidenza al 95% che non comprendono lo zero.

**Dove si perdono i brevetti** (114 rilevanti nel campione da 250):

| | Dani | Luca | Noi |
|---|---|---|---|
| Esclusi dai filtri rigidi prima del modello | 32 | 15 | 0 |
| Scartati dalla soglia | 59 | 37 | 37 |

I filtri rigidi, cioè le esclusioni per CPC, le regex di dominio, il requisito di testo in inglese o della parola "storage", **tolgono tra il 13% e il 28% dei brevetti rilevanti** prima che qualunque modello li legga. È la ragione principale per cui la V2 non usa esclusioni rigide e le trasforma in segnali di revisione.

## 3b. Secondo test: 250 brevetti nuovi, annotati in modo più rigoroso

Per controllare che il risultato non dipendesse da un solo campione, abbiamo fatto un secondo test con un protocollo **registrato prima di vedere i risultati** ([`results/blind_eval2_PREREGISTRATION.json`](../results/blind_eval2_PREREGISTRATION.json)):
- **250 brevetti PROD nuovi**, estratti a caso ed esclusi da tutto ciò che è stato usato per addestrare o tarare i modelli;
- annotati **alla cieca da un annotatore AI (Claude)** che applica la policy ASTRA V4 alla lettera: è un'annotazione AI, non una verifica umana;
- **le soglie di tutti e tre i metodi sono state ri-tarate**, ciascuna con la propria procedura, sul primo campione da 250.

| Metodo (250 nuovi, il 18% rilevante) | Precision | Recall | F1 |
|---|---|---|---|
| **Nostro, soglia originale (0,211)** | **0,47** | **0,89** | **0,62** |
| Nostro, soglia ri-tarata (0,12) | 0,35 | 0,89 | 0,51 |
| Dani, originale / ri-tarato | 0,55 / 0,50 | 0,37 / 0,37 | 0,44 / 0,43 |
| Luca, originale / ri-tarato | 0,31 / 0,36 | 0,67 / 0,61 | 0,43 / 0,45 |

- Con le impostazioni originali il nostro metodo resta il migliore: **+0,18 di F1 su Dani [+0,02; +0,34]** e **+0,19 su Luca [+0,08; +0,30]**.
- Abbassare la soglia **non conviene**. Alza il recall con un'annotazione larga (0,67 → 0,83 sul primo campione) ma fa crollare la precisione con un'annotazione rigorosa (0,47 → 0,35). La soglia 0,211 resta quella consegnata.
- **La vera fonte di incertezza è la definizione, non il modello.** Sui 30 brevetti annotati in entrambi i campioni, le due annotazioni concordano nel 73% dei casi (kappa 0,44). Gli 8 disaccordi vanno tutti nella stessa direzione: brevetti su componenti o celle (elettrodi, celle al sodio, batterie a flusso) senza un impiego stazionario dimostrato, accumulo dietro il contatore e V2G. Il primo campione li considerava rilevanti, il secondo no. Il team deve decidere se questi casi rientrano nel perimetro; dopo quella decisione la soglia si sceglie in modo univoco.
- Con l'annotazione rigorosa **trova l'89% dei brevetti rilevanti**, contro il 37% di Dani e il 67% di Luca. Il nostro metodo è quindi molto robusto proprio sull'obiettivo del landscape, cioè non perdere tecnologie.

## 4. Cosa abbiamo preso dal lavoro del team

La V2 è costruita sul lavoro di Step 0 di tutti, non contro di esso:
- **Da Luca**: la tassonomia CPC (diretti, accumulo generico, contesto di rete) e la lista di parole chiave di settore, che fanno parte dei criteri di estrazione in unione con i nostri. Le sue esclusioni per CPC e per dominio, insieme alle ancore, sono state riapplicate tali e quali nella valutazione, così il confronto è sul suo metodo vero.
- **Da Dani**: la scelta di **PatentSBERTa** come modello di base, che è proprio il modello che abbiamo ri-addestrato, e la sua regola a livelli. La regola gira su ogni brevetto, e quando non è d'accordo con il nostro modello il caso viene **segnalato per la revisione**. La sua altissima precisione diventa così un controllo di qualità.
- **Da tutto il team**: i **300 casi etichettati a mano**, che sono il riferimento umano indipendente con cui abbiamo misurato i progressi, e la policy **ASTRA V4** con le definizioni CORE ed ENABLING.

## 5. Limiti, detti chiaramente

- **Il recall è 0,67, non 0,90.** Sui vecchi casi di riferimento era 0,92. Sulla popolazione PROD reale è più basso. Tutti i 37 brevetti rilevanti che perdiamo hanno una probabilità appena sotto la soglia (0,09–0,21). Con la soglia più bassa già prevista dal modello (0,153, il bordo della fascia di incertezza), il recall sui 150 casuali sale a 0,73 con precision 0,74. Questa "modalità recall" è un'opzione da valutare insieme.
- **CORE contro ENABLING** è il confine più difficile: a tre classi l'accuratezza è 0,73 e la macro-F1 0,67.
- Le 4.070 etichette di partenza sono state prodotte da AI, quindi il modello ne eredita una parte del rumore. Il campione cieco serve proprio a misurare il risultato in modo indipendente.
- Sono 150 casi casuali: gli intervalli di confidenza ci sono e vanno citati insieme ai numeri.

## 6. Costi e riproducibilità

- **0 €**: EPO TIP, GPU T4 gratuite, solo modelli open-source.
- Run completo in circa **2 h 25 min** su Kaggle 2×T4, con checkpoint che permettono di ripartire se la sessione cade.
- Ogni scelta è tracciata nei file in [`results/`](../results/), e ogni numero di questo documento si rigenera con [`evaluation/eval_blind.py`](../evaluation/eval_blind.py).
