# Changelog

## 0.10.4 — STAMPA 3D: terminologia del bordo

- «Bisello» sostituito da termini descrittivi:
  - il profilo superiore piano si chiama **faccia inclinata** (larghezza ×
    altezza);
  - lo spigolo sul piano di stampa si chiama **rientro alla base** (misura
    a 45°).
- I parametri salvati con la 0.10.3 si ricaricano identici.

Test: +1, **420 totali**.

## 0.10.3 — STAMPA 3D: contorni rettangolari e poligonali, profili del bordo, posizione delle onde

- **Forma (passo FORMA).** Oltre all'ellisse, due nuovi tipi di contorno:
  - **rettangolo** con raggio degli angoli in millimetri, fino al profilo a
    pista;
  - **poligono regolare** da 3 a 12 lati, adattato a larghezza e
    lunghezza, con angoli raccordati.
  Ogni contorno si può **rastremare** verso un'estremità: l'ellisse
  diventa un ovoide, il rettangolo un trapezio. Sulla pianta ci sono
  maniglie per larghezza, lunghezza, angoli e rastremazione. Nuovi
  formati pronti: ovoide, rettangolo, A4, trapezio, esagono. Le misure
  del modello restano quelle impostate. Il raggio degli angoli si ferma
  dove un lato scomparirebbe, quindi il valore mostrato è sempre quello
  realizzato.
- **Bordo (passo BORDO).** Il profilo dello spigolo superiore si sceglie
  fra quattro opzioni:
  - spigolo vivo;
  - raccordo circolare;
  - raccordo ellittico, con larghezza e altezza indipendenti;
  - bisello.
  Nella sezione 1:1 il profilo ha due maniglie, una per la larghezza e una
  per l'altezza. Si aggiungono la **cornice piana**, una fascia lungo il
  contorno che resta allo spessore del bordo, e il **bisello di base**
  (prima «smusso alla base»).
- **Onde (passo ONDE).** Il quadrante mostra la lastra in scala con il
  suo rilievo; i fronti di ciascuna famiglia sono alla distanza reale
  delle creste. Le regolazioni nuove sono:
  - **posizione di ciascuna famiglia** lungo la propria direzione, dalla
    maniglia a rombo (un doppio clic la riporta al centro);
  - apertura del ventaglio, da una maniglia propria;
  - angoli a gradi interi, oppure a passi di 15° tenendo premuto Maiusc;
  - regolazione fine con la rotella;
  - cursori esatti per direzione media, angolo di incrocio e posizioni;
  - pulsante RIPORTA AL CENTRO.
- **Terminologia** rivista in tutta la scheda:
  - campo → finestra temporale;
  - equilibrio → bilanciamento;
  - irregolarità → curvatura delle onde;
  - cime → creste;
  - creste piene/aguzze → ampie/acute;
  - raccordo al bordo → transizione al bordo;
  - arrotondamento → raccordo;
  - smusso → bisello.
- I parametri salvati con le versioni precedenti si caricano identici
  (contorno ellittico, raccordo circolare, nessuna cornice, onde al
  centro).
- Invariato: ogni modello è un solido chiuso e manifold, senza pieghe e
  mai più sottile dello spessore minimo. Le nuove forme sono state
  provate su 3000 contorni casuali e 300 modelli completi casuali. Dove
  il contorno piega bruscamente, ogni anello della maglia ha un punto
  sull'angolo; lungo il profilo del bordo gli anelli sono copie in scala
  del contorno, punto per punto.

Test: +24, **419 totali**.

## 0.10.2 — STAMPA 3D: bordo arrotondato, smusso alla base, suddivisione della superficie

- **Nuovo passo BORDO**, fra FORMA e STAMPA, con il bordo della lastra in
  sezione e in scala reale e due maniglie da trascinare:
  - **arrotondamento del bordo** (0–15 mm): lo spigolo superiore diventa un
    raccordo circolare di quel raggio. Il raggio non supera lo spessore al
    bordo meno lo spessore minimo; quando il bordo è troppo sottile il
    valore indica il massimo ottenuto. Vicino al contorno la maglia è più
    fitta, così l'arco resta liscio anche nel file;
  - **smusso alla base** (0–3 mm, a 45°): compensa lo schiacciamento del
    primo strato sul piano di stampa.
  Fra arrotondamento e smusso resta sempre almeno mezzo millimetro di
  parete diritta. Nello stesso passo: spessore al bordo, raccordo del
  rilievo verso il bordo, spessore minimo.
- **Suddivisione** (passo RILIEVO, livelli 0–3), come la Subdivision
  Surface di Blender: la superficie diventa il limite di Catmull-Clark di
  una maglia di controllo regolare (1,2, 2 o 3 mm), continua e arrotondata
  in ogni punto, senza cuciture. Le forme grandi restano e i dettagli più
  piccoli della maglia si fondono. A differenza della levigatura, che
  ammorbidisce il segnale e mantiene le altezze massime, agisce sulla
  superficie finita. Il numero di triangoli non cambia, e anteprima ed
  esportazione mostrano la stessa superficie.
- I passi non sono più numerati, così i sei pulsanti stanno su una riga.
- I parametri salvati con le versioni precedenti si caricano con spigoli
  vivi e senza suddivisione, cioè il modello di allora.
- Invariato: ogni modello è un solido chiuso e manifold, senza pieghe, mai
  più sottile dello spessore minimo; verificato anche su 3000 forme
  casuali con bordo arrotondato e smusso.

Test: +10, **395 totali**.

## 0.10.1 — STAMPA 3D: cinque passi, controlli da trascinare, anteprima dal vivo

La scheda STAMPA 3D è stata ridisegnata perché si capisca subito che cosa
fa ogni regolazione e il modello segua la mano.

- **Cinque passi**, uno per pagina: 1 ORIGINE, 2 ONDE, 3 RILIEVO, 4 FORMA,
  5 STAMPA. Sotto i passi un riquadro di guida spiega il passo corrente e,
  quando il puntatore è su un controllo, che cosa fa quel controllo.
- **Controlli da trascinare**, accanto ai cursori:
  - ORIGINE: la striscia del segnale intero con la finestra che disegna il
    modello; si trascina per spostarla, il bordo destro la allarga. Sotto,
    le onde della finestra filtrate nella banda scelta;
  - ONDE: un quadrante con le due famiglie di onde (uomo e cane, o
    elettrodi frontali e posteriori) sopra la sagoma della lastra; una
    maniglia cambia l'angolo fra le famiglie, un trascinamento libero le
    ruota insieme. Una riga dice quante creste attraversano la lastra e
    ogni quanti millimetri;
  - RILIEVO: la sezione del modello lungo la lunghezza, con una maniglia
    per cime, quota media, valli, spessore minimo, bordo e raccordo;
  - FORMA: la pianta sul piano della stampante, con maniglie per
    larghezza, lunghezza e contorno, e formati pronti (ellisse, ovale,
    cerchio, quadrato, A4).
- **Anteprima dal vivo:** mentre un controllo si muove, la vista 3D mostra
  subito una bozza del modello (25–70 ms per passo) con il valore che sta
  cambiando in sovrimpressione e le misure del modello; quando la mano si
  ferma, il modello viene rifinito e verificato. Linee di livello
  facoltative (ISOLINEE).
- **Punti di partenza** con l'immagine di ciascuno: Riferimento, Trama
  fitta, Onde lunghe, Creste aguzze, Tessuto, Dune. Cambiano onde e
  rilievo; sorgente e forma restano.
- **ANNULLA / RIPETI** (Ctrl+Z / Ctrl+Y): ogni gesto è un passo.
- Invariato: ogni modello è un solido chiuso e manifold; l'esportazione
  ricostruisce il modello alla risoluzione scelta e lo scrive solo se
  supera la verifica completa.

Test: +9, **385 totali**.

## 0.10.0 — STAMPA 3D: lastre in rilievo dalle onde dell'EEG

Una nuova scheda, **STAMPA 3D**, genera modelli da stampare in 3D sul
modello di riferimento «test3 smooth15»: una lastra a base piana con un
rilievo di creste incrociate.

- **Come nasce il rilievo.** Ogni canale dell'EEG attraversa la lastra come
  un'onda: il tempo del segnale scorre lungo la sua direzione, e una cresta
  del segnale diventa una cresta sulla lastra. I canali formano due
  famiglie con direzioni diverse (l'uomo e il cane, oppure gli elettrodi
  frontali e quelli posteriori di una sola cuffia); dove si incrociano
  nasce il rilievo.
- **Sorgente delle onde**, in tre modi:
  - EEG simulato (uomo e cane, solo uomo, solo cane), con un numero di
    variante: lo stesso numero dà sempre lo stesso modello;
  - ARCHIVIO: le registrazioni fatte con ● REGISTRA UOMO+CANE compaiono
    come una sola sessione, uomo contro cane; le altre una per una. In
    ARCHIVIO il pulsante MODELLO 3D apre la registrazione scelta
    direttamente nella nuova scheda;
  - FILE: un file EEG esterno (EDF/BDF, CSV/TXT, NPZ/NPY, file del Recorder
    g.tec), letto dove si trova.
  Il cursore «inizio» sceglie il punto del segnale da cui partire.
- **Onde:** banda di frequenze, campo (quanti secondi di EEG attraversano
  la lastra: più secondi, onde più fitte), direzione, incrocio fra le due
  famiglie, ventaglio dei canali, equilibrio fra le famiglie, irregolarità.
- **Rilievo:** quota media, altezza delle cime e profondità delle valli
  regolabili separatamente, profilo delle creste (piene o aguzze),
  levigatura.
- **Forma:** larghezza e lunghezza (30–400 mm), contorno da ellisse a
  rettangolo arrotondato, spessore al bordo, raccordo del rilievo verso il
  bordo, spessore minimo.
- **Anteprima** del modello sul piano della stampante, navigabile con il
  mouse, con le viste tre quarti, dall'alto e di lato; si aggiorna mentre
  si regolano i cursori.
- **Verifica per la stampa:** ingombro, volume e peso indicativo in PLA,
  spessore minimo, pendenza massima, solido chiuso e manifold, e se il
  modello entra nel piano della stampante scelta (dritto o ruotato).
- **Esportazione** in STL binario, 3MF (con unità di misura e parametri) e
  OBJ, alla risoluzione scelta. Il file viene scritto solo se il modello
  supera la verifica. I parametri si possono salvare in un file e
  ricaricare, anche da un .3mf esportato da qui; restano al riavvio.

Ogni modello, con qualunque combinazione di parametri, è un solido chiuso e
manifold appoggiato su una base piana: nessun bordo aperto, nessun
triangolo degenere, nessuna piega della superficie, nessun supporto
necessario.

Test: +41, **376 totali**.

## 0.9.13 — navigazione della vista 3D fluida

- **Movimento morbido.** Il mouse dice dove andare e la vista ci arriva in
  modo continuo, fotogramma per fotogramma, invece di saltare a ogni
  evento del mouse. La risposta resta pronta: due terzi del movimento in
  meno di un decimo di secondo.
- **Rotazione attorno al centro della scena.** La scena gira su se stessa
  restando al suo posto e della stessa grandezza; prima veniva
  reinquadrata a ogni angolo, e girando si gonfiava e si restringeva.
  Lasciata andare in movimento, la rotazione continua un poco e rallenta;
  un nuovo clic la ferma.
- **Rotella: ci si avvicina davvero, verso il punto indicato.** La camera
  entra nella scena, con la prospettiva che cambia, e il punto sotto il
  puntatore resta lì. Puntando accanto alle onde ci si avvicina alla parte
  più vicina, senza perdere la scena.
- **Tasto destro:** la scena segue il puntatore.
- **Doppio clic:** il ritorno all'inquadratura iniziale è una transizione,
  non un salto.
- L'inquadratura iniziale non cambia: finché non si tocca la vista, il
  disegno è identico a prima, pixel per pixel. Il punto di vista salvato
  dalle versioni precedenti viene ripreso (lo spostamento di allora no).

Test: +4, **335 totali**.

## 0.9.12 — pannello della proiezione: solo ciò che si regola

- **Pannello PROIEZIONE senza campi spenti.** Con la vista 3D «secondi» e
  «ampiezza» comparivano disattivati. Ora il pannello mostra solo ciò che
  agisce sul contenuto scelto:
  - per la vista 3D ci sono direttamente le REGOLAZIONI a cursore
    (contrasto, spessore linee, campo visibile, ampiezza e, con la forma
    MESH, tessuto), le stesse di STUDIO: spostate qui si vedono anche nel
    pannello di STUDIO, e viceversa;
  - per le tracce, campo visibile e ampiezza, anch'essi a cursore al posto
    dei campi numerici;
  - forma e movimento lento del punto di vista compaiono solo con la vista
    3D.
- **Campo visibile senza ripartire da capo.** Cambiandolo, la vista 3D e le
  tracce tengono ciò che è già arrivato: il presente resta, il passato si
  allunga o perde la parte più vecchia. Il cursore si può trascinare anche
  durante la proiezione.
- **Tessuto solo con MESH** anche nelle REGOLAZIONI di STUDIO: con LINEE
  non avrebbe effetto.

Test: +3, **331 totali**.

## 0.9.11 — regolazioni della vista 3D, proiezione senza barra del titolo

- **Proiezione a tutto schermo senza barra del titolo, anche con un solo
  schermo.** Con «a tutto schermo» la proiezione copre lo schermo scelto
  senza barra del titolo né cursore anche quando c'è solo lo schermo del
  PC; prima, in quel caso, si apriva in una finestra. Esc riporta la
  finestra con la sua barra, un secondo Esc la chiude, F11 torna a tutto
  schermo. Se i tasti arrivano all'app invece che alla proiezione, Esc la
  riporta comunque in una finestra.
- **REGOLAZIONI della vista 3D.** Un pulsante accanto a FORMA e
  DISPOSIZIONE apre un pannello con:
  - contrasto (40–250 %): quanto le linee risaltano sul fondo;
  - spessore linee (1–3 px): onde, fili e sezioni;
  - campo visibile (2–20 s): quanti secondi di EEG si vedono, dal presente
    in primo piano al passato in fondo; cambiandolo la vista riparte da
    capo;
  - ampiezza (0,30–3 ×): l'altezza delle onde;
  - tessuto (0–200 %): quanto si vedono i fili fra le onde nella forma
    MESH; a zero restano solo le onde.

  Ogni modifica si vede subito, in STUDIO e in proiezione, e resta alla
  riapertura; VALORI INIZIALI riporta tutto com'era. Il pannello della
  PROIEZIONE ha lo stesso pulsante, e i suoi campi «secondi» e «ampiezza»
  valgono ora solo per le tracce.
- **Campi disattivati riconoscibili.** Menu, campi numerici e caselle
  disattivati appaiono attenuati, come già i pulsanti. «ripeti», che vale
  solo per la sorgente FILE, è spento fin dall'avvio con il simulatore.

Test: +6, **328 totali**.

## 0.9.10 — vista 3D navigabile, i momenti caotici restano

- **Vista 3D navigabile con il mouse.** Si trascina per ruotare la scena,
  con il tasto destro (o Maiusc) la si sposta nell'inquadratura, con la
  rotella ci si avvicina fino a stare dentro le onde, e il doppio clic
  torna all'inquadratura iniziale. A qualunque angolo la scena resta
  centrata e riempie lo schermo. La proiezione mostra lo stesso punto di
  vista impostato in STUDIO (sul proiettore il doppio clic continua a
  chiuderla), e il punto di vista resta alla riapertura. Una nota accanto
  a FORMA e DISPOSIZIONE ricorda i comandi.
- **Più grande nello schermo.** L'inquadratura iniziale lascia meno
  margine intorno alla scena.

- **Momenti caotici e interferenze visibili anche nella mesh.** La vista 3D
  era troppo «normalizzata»:
  - la scala dell'ampiezza seguiva il 90° percentile degli ultimi secondi:
    un momento caotico la alzava in pochi secondi e veniva ridimensionato,
    e la calma che seguiva sembrava piatta. Ora segue la mediana
    dell'attività, che una raffica quasi non sposta, in circa 20 s;
  - il limite morbido tagliava i picchi a un'altezza fissa, con tetti
    piatti. Ora è più alto e più graduale, e un artefatto resta grande;
  - le onde erano ammorbidite di 6 ms e il tessuto di 10, e una raffica
    muscolare o un'interferenza veloce sparivano. Ora 2 e 4 ms: si vedono
    come grana fitta;
  - nella mesh la camera è un po' più bassa, così le altezze si leggono
    meglio, e c'è più spazio sopra e sotto per i picchi.

  La fluidità non cambia: 60 fotogrammi al secondo, circa 1 ms di
  processore per fotogramma.

Test: +5, **322 totali**.

## 0.9.9 — vista 3D senza il blocco

- **Niente più volume sotto la superficie.** La forma MESH torna come nella
  0.9.7: un tessuto libero, con il suo bordo frontale luminoso e UOMO e
  CANE sotto, senza la parete frontale, i fianchi e la base aggiunti nella
  0.9.8. Restano i miglioramenti della 0.9.8: tutti i campioni (i momenti
  densi dell'EEG si vedono), linee nascoste esatte, scorrimento continuo a
  60 fotogrammi al secondo con circa 1 ms di processore per fotogramma.

Test: **317 totali**.

## 0.9.8 — vista 3D sulla scheda grafica, morbidezza dei CC come tempo

- **Vista 3D sulla scheda grafica.** In STUDIO e in proiezione la vista 3D
  è disegnata con OpenGL:
  - le onde usano tutti i 250 campioni al secondo, appena ammorbiditi
    (circa 6 ms), così i momenti densi di un EEG vero, come una raffica di
    attività rapida o un artefatto muscolare, si vedono sulle curve invece
    di essere spianati. Il tessuto fra le onde è un po' più calmo (circa
    10 ms);
  - il tempo scorre continuo, per frazioni di campione, a 60 fotogrammi al
    secondo, e ogni campione resta al suo posto mentre si allontana;
  - con la forma MESH la superficie è la faccia superiore di un volume: dal
    bordo scendono fino a una base la parete frontale, con UOMO e CANE, e
    il fianco. Le linee nascoste sono tolte esattamente, a qualunque
    densità, senza ombreggiature;
  - un fotogramma costa circa 1 ms di processore, contro 17 della versione
    precedente: il motore MIDI, che lavora nello stesso processo, non ne
    risente.

  Dove OpenGL non c'è, l'app usa la vista di prima.
- **Morbidezza dei CC come tempo.** In CC PER CANALE e in COERENZA la
  morbidezza è il tempo con cui il CC segue il segnale: un cursore su scala
  logaritmica, da «nessuna» a 30 s, e accanto il valore, che si può anche
  scrivere. Prima si regolava con le freccette un coefficiente da 0 a 0,99.
  Le configurazioni salvate restano valide.
- **Uscita come barra.** Il tratto del parametro percorso, da 0 a 127, è
  una barra con le due estremità da trascinare; accanto, i due valori
  esatti.
- **Scheda CC / CANALE riordinata.** Ogni canale sta su due righe
  allineate: banda, numero CC e canale MIDI; poi morbidezza, uscita e
  inverti. Prima «inverti» finiva attaccato a «morbidezza». I nuovi
  cursori non cambiano valore se si scorre la pagina con la rotella senza
  averli cliccati. In COERENZA i campi non sono più stirati per tutta la
  larghezza.

Test: +5, **317 totali**.

## 0.9.7 — vista 3D a mesh, pulsanti interi su ogni schermo

- **FORMA MESH.** In alternativa alle linee, la vista 3D unisce le onde
  dell'uomo e del cane in un'unica superficie. Fra un canale e l'altro
  scorrono fili sottili il cui colore passa per gradi dal rosa al ciano; le
  onde vere restano le linee più luminose, e sezioni trasversali a
  intervalli regolari di tempo ne tengono la forma. La superficie è opaca e
  nasconde ciò che sta dietro, senza ombreggiature. Il punto di vista è più
  alto, di tre quarti, perché i picchi non si coprano a vicenda. Per la
  superficie le onde sono appena ammorbidite nel tempo (circa 20 ms): il
  MIDI non ne è toccato.
- **FORMA e DISPOSIZIONE in STUDIO.** Sopra la vista 3D si sceglie la forma
  (LINEE, MESH) e la disposizione (AFFIANCATI: uomo a sinistra, cane a
  destra; INTRECCIATI: un canale dell'uomo e uno del cane, a turno); la
  scelta resta alla riapertura. Nel pannello della PROIEZIONE la forma ha
  una voce propria.
- **Più tempo al motore MIDI.** La vista 3D, in STUDIO e in proiezione, si
  ridisegna 30 volte al secondo invece di 60: si muove lentamente, e il
  tempo risparmiato resta al motore che genera il MIDI, che lavora nello
  stesso processo. Le tracce restano a 60.
- **Pulsanti tagliati sugli schermi più piccoli.** Quando la finestra era
  più stretta della riga TRASPORTO (ingrandita su uno schermo piccolo o con
  il ridimensionamento di Windows al 125–150%, oppure affiancata a un'altra
  finestra) Qt restringeva il pulsante più largo, e «● REGISTRA UOMO+CANE»
  perdeva le lettere ai lati. Ora configurazione, versione, AGGIORNAMENTI e
  ? passano su una seconda riga, sempre a destra, e nessun pulsante è più
  stretto della sua scritta. La finestra si stringe fino a circa 1120 px
  (prima 1530) e, se la dimensione salvata non entra nello schermo, si apre
  ridotta e centrata.

Test: +4, **312 totali**.

## 0.9.6 — note che restano accese, uscita dei CC, vista 3D e proiezione
Richieste dal campo.

- **Note accese fino al riavvio di Ableton.** PANIC, la chiusura della
  porta MIDI e la riconnessione dopo un blocco della porta mandavano solo
  All Notes Off (CC 123), che Ableton e molti strumenti non rispettano:
  una nota il cui note-off andava perso (porta loopMIDI bloccata, porta
  chiusa durante una nota) restava accesa. Ora l'app tiene il conto delle
  note accese su ogni porta e le chiude con note-off espliciti: allo stop,
  alla chiusura della porta, alla riconnessione e al primo invio che torna
  a passare dopo un blocco. PANIC manda un note-off per ogni nota di ogni
  canale, poi Sustain off, All Sound Off e All Notes Off: spegne anche le
  note rimaste da una sessione precedente o da un arresto improvviso.
  Inoltre una nota non viene più accesa due volte di seguito senza note-off
  in mezzo (un synth che impila le voci ne teneva una) e all'avvio si
  chiudono le note che una voce ricordava ancora da un'esecuzione
  interrotta.
- **CC: tratto di uscita e morbidezza al centesimo.** In CC PER CANALE e in
  COERENZA, «uscita da … a …» sceglie il tratto percorso dal parametro
  (per esempio 30–90 invece di 0–127). La morbidezza si regola al
  centesimo e accanto ne compare il tempo di risposta (0,93: circa 1,4 s).
- **ONDE.** Accanto al nome di ogni pannello si scelgono gli elettrodi da
  disegnare, per esempio le 4 uscite dell'amplificatore del cane; «Mostra
  tutte» torna agli 8. Riguarda la visualizzazione, non il MIDI, e resta
  alla riapertura.
- **VISTA 3D.** Le onde dell'uomo e del cane insieme, in prospettiva: il
  presente in primo piano, il passato che si allontana verso un punto di
  fuga e si dissolve, rosa e ciano alternati come nelle tracce, punto di
  vista in lento movimento. Prende il posto delle due tracce nella scheda
  STUDIO.
- **PROIEZIONE.** Una finestra a sé, a tutto schermo sul proiettore
  collegato in modalità Estendi (Windows: Win+P, Estendi), mentre l'app
  resta sullo schermo del PC; si apre senza togliere il fuoco all'app. Dal
  suo pannello si sceglie, anche durante la proiezione: schermo, tutto
  schermo o finestra, vista 3D o tracce, disposizione, secondi visibili,
  ampiezza, scritte, movimento del punto di vista. Con un solo schermo si
  apre in una finestra; se il proiettore viene scollegato si chiude.

Test: +28, **308 totali**.

## 0.9.5 — le voci della MAPPATURA verificate caso per caso
Verifica di ogni comando descritto nella MAPPATURA sul motore dell'app, con
le registrazioni ufficiali della BCI Core-8, il simulatore umano e cane e
segnali sintetici costruiti per ciascun caso: modifiche dal vivo, cambio di
sorgente, campioni persi. Correzioni:

- **Note che restavano accese.** In HOLD (legato) una nota rimaneva tenuta
  sul synth se, mentre suonava, si cambiava il canale MIDI della voce o la
  si disattivava (EVENTI, MARKOV, NOTE PER CANALE; CLIP se spento subito
  dopo un lancio): il note-off partiva sul canale nuovo, o non partiva.
  Ora ogni nota si chiude sul canale da cui è partita, e una voce spenta
  chiude subito quello che sta suonando.
- **EVENTI e CLIP dopo un cambio di banda, di elettrodo o di sorgente.** Il
  riferimento adattivo restava quello precedente: un evento spurio subito,
  oppure fino a ~35 s quasi senza eventi. Ora il riferimento riparte da
  capo e dopo 2 s la voce lavora come all'avvio; lo stesso quando si
  riattiva una voce spenta.
- **NOTE e CC PER CANALE dopo un cambio di banda.** La nuova banda veniva
  letta sulla scala di valori della precedente: per 15–30 s note più basse
  e CC molto bassi. Ora la scala si ricalibra subito.
- **Perdita di segnale.** Quando la cuffia smette di trasmettere, i campioni
  mancanti restano fermi all'ultimo valore, e quella linea piatta entrava
  nei riferimenti adattivi: dopo 3 s di perdita EVENTI taceva per circa un
  minuto, CLIP per due, le note per canale restavano spostate per 30–60 s.
  Ora la linea piatta vale come assenza di segnale (le voci tacciono, i CC
  restano fermi) e le finestre a cavallo dell'interruzione non vengono
  analizzate: finita la perdita, gli eventi riprendono come se non ci fosse
  stata.
- **COERENZA ricalcolata.** La misura su 1 s, in segmenti da 0,25 s, in
  delta valeva sempre 0; un ritmo comune a 6 Hz compariva anche in alpha
  (117); segnali indipendenti davano circa 18, e il ronzio di rete veniva
  letto come coerenza in gamma (85). Ora la coerenza è calcolata sugli
  ultimi 4 secondi con risoluzione di 1 Hz, il ronzio è escluso e il valore
  di fondo è corretto: segnali indipendenti danno 0–1, un ritmo comune
  120–127 solo nella sua banda. La prima lettura arriva 4 s dopo l'avvio.
- **MARKOV legge l'EEG in modo relativo.** Sulle registrazioni vere la beta
  restava fra 0,37 e 0,52 della sua scala fissa: quasi sempre due note per
  passo, velocity fra 70 e 80, mai il massimo di note. Ora ogni banda,
  mediata sugli ultimi secondi, è confrontata con i propri valori degli
  ultimi tre minuti: passi da una a quattro note, velocity da 40 a 120, un
  cambiamento che dura minuti resta leggibile e un artefatto di movimento
  non altera le frasi successive.
- Descrizioni della MAPPATURA aggiornate di conseguenza.

Verificati senza modifiche: soglia relativa di EVENTI e CLIP, scelta della
banda, scala, tonica, intervallo e canale di MARKOV, morbidezza, durata
delle note, escursione dei CC per canale.

Test: +22, **280 totali**.

## 0.9.4 — configurazione in uso, registrazione UOMO+CANE, voci spiegate
Richieste dal campo.

- **Configurazione in uso sempre visibile, con salvataggio diretto.** Il
  nome della configurazione compare nella barra del TRASPORTO, nella scheda
  MAPPATURA e nel titolo della finestra; un pallino rosa segnala modifiche
  non salvate. SALVA sovrascrive la configurazione in uso senza chiedere il
  nome (prima SALVA CONFIG lo chiedeva ogni volta, proponendo "my_config");
  SALVA COME… ne crea una nuova e chiede conferma prima di sovrascriverne
  un'altra; CARICA… avvisa se ci sono modifiche non salvate. Alla
  riapertura l'app riparte dalla configurazione in uso, comprese le
  modifiche non ancora salvate: prima ripartiva sempre dalle impostazioni
  predefinite e la mappatura andava ricaricata a mano.
- **REGISTRA UOMO+CANE.** Avvia le registrazioni dei due pannelli nello
  stesso istante, dopo aver fatto partire quelli fermi; lo scarto tra le due
  è al massimo un pacchetto (circa 16 ms con le cuffie). Le registrazioni
  hanno la stessa ora di inizio e lo stesso nome di sessione; in ARCHIVIO,
  CARICA SESSIONE → UMANO + CANE le riproduce sui due pannelli insieme. Se
  qualcosa sta registrando, lo stesso pulsante ferma tutte le
  registrazioni.
- **EVENTI, COERENZA, MARKOV e CLIP descritti nell'app.** Ogni scheda della
  MAPPATURA si apre con una descrizione della voce: che cosa ascolta, quando
  interviene, che cosa invia (canale e numeri predefiniti) e come si usa in
  Ableton. Ogni parametro ha un suggerimento al passaggio del mouse; alcune
  etichette sono più chiare ("note per frase (max)", "numero CC").
- Scheda ARCHIVIO interamente in italiano.
- I test non scrivono più nella cartella dati dell'app installata
  (`~/.sogno_cane`).

Test: +16, **258 totali**.

## 0.9.3 — l'EEG dal vivo scorre fluido, senza ritardo che cresce
Segnalazione dal campo: lo scorrimento dei dati in SOGNO_CANE era lento e a
scatti.

**Verifica alla fonte.** Sulle registrazioni ufficiali g.tec della BCI
Core-8 (colonna DT del Recorder = millisecondi tra due campioni ricevuti):
la cuffia campiona a 250 Hz senza perdere campioni e li consegna via
Bluetooth **a pacchetti di 4 ogni ~16 ms** (~60 al secondo; il 5% arriva in
ritardo, 8 insieme dopo ~32 ms). Nel Recorder non esiste un'impostazione
della frequenza di uscita: la fonte va bene. Misurato anche che, rispetto
all'orologio del PC, la cuffia va a ~250,65 Hz e non a 250 esatti.

**Diagnosi** (emulatore fedele del Recorder — stessa cadenza, stesso
formato — e la vera finestra dell'app, due cuffie, 60 s):
- l'app ritagliava il flusso in blocchi di 25 campioni ogni 100 ms del
  *proprio* orologio: il tracciato si muoveva 10 volte al secondo, a salti
  di 100 ms di segnale (anche 200), con fermi fino a 120 ms;
- disegnare le tracce costava ~43 ms a fotogramma per i due pannelli (linee
  da 1,4 px con antialias, fuori dalla via veloce di Qt): ~16 ridisegni al
  secondo e un core del processore quasi saturo (96%);
- consumando 250 campioni/s esatti mentre la cuffia ne manda 250,65, il
  ritardo tra cuffia e musica cresceva di ~0,1–0,15 s al minuto: dopo ~13
  minuti 2 secondi, poi campioni scartati;
- a ogni aggiornamento della riga di stato (2 volte al secondo) l'app
  riapplicava lo stile alle etichette e Qt ricalcolava l'impaginazione di
  tutto il pannello, grafico compreso.

**Soluzione:**
- la sorgente dal vivo consegna i campioni **appena arrivano** e il motore
  segue l'orologio della cuffia: niente più ritagli né deriva. L'analisi
  resta esattamente ogni 100 ms anche con pacchetti piccoli;
- il tracciato **scorre in continuo** a 60 fotogrammi al secondo: un piccolo
  margine (~36 ms) assorbe i pacchetti Bluetooth e i blocchi del
  simulatore/file, misurando la velocità reale dei dati;
- tracce da 1 px sulla via veloce di Qt (~5 ms a fotogramma invece di ~43),
  buffer del grafico senza copie, stile delle etichette toccato solo quando
  cambia. Se il PC non regge 60 fotogrammi, scende da solo a 30;
- la riga di stato mostra la **frequenza misurata** dei dati in arrivo
  ("EEG dal vivo 250 Hz"; in rosa se il Recorder ne manda meno) e, col
  mouse sopra, come arrivano: blocchi, pause, pacchetti Bluetooth, campioni
  persi alla fonte. `--live-test` stampa la stessa misura;
- trovato durante i test e corretto: il garbage collector di Python poteva
  girare nei thread di ricezione e del motore e distruggere lì oggetti Qt,
  con possibile **blocco definitivo della finestra**. Ora gira solo nel
  thread dell'interfaccia;
- le registrazioni fatte dall'EEG dal vivo finivano in archivio come
  "simulator": ora risultano "live:UDP 1001".

**Risultato** (stesse condizioni, prima → dopo): movimenti del tracciato
9,8 → 61,6 al secondo; passo 100 ms → 16 ms di segnale; fermo più lungo
120 ms → un fotogramma; ritardo cuffia→analisi da 2 a 90 ms in un minuto →
1 ms costante; CPU 96% → 79% di un core con quattro volte i fotogrammi.
Verificato anche sul runtime Python 3.11 del pacchetto portatile. Test: +24,
**242 totali**; quelli sul flusso falliscono sulla 0.9.2 e passano ora.

## 0.9.2 — la scelta della cuffia viene sempre rispettata
Difetto della 0.9.1, trovato preparando la guida illustrata: con due
Recorder, quando nel dialogo si sceglieva il segnale per il pannello UMANO,
il pannello poteva prendersi invece l'**altra** cuffia — quella che per
caso aveva trasmesso per prima all'apertura. La regola "se il tuo Recorder
tace, prendi quello libero" scattava anche quando il Recorder scelto
semplicemente non aveva ancora parlato. Effetto: in circa metà dei casi i
pannelli uscivano invertiti rispetto alla scelta, e l'etichetta continuava a
mostrare il mittente scelto all'inizio. Nessuno specchio né mescolanza (ogni
pannello riceveva comunque un segnale puro), ma la scelta "per batteria" non
era affidabile.

- Un segnale scelto non viene più scavalcato: il pannello aspetta il suo
  Recorder. Il cambio automatico resta solo per un Recorder che, dopo aver
  trasmesso, tace a lungo e riparte da un nuovo indirizzo.
- L'etichetta della sorgente si aggiorna continuamente e mostra sempre il
  mittente realmente collegato.
- Verificato 6 volte su 6 con due Recorder simulati; nuovo test che fallisce
  sulla 0.9.1 e passa ora. Test: +2, **218 totali**.

## 0.9.1 — due cuffie, due segnali distinti
Segnalazione dal campo: con due sessioni del BCI Core Recorder attive (uomo
e cane), SOGNO_CANE leggeva un solo EEG e lo mostrava uguale su entrambi i
pannelli.

**Diagnosi** (riprodotta con due Recorder simulati e i veri pannelli): l'app
identificava un flusso EEG **solo dal numero di porta UDP**. Così:
- due Recorder sulla stessa porta — ed è il caso normale, perché ogni
  Recorder nasce su 1001 — finivano **mescolati campione per campione** in un
  solo pannello;
- l'opzione `SO_REUSEADDR` permetteva a due pannelli di ascoltare la stessa
  porta: su Windows il secondo restava muto, oppure — con l'invio in
  broadcast — riceveva **la copia esatta del primo** (lo specchio);
- la ricerca automatica del secondo pannello riproponeva, e preselezionava, il
  segnale già usato dal primo.
Su 5 configurazioni realistiche la 0.9.0 ne sbagliava 4.

**Soluzione:**
- un solo ricevitore per porta (`UdpHub`), in **uso esclusivo**
  (`SO_EXCLUSIVEADDRUSE`): nessun altro socket può più condividerla di
  nascosto;
- i dati vengono smistati per **mittente**: ogni Recorder trasmette dal suo
  indirizzo, e **ogni pannello si prende un solo Recorder**. Funziona anche
  con entrambi i Recorder sulla porta predefinita, senza toccare le
  impostazioni;
- la ricerca elenca ogni segnale con chi lo sta già usando e **non offre mai
  al secondo pannello il segnale del primo**; se trasmette un solo Recorder,
  il secondo pannello lo dice chiaramente invece di copiarlo;
- se un Recorder riavvia la trasmissione (cambia indirizzo di invio), il suo
  pannello lo ritrova da solo, senza toccare l'altro;
- nuovo pulsante **SCAMBIA EEG**: se uomo e cane risultano invertiti si
  scambiano all'istante (i dati in rete non dicono quale cuffia sia del
  cane: lo sa solo chi le indossa). Il dialogo di scelta mostra la batteria
  di ciascun segnale, da confrontare con la finestra del Recorder;
- la porta 1000 non viene più sondata: è quella su cui il Recorder *ascolta*
  i trigger;
- `--live-test` misura ogni cuffia separatamente, fianco a fianco.

Verificato con due registrazioni reali del BCI Core inviate insieme sulla
stessa porta 1001: ciascun pannello riceve la sua, con i contatori dei
campioni tutti consecutivi (nessuna mescolanza), e il MIDI reale esce da
entrambi. Test: +13, **216 totali**.

## 0.9.0 — pronto per le cuffie vere: verificato sui dati reali del BCI Core
Studiando la g.tec Suite 2024 arrivata con i dispositivi, il codice sorgente
ufficiale dei ricevitori g.tec e le registrazioni pubbliche fatte col
Unicorn BCI Core, è emerso che la 0.8.0 **non era compatibile** con il
dispositivo vero. Qui la correzione di ogni punto, verificata facendo
scorrere quelle registrazioni reali nell'app.

- **Il Recorder trasmette testo, non numeri binari.** Il ricevitore UDP
  ufficiale di g.tec fa solo `Encoding.ASCII.GetString(...)`: ogni
  datagramma è una riga CSV (`EXG 1..8, SATURATION, CNT, BAT, VALID, DT,
  TRIG`, virgola come separatore, punto decimale). La 0.7.0 aveva esteso al
  Recorder il formato binario a 17 float dell'Unicorn UDP Interface
  (Hybrid Black): con il Recorder vero l'app avrebbe scartato quasi tutto.
  Ora testo e binario si riconoscono da soli, anche più righe per pacchetto,
  CRLF, padding, intestazioni, variante con punto e virgola.
- **Offset elettrico (DC).** Il BCI Core è accoppiato in DC: ogni elettrodo
  arriva con 20.000–77.000 µV di offset che deriva. Sul dato reale il
  vecchio calcolo dava **100% delta e 0% a tutto il resto**: la musica
  avrebbe seguito l'offset, non il cervello. Ora ogni finestra viene
  privata di offset e deriva lineare prima dello spettro.
- **Ronzio di rete a 50 Hz.** Con elettrodi a secco era il **100% della
  banda gamma**. Ora i 50 Hz e le armoniche sono esclusi da tutte le bande
  (configurabile: `MappingConfig.mains_hz`). Risultato sui dati reali:
  a occhi chiusi l'alfa è il 52% della potenza posteriore, a occhi aperti
  il 15% — l'effetto Berger, chiarissimo (rapporto 8:1).
- **Buchi del Bluetooth.** Il dispositivo marca i campioni persi con
  VALID = 0, e la 0.7.0 durante un'interruzione passava al motore degli
  zeri: accanto a 50.000 µV di offset è un gradino enorme che fa scattare
  tutte le voci insieme. Ora si tiene l'ultimo campione valido, sia dal
  vivo sia rileggendo i file.
- **EVENTI e CLIP tornano a suonare.** Le soglie fisse (80 e 60 µV²) erano
  tarate sul simulatore: sul dato reale EVENTI scattava **0 volte al
  minuto** (anzi, non era mai scattata nemmeno col simulatore) e CLIP 1,6.
  Ora sono **adattive**: un evento parte quando la banda sale di N
  "deviazioni tipiche" sopra la propria norma recente — lo stesso risultato
  su simulatore, cuffie a secco o con gel, umano o cane. Tarate sui dati
  reali: CLIP ~16/min (la densità che si sentiva già col simulatore),
  EVENTI ~12/min. La soglia fissa in µV² resta disponibile togliendo la
  spunta "adattiva". Le vecchie configurazioni passano da sole al modo
  adattivo.
- **Forma d'onda visibile con i dati reali.** Disegnava i valori grezzi:
  con l'offset le tracce finivano fuori schermo. Ora il display toglie
  offset e ronzio di rete (filtro causale, nessun salto all'avvio).
- **File del Recorder letti correttamente.** I CSV e BDF del Recorder
  venivano letti come 14 "canali" (anche contatore, batteria, trigger…) e
  funzionavano solo perché l'EEG viene per primo. Ora si tengono solo gli
  8 EXG e i campioni persi vengono ricuciti. Il lettore BDF è stato
  verificato su un file reale: coincide col CSV entro 0,02 µV.
- **Diagnostica `--live-test` più utile:** dice da quale programma g.tec
  arrivano i dati, l'offset di ogni elettrodo, l'ampiezza EEG senza
  ronzio (così si riconosce un elettrodo con cattivo contatto) e quanti
  campioni si perdono.
- **Guida `EEG_COLLEGAMENTO.txt` riscritta** sulla procedura reale:
  attivazione della licenza nel launcher g.tec, download del Recorder,
  impostazioni di rete, filtri consigliati, due cuffie.
- Test: +30 (formato reale del Recorder, offset e rete, campioni persi,
  soglie adattive e indipendenza dalla scala, file del Recorder, display)
  — **203 totali**.

## 0.8.0 — interfaccia leggibile, in italiano, che dice la verità
Nasce da un problema concreto: dopo aver installato la 0.7.0 non si capiva
se fosse cambiato qualcosa. Non era un difetto dell'aggiornamento — era
l'interfaccia che non lo diceva.

- **La versione è sempre visibile**: nel titolo della finestra e accanto al
  pulsante AGGIORNAMENTI. Prima si scopriva solo cliccando.
- **"Cosa è cambiato" dopo ogni aggiornamento**: all'avvio successivo appare
  una finestrella con versione e note di rilascio. Le note venivano già
  scaricate e poi buttate via; ora `update_apply.py` le lascia in
  `updates/last_applied.json` e l'app le mostra una volta sola.
- **Avviare senza MIDI non è più un silenzio inspiegabile**: lo stato dice
  "NESSUNA PORTA MIDI — non uscirà alcun suono" e la riga di salute lo
  ripete. Niente finestra modale: bloccare l'utente durante una
  performance sarebbe peggio del problema.
- **Riga di salute leggibile e a colori**: prima 8pt grigio spento, ora
  monospaziata e a colpo d'occhio — verde quando entra segnale ed esce
  MIDI, rosa quando qualcosa non va (nessun dato EEG, MIDI scollegato,
  invii falliti), grigia da fermo.
- **COLLEGA è un richiamo all'azione** (giallo) finché il MIDI non è
  collegato, poi torna un pulsante qualsiasi: la gerarchia rispecchia
  l'ordine reale delle operazioni.
- **Le tre sorgenti sono un controllo segmentato** (SIMULATORE / FILE /
  EEG DAL VIVO): quella attiva è illuminata, non più da indovinare leggendo
  un'etichetta. Se annulli la scelta del file o la connessione fallisce, il
  controllo torna a dire la verità invece di mentire.
- **UMANO e CANE si distinguono a colpo d'occhio**: banda colorata a
  sinistra e titolo ciano/arancio. Prima erano gemelli identici.
- **Il monitor ATTIVITÀ MIDI non ruba più spazio**: era fisso a 120px anche
  da vuoto; ora sta in un divisorio trascinabile e parte piccolo, lasciando
  la scena alla forma d'onda.
- **Tutta l'interfaccia è in italiano** — pulsanti, stati, messaggi, aiuto,
  schede di mappatura e archivio.
- Test: +10 sulle nuove garanzie UX (visibilità versione, avviso di
  aggiornamento a colpo singolo, coerenza del controllo segmentato, avviso
  MIDI non bloccante) — **173 totali**.

## 0.7.0 — EEG veri, in diretta
Fino alla 0.6.0 l'app sapeva solo **simulare** un EEG o **rileggere un file**:
non esisteva alcun percorso di acquisizione dal vivo (nessun socket, nessuna
seriale, nessun LSL nel codice). Con l'arrivo degli **Unicorn BCI Core** —
il modello che g.tec vende esplicitamente per registrazioni su umani, cani e
cavalli — questa versione aggiunge la lettura in tempo reale e la inietta nel
flusso di traduzione già collaudato, senza toccarlo.

- **Nuova sorgente LIVE (UDP)** — `sogno_cane/eeg/live.py`. L'app non parla
  col Bluetooth: consuma lo stream di rete che gli strumenti g.tec già
  emettono (Unicorn BCI Core Recorder → Network → *Sending data via UDP*,
  oppure Unicorn Suite → DevTools → `UnicornUDP.exe`). Zero dipendenze nuove:
  solo la libreria standard, quindi il bundle portabile resta invariato.
- **Formato riconosciuto da solo.** Il datagramma dell'Unicorn UDP Interface
  è di 68 byte = 17 float32 (`EEG1-8, ACC XYZ, GYR XYZ, BAT, CNT, VALID`):
  **coincide byte per byte** con il pacchetto che l'app usa dal primo giorno,
  quindi passa senza conversione. Il BCI Core Recorder invia invece le sue
  colonne (`EEG1-8, SAT, CNT, BAT, VALID, DT, STATUS`): l'app riconosce il
  layout dalla dimensione del datagramma e mappa batteria/contatore/validità
  al posto giusto, senza mai scambiare una flag di saturazione per un canale
  EEG.
- **Plug and play**: il pulsante **LIVE EEG** su ogni dispositivo ascolta le
  porte note, trova da solo quella attiva e si collega. Se ne trova più di
  una chiede quale; se non ne trova nessuna spiega cosa avviare e su quale
  porta. Due dispositivi = due porte (es. 1001 umano, 1002 cane), ognuno col
  proprio motore e la propria uscita MIDI.
- **Robustezza in scena** (nello spirito della 0.6.0): un buco sul filo non
  ferma più niente — il motore riceve silenzio e **riprende da solo** quando
  il segnale torna, mentre lo stato dice chiaramente *"LIVE EEG — silent for
  Ns (is the g.tec sender running?)"*. Il backlog è limitato: se il consumo
  rallenta si scartano i campioni vecchi invece di accumulare ritardo.
- **Diagnostica da riga di comando**: `python -m sogno_cane --live-test`
  cerca lo stream, dice porta, layout, campioni ricevuti e ampiezza di picco.
  Serve a rispondere in dieci secondi alla domanda "arriva qualcosa?".
- **Nota sui file**: i CSV registrati dal BCI Core Recorder erano già
  riproducibili con LOAD FILE (le 8 colonne EEG stanno in testa e finiscono
  correttamente nel motore); restano leggibili anche i BDF+.
- Test: +16 dedicati (layout dei tre mittenti, dropout, backlog limitato,
  datagrammi corrotti, rilevamento porta, pannello Qt, CLI) — **163 totali**.

## 0.6.0
Risponde ai feedback del 29/08: "quando cambio setup o fermo/riavvio
l'encefalogramma la comunicazione MIDI si interrompe, a volte un canale
smette di trasmettere, e l'app dice che manda dati mentre loopMIDI è
impallato"; "umano e cane sembrano identici, il ciclo del sonno del cane
(~20 min) non accelera mai in fase REM".

- **Fix: MIDI muto dopo STOP/START o cambio setup.** Le strategie di
  mappatura sopravvivono al motore (la UI riusa gli stessi oggetti), ma il
  nuovo motore riparte con l'orologio a zero: i timestamp di pacing della
  sessione precedente bloccavano le voci **per una durata pari all'intera
  sessione precedente** (10 minuti suonati = 10 minuti di silenzio dopo il
  riavvio, per voce). Ora l'avvio del motore azzera lo stato di runtime di
  ogni strategia (note ricordate, gate, throttle) e, per difesa in
  profondità, i gate si auto-riparano se rilevano l'orologio tornato
  indietro. Al riavvio le voci parlano subito e i CC ri-emettono subito il
  valore corrente (Ableton si riallinea senza aspettare una variazione).
- **Fix: "l'app manda ma loopMIDI è fermo".** Gli errori di invio rtmidi
  non vengono più inghiottiti: ora sono contati e visibili nella riga di
  stato di ogni dispositivo (`sent N` / `err N`). Dopo 8 invii falliti
  consecutivi l'app dichiara **MIDI STALLED** e **si riconnette da sola**
  alla stessa porta per nome (utile quando loopMIDI ricrea la porta o il
  driver si inceppa); alla riconnessione invia All-Notes-Off su tutti i 16
  canali per pulire eventuali note appese, e lo stato mostra
  "(reconnected)".
- **Fix: "uno dei nove canali smette di trasmettere".** La soglia di
  cambiamento (isteresi) poteva ammutolire per sempre una voce se la banda
  restava stabile. Nuovo controllo **"max silence"** (schede NOTES / CH):
  se una voce tace più di N secondi con segnale udibile, ritrigghera
  comunque (anche sulla stessa nota). Default **10 s**, 0 = OFF
  (comportamento precedente). Salvato nelle configurazioni, retrocompatibile.
- **Novità: architettura del sonno nel simulatore.** I profili HUMAN e DOG
  ora dormono davvero: il CANE cicla ogni **~20 minuti** con una coda REM
  (~5 min) in cui theta/beta/gamma salgono, le fluttuazioni accelerano
  (più note, più densità) e i "twitch" muscolari aumentano — il sogno si
  sente; l'UMANO segue il ciclo classico da **~90 minuti** con
  un'atonia REM più composta. I due stream divergono subito e non suonano
  più identici. I profili senza architettura del sonno restano stazionari
  come prima.

## 0.5.0
- **Durata delle note (gate) finalmente controllabile** — fix del feedback
  "la nota MIDI resta lunga ~2 secondi e blocca gli inviluppi". Prima il
  note_off partiva solo al *prossimo* evento (cambio di nota o fine frase):
  con gli intervalli di pacing di default una nota restava aperta 1.5–2.5 s,
  e con la soglia di cambiamento poteva restare aperta indefinitamente
  (suono continuo, inviluppi del synth bloccati).
- Nuovo controllo **"note length"** (in millisecondi) nelle schede
  NOTES / CH, MARKOV ed EVENTS: default **15 ms** — la nota diventa un
  trigger breve e gli inviluppi di Ableton attaccano/rilasciano liberamente.
  Impostando **0 = HOLD (legato)** si ritrova il comportamento precedente
  (nota tenuta fino al cambio di altezza).
- Il note_off temporizzato è inviato da uno **scheduler dedicato con
  precisione al millisecondo** (`NoteOffScheduler` in `core/engine.py`),
  perché il ciclo di analisi a 100 ms è troppo grossolano per note da 15 ms.
  Le note pendenti vengono rilasciate a STOP / fine file (niente note appese).
- Il parametro è salvato/caricato con le configurazioni (SAVE/LOAD CONFIG)
  ed è retrocompatibile: le config 0.3/0.4 caricano col default 15 ms.
- Robustezza (da review): un re-trigger della stessa nota con gate lungo non
  viene più troncato dal note_off precedente (supersessione nello scheduler);
  lo scheduler sopravvive a stop/start del motore; nessun thread/memoria
  trapelato a fine riproduzione file; contatore eventi thread-safe.

## 0.4.0
- **Canali MIDI 1–16 come Ableton**: l'interfaccia (schede di mapping e monitor
  MIDI) ora mostra i canali **1–16** invece di 0–15, per coincidere con la
  numerazione delle DAW. L'instradamento sul filo MIDI è invariato e corretto
  (verificato: il canale impostato è quello effettivamente trasmesso). Risolve
  la discrepanza per cui i canali in Ableton sembravano sfasati di 1.

## 0.3.0
- **Configurazioni complete salvabili**: dalla scheda MAPPING, "SAVE CONFIG" /
  "LOAD CONFIG" salvano e ricaricano l'intero setup di entrambi i dispositivi
  (profili, porte, loop e tutti i parametri di mapping) in
  `~/.sogno_cane/configs/`. (`sogno_cane/config.py`)
- **Icona dell'app**: logo onda EEG → nota, mostrato nella finestra/barra e
  usato dai collegamenti creati dall'installer. (`sogno_cane/assets/icon.ico`,
  generata da `tools/make_icon.py`)

## Non rilasciato (incluso in 0.3.0)
- **Aggiornamento automatico online** (`sogno_cane/update.py` +
  `portable/update_apply.py`): l'app controlla un manifest JSON, scarica la
  nuova versione con verifica SHA-256 e la applica al riavvio (con backup/
  rollback). Pulsante **UPDATES** per il controllo manuale; impostazioni
  `update_url` / `auto_update`. Strumento `tools/build_release.py` e guida
  `portable/AGGIORNAMENTI.txt`.
- **UI ridisegnata**: schede STUDIO / MAPPING / ARCHIVE, tema più compatto,
  forma d'onda ingrandita (prima schiacciata), niente più overlap.
- **Fix export CSV (ARCHIVE)**: il nome file ora è ripulito dai caratteri non
  validi su Windows (i due punti dell'orario); default in Downloads; `.csv`
  aggiunto in automatico.

## 0.2.0

### Funzionalità nuove
- **Registrazione & archivio**: pulsante `● REC` su ogni dispositivo; scheda
  `ARCHIVE` con rinomina, taglio (CUT di un intervallo), esportazione CSV,
  eliminazione e ricaricamento per riproduzione.
- **Caricamento file EEG** (`LOAD FILE`): riproduzione di `.edf`, `.bdf`,
  `.rec`, `.csv`, `.tsv`, `.txt`, `.npz`, `.npy` attraverso la pipeline MIDI.
  Lettore EDF/BDF pure-Python, validato bit-a-bit contro `pyedflib`.
- **Astrazione `PacketSource`**: il motore può essere alimentato dal simulatore
  o da un file (`ArrayPlaybackSource`).
- **Trasporto globale**: START ALL / STOP ALL / PANIC, aiuto in-app.
- **Persistenza impostazioni** (`settings.py`): profilo, porta MIDI, geometria
  finestra ricordati tra gli avvii.
- **Avvio robusto**: hook di eccezione con dialog + log; CLI `--selftest`,
  `--version`.

### Correzioni / miglioramenti
- **Pacing finalmente effettivo**: `min_interval_seconds`,
  `min_duration_seconds`, `change_threshold_norm` erano esposti nella UI ma
  ignorati dalle strategie (no-op). Ora il motore passa un orologio di
  simulazione deterministico (`WindowContext`) e le strategie lo rispettano.
  Densità di note ridotta da ~45/s a ~6/s.
- **Normalizzazione adattiva (AGC)** per le voci note e i CC: usa l'intera
  gamma indipendentemente dall'ampiezza assoluta del segnale.
- **Coerenza**: ritorna 0 con un solo segmento (prima sovrastimava a ~1).
- **Lockout in secondi** per clip launcher e threshold trigger (prima in
  "finestre", dipendente dall'hop).
- **Compatibilità all'indietro**: il mapper rileva strategie a 2 argomenti.
- Rimosso il codice duplicato/orfano `ui/` e `midi/` a livello di
  site-packages.
- Aggiunti `pyproject.toml`, `requirements.txt`, `README.md` e una suite di
  85 test (`pytest`).

## 0.1.0
- Versione iniziale: simulatore EEG human/dog, mappatura EEG→MIDI, UI PySide6.
