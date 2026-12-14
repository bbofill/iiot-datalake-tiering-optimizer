# Guia d'Estudi Completa i Clara — Persona 4

Tot el que necessites entendre de veritat sobre el projecte, el teu guió per a les Diapositives 8 i 9 de [`Presentacio_Final_v4.pptx`](Presentacio_Final_v4.pptx) i la teva part del codi (2 minuts).

---

## 1. Tot el projecte entès de principi a fi

### A) D'on surten els 10 TB, les 5 caixes (`P1`–`P5`) i el dataset de la NASA?
- **Per a què vam fer servir el dataset de la NASA (`21.47 MB`)?**  
  En un portàtil no podem guardar 10 TB reals. Vam agafar dades reals de sensors de motors de la NASA (100 motors), les vam multiplicar per 5 amb un 5% de soroll per tenir una mostra manejable de **21.47 MB**, i allà vam provar els 22 compressors reals per mesurar **quant redueixen l'espai** i **quant triguen a obrir-se**.
- **D'on surten els `10 TB`?**  
  Vam calcular que si una fàbrica tingués **5.000 turbines** enviant aquest mateix tipus de dades tot un mes, generaria **10.0 TB al mes**.
- **Què són `P1`, `P2`, `P3`, `P4` i `P5`?**  
  Són les **5 caixes per antiguitat** en què dividim aquests 10 TB mensuals:
  - **`P1` (0.5 TB):** dades d'**avui** (0–24 h) → es llegeixen molt (60 cops/mes), límit **15 s**.
  - **`P2` (1.0 TB):** d'**1 a 3 dies** → 30 lectures/mes, límit **35 s**.
  - **`P3` (1.5 TB):** de **3 a 7 dies** → 12 lectures/mes, límit **100 s**.
  - **`P4` (3.0 TB):** d'**1 a 4 setmanes** → 4 lectures/mes, límit **250 s**.
  - **`P5` (4.0 TB):** **històric (> 1 mes)** → gairebé no s'obre (0.1 cops/mes), límit **1.500 s**.
  *(Suma: `0.5 + 1.0 + 1.5 + 3.0 + 4.0 = 10.0 TB`).*

### B) Les 3 capes i els 3 compressors
- **Les 3 capes al núvol:**
  - **`Hot` (`1.20 TB`):** disc ràpid, car de guardar (`23 €/TB`), però **molt barat de llegir (`0.50 €/TB`)**.
  - **`Warm` (`2.50 TB`):** capa intermèdia (`12.50 €/TB` guardar, `10 €/TB` llegir).
  - **`Cold` (`10.0 TB`):** arxiu molt barat de guardar (`3.60 €/TB`), però **caríssim i lent de llegir (`30 €/TB`)**.
- **Els 3 compressors (i qui guanya):**
  - **`LZ4`:** comprimeix poc (~2.7×), però és el **més ràpid** obrint fitxers (5 ms). Guanya en dades urgents (`P1`, `P2`).
  - **`SNAPPY`:** és pitjor que `LZ4` en tot (comprimeix menys i és més lent) → el descartem.
  - **`ZSTD` (nivells 1–19):** comprimeix moltíssim (fins a 5.56×), però triga una mica més (~11 ms). Guanya en dades amb més marge de temps (`P3`, `P4`).

### C) On acaba cada cosa i per què guanya la nostra solució?
- **Repartiment òptim (`183.41 €/mes` teòrics / `193.04 €/mes` amb compressors reals):**
  - **`Hot` (100% plena):** s'hi fiquen **tot `P1`, tot `P2`, tot `P3` i la major part de `P4`**. Encabim **5.76 TB bruts** dins d'**1.20 TB físics** (**4.8×** de compressió mitjana). Fem això perquè llegir a `Hot` és baratíssim, i posant `LZ4` al que és urgent (`P1`–`P2`) i `ZSTD` fort al que té marge (`P3`–`P4`) cap tot sense passar-se de temps.
  - **`Warm` (6.6% usada):** funciona com a sobreeixidor (*rebosadero*) només per al tros de `P4` que ja no cap a `Hot`.
  - **`Cold` (20.5% usada):** s'hi fica **el 100% de `P5`** (l'històric), perquè com que gairebé mai es llegeix, no ens arruïnen les tarifes de lectura.
- **Per què és millor?**
  - Sense comprimir és **impossible** complir espai i temps.
  - Si ho envies tot a `Cold`, la factura puja a **2.748 €/mes** per les lectures.
  - Si fas servir un sol compressor (`LZ4`), costa **285.62 €/mes**.
  - El nostre model costa **193 €/mes reals** (**-35.8% d'estalvi**, més de **1.200 € l'any**).
  - A més, si ampliem `Hot` una mica (d'`1.20` a `1.40 TB`), **`Warm` es buida del tot** i estalviem un **16.5% extra** (`153.18 €/mes`).

### D) Què fem nosaltres vs. què fa Python (`scipy`) i conceptes clau
- **Model vs. Solver:** Nosaltres formulem les equacions i les regles (tant del problema continu com del model discret `MILP` per triar compressors reals), i **`scipy`** (`SLSQP`, `trust-constr`, `milp`) busca els números òptims. L'únic algorisme programat per nosaltres des de zero és **`AL-PGD`** (`src/pgd.py`).
- **Posar les restriccions a la mateixa escala:** Com que barregem `1.2 TB` amb `1.500 segons`, dividim cada regla pel seu límit (`espai / 1.2 <= 1`, `temps / 1500 <= 1`) perquè el buscador de mínims no doni errors.
- **Mínim real a `Hot` (`0.37 TB`):** Com que `P1` i `P2` tenen temps límit molt curts (15 s i 35 s), han d'anar a `Hot` sí o sí; fins i tot comprimint al màxim (`5.56×`), ocupen almenys **0.37 TB**. Per sota d'això, el sistema és impossible.
- **Pics puntuals d'alarma:** El model assumeix lectures constants cada mes (una mitjana), però en una fàbrica real si salta una alarma es llegeixen les dades recents molts cops de cop.

---

## 2. El teu guió per a la presentació (Diapositives 8 i 9 — ~2 min 30 s)

### Diapositiva 8 — Contrast Teoria vs. Pràctica i Conclusions *(~1 min 30 s)*
> *"Per tancar el projecte, a la diapositiva 8 resumim les quatre coses que ens vam trobar en passar del paper al codi real:*
> 1. *Primer, pensàvem que comprimir més sempre seria més lent, però en provar els compressors reals vam veure que `LZ4` guanya a `SNAPPY` en tot, i que `ZSTD 11` llegeix més ràpid que `ZSTD 1`. Així que vam descartar els compressors que no valien la pena.*
> 2. *Segon, com que barregem números molt petits (1.2 TB) amb números grans (1.500 segons), el buscador de mínims fallava; ho vam arreglar posant totes les restriccions a la mateixa escala.*
> 3. *Tercer, vam comprovar quin és l'espai mínim real que necessita la capa ràpida (Hot) perquè el sistema funcioni, i és de **0.37 TB**.*
> 4. *I quart, com que arrodonir a ull els números teòrics trencava el temps límit, vam fer servir un model discret que tria `LZ4` o `ZSTD` sense passar-se mai del temps permès.*
>
> *En resum, tot el que es consulta sovint (`P1`–`P4`) va comprimit a `Hot`, el poc que sobra va a `Warm`, i només l'històric `P5` va a `Cold`. En combinar la capa i el compressor adequats, fiquem **4.8 vegades més dades** dins de Hot (5.76 TB en 1.20 TB), estalviem un **35.8%** respecte a fer servir un sol compressor (més de 1.200 € l'any) i tenim un cost real de **193 € al mes**. I si volguéssim baixar encara més la factura, convé ampliar una mica la capa Hot (d'1.2 a 1.4 TB estalvia un **16.5% extra**), i no pas tocar els temps de resposta."*

### Diapositiva 9 — Limitacions i Treball Futur *(~1 min 00 s)*
> *"Finalment, el nostre model té quatre limitacions: assumim que les lectures són constants tot el mes sense pics d'alarma, analitzem un sol mes sense comptar el cost de moure dades d'un mes a l'altre, suposem que sempre s'obre el fitxer sencer, i treballem amb una mostra de 21.47 MB escalada.*
>
> *Com a treball futur, proposem: ampliar el model a diversos mesos seguits per incloure el cost de moure dades quan envelleixen; garantir els temps fins i tot si hi ha pics sobtats d'alarma a la planta; modelar la lectura només de les columnes necessàries; i aplicar un compressor diferent segons el sensor, ja que 6 sensors són sempre constants i 15 varien. Amb això acabem la presentació i passem a explicar el codi."*

---

## 3. El que has de saber del teu codi (2 minuts, Diapositiva 10)

Els teus 4 fitxers són: [`main.py`](../main.py), [`src/__init__.py`](../src/__init__.py), [`src/pgd.py`](../src/pgd.py) i [`tests/test_model_and_kkt.py`](../tests/test_model_and_kkt.py).

> *"La meva part del codi fa tres coses: executar tot el projecte de forma ordenada, programar un algorisme propi d'optimització per comprovar els resultats, i passar tests automàtics:*
>
> 1. **`main.py` i `src/__init__.py` (L'orquestrador):** `main.py` és el fitxer principal des d'on es llança tot per terminal (`python main.py`). Amb el flag `--step` podem executar les 3 etapes seguides o només una (`calibration`, `optimization` o `experiments`), mesurant els temps i guardant les taules i les 8 gràfiques a `results/`. `src/__init__.py` connecta les funcions perquè `main.py` les pugui cridar.
> 2. **`src/pgd.py` (El nostre algorisme propi `AL-PGD`):** A banda d'usar els buscadors ja fets de `scipy`, vam programar el nostre propi buscador de mínims des de zero. Va donant passets baixant el preu mensual i, a cada pas, la funció `project_simplex_rows` corregeix els percentatges de cada grup perquè sempre siguin positius i sumin el 100% entre `Hot`, `Warm` i `Cold`. Encara que necessita més passos, arriba exactament al mateix mínim de **183.41 €/mes**, confirmant que el resultat és fiable.
> 3. **`tests/test_model_and_kkt.py` (Les proves automàtiques):** Són tests que comproven que les fórmules del cost, les derivades, la projecció al 100% i la comprovació de mínim global funcionen sense errors. En total passem **12 tests** en menys de 2 segons i tots donen `OK`."*

### Respostes ràpides per al torn de preguntes
- **Per què vau fer `src/pgd.py` si ja teníeu `scipy`?**  
  Per tenir una comprovació independent programada per nosaltres des de zero i assegurar que tots dos mètodes arribaven exactament al mateix mínim (`183.41 €/mes`).
- **Què fa `project_simplex_rows`?**  
  Assegura que, després de cada pas del gradient, els percentatges de cada partició entre `Hot`, `Warm` i `Cold` segueixin sumant exactament el 100%.
- **El `MILP` el vau programar vosaltres?**  
  Nosaltres vam formular el model discret (les regles per triar un compressor real per a cada partició sense passar-nos d'espai ni de temps) a `src/experiments.py` i el vam resoldre amb `scipy.optimize.milp`.
