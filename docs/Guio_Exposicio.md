# Guió d'Exposició Final del Grup

**Distribució total del temps (15 minuts):**
1. **Presentació oral (10 min):** 2,5 minuts per persona (Diapositives 1–9 de [`Presentacio_Final_v4.pptx`](Presentacio_Final_v4.pptx)).
2. **Explicació del codi Python (2 min):** Diapositiva 10 (demo ràpida de l'estructura i tests).
3. **Torn de preguntes (3 min):** Respostes breus preparades al final d'aquest document.

---

## PART 1 · Persona 1 — Context, Model Matemàtic i Calibratge Empíric (**2 min 30 s**)

### Diapositiva 1 — Portada *(15 s)*
> *"Bon dia. En aquest projecte hem optimitzat l'emmagatzematge i la recuperació de dades d'un Cloud Data Lake IIoT amb Apache Parquet. Hem dividit l'exposició en les quatre parts del projecte: començaré jo explicant el context, el model i el calibratge de dades; després passarem a la resolució numèrica i KKT, als experiments i sensibilitat, i tancarem amb les conclusions i el codi."*

### Diapositiva 2 — Context Industrial i Model Matemàtic *(1 min 10 s)*
> *"El nostre cas d'ús simula una flota de 5.000 turbines industrials que generen 10 TB mensuals de telemetria, repartits en 5 particions per antiguitat (de temps real P1 fins a arxiu històric P5) i 3 capes al núvol: Hot (NVMe, molt ràpida però limitada a 1.2 TB), Warm (2.5 TB) i Cold (Glacier, 10 TB, molt barata en disc però cara i lenta en lectura).*
> *El model decideix dues variables per a cada parell partició-capa: la fracció de dades $x_{ij}$ i el factor de compressió $r_{ij}$. La funció objectiu minimitza el cost mensual d'emmagatzematge físic més el cost de lectura i descompressió en CPU, subjecte a cobertura total, capacitat $S_j$ i límits de temps SLA $T_i$. Com podeu veure, si fixem $r$ el problema en $x$ és lineal, i si fixem $x$ és convex en $r$, però conjuntament és **biconvex**, fet que pot generar mínims locals i ens obliga a usar multi-start i un certificat dual."*

### Diapositiva 3 — Dades NASA CMAPSS i Calibratge Empíric *(1 min 05 s)*
> *"Per tenir dades realistes, vam partir del dataset NASA CMAPSS (`FD001`), que té 21 sensors. A la figura de l'esquerra veiem que 6 sensors són constants —que en Parquet gairebé no ocupen espai— i 15 varien amb el desgast del motor. Vam escalar aquest patró a 10 TB/mes (uns 3.71 Hz per turbina) i vam generar una mostra de 21.47 MB amb un 5% de soroll gaussià per evitar deduplicacions trivials.*
> *Després vam provar 22 configuracions de compressió amb `pyarrow` (`NONE`, `LZ4`, `SNAPPY` i `ZSTD` 1–19). Vam descobrir que `LZ4` supera `SNAPPY` tant en ràtio com en lectura, i que `ZSTD_11` descomprimeix més ràpid que `ZSTD_1`. Per això vam filtrar la **frontera de Pareto** abans d'ajustar $\alpha$ i $\beta$ amb `curve_fit`, aconseguint $\beta = 0.0923$ amb un $R^2 = 0.998$ i $r_{\max} = 5.5648$. Passo la paraula al meu company."*

---

## PART 2 · Persona 2 — Resolució Numèrica, Òptim Global i KKT (**2 min 30 s**)

### Diapositiva 4 — Resolució Numèrica: Multi-Start i `AL-PGD` *(1 min 15 s)*
> *"Un cop calibrats $\alpha$ i $\beta$, vam implementar el model a `scipy.optimize`. Al principi `SLSQP` ens donava errors de cerca lineal perquè les restriccions anaven des d'1.2 TB fins a 1.500 segons. Ho vam resoldre adimensionalitzant les restriccions (dividint capacitat per $S_j$, latència per $T_i$ i el cost per 100) i programant els Jacobians analítics exactes.*
> *Per comprovar la biconvexitat, vam llançar 10 arrencades multi-start comparant `SLSQP`, `trust-constr` i un algorisme propi de primer ordre (`AL-PGD` amb projecció al símplex). Com es veu a la gràfica, `SLSQP` és molt ràpid (10 ms), però en 2 de 10 arrencades cau en un mínim local de 184.59 €/mes. En canvi, `trust-constr` troba l'òptim global de 183.41 €/mes en les 10 execucions, resultat que també confirma `AL-PGD`."*

### Diapositiva 5 — Òptim Global, KKT i Preus Ombra *(1 min 15 s)*
> *"L'òptim global té un cost de **183.41 €/mes** (37 € de disc i 146 € de lectures). A la figura veiem com la capa Hot queda saturada al 100%, però gràcies a la compressió (mitjana de 4.80×) hi encabim 5.76 TB bruts de P1 a P4; el petit sobrant de P4 va a Warm i tot l'històric P5 va a Cold.*
> *Vam verificar les quatre condicions KKT amb residus inferiors a $7 \times 10^{-7}$ i vam avaluar la funció dual Lagrangiana, obtenint una bretxa de dualitat de **$5.78 \times 10^{-7}\text{ €}$**, que certifica matemàticament l'optimalitat global. Finalment, els preus ombra —validats per diferències finites— mostren que el coll d'ampolla és la capacitat Hot ($\lambda_1^* = 205.31\text{ €/TB·mes}$) i no els SLAs ($\mu_2^* = 0.116\text{ €/s·mes}$ a P2). Li passo el torn a la Persona 3."*

---

## PART 3 · Persona 3 — *Baselines*, Refinament `MILP` i Sensibilitat (**2 min 30 s**)

### Diapositiva 6 — Comparativa amb *Baselines* i Refinament Discret `MILP` *(1 min 15 s)*
> *"Per quantificar l'estalvi real, vam comparar el nostre òptim amb 8 estratègies fixes. A la gràfica de l'esquerra veiem que sense compressió ($r=1$) cap solució és factible, i que enviar-ho tot a Cold dispara la factura a 2.748 €/mes per les tarifes de lectura. Respecte a la millor política factible amb un sol còdec (`LP + LZ4`, 285.62 €/mes), el nostre model estalvia un **35.79%** (més de 1.226 €/any).*
> *A la dreta veiem el pas a còdecs reals de Parquet: si arrodonim directament $r_{2,1}^*$ a `ZSTD_2`, P2 viola el seu SLA en +5.35 segons. Ho vam resoldre amb un **MILP**. Sobre tots els 22 còdecs baixa a 189.50 € al model, però puja a 228.62 € empírics perquè tria còdecs dominats com `ZSTD_1`. En restringir el MILP als 5 còdecs Pareto-estrictes, model i realitat s'alineen a **193.04 €/mes** amb zero violacions d'SLA."*

### Diapositiva 7 — Anàlisi de Sensibilitat: Capacitat $S_1$ i SLAs *(1 min 15 s)*
> *"També vam fer escombrats paramètrics sobre la capacitat Hot ($S_1$) i els límits SLA. Per bisecció vam trobar que per sota de $S_{1,\min} = 0.373\text{ TB}$ el sistema és infactible. Al voltant del punt base (1.20 TB), el cost baixa amb el pendent exacte de $-\lambda_1^* = -205.31\text{ €/TB·mes}$: ampliar Hot a **1.40 TB** buida completament Warm i redueix la factura un **-16.48%** (fins a 153.18 €/mes).*
> *En canvi, als gràfics de la dreta veiem una forta asimetria en els SLAs: relaxar-los només estalvia 0.06 €/mes, mentre que endurir-los cap al 70% activa tres particions alhora i puja el cost un +20.3%, just abans del límit físic del 67% marcat per P1. Passo la paraula a la Persona 4."*

---

## PART 4 · Persona 4 — Contrast Teoria-Pràctica, Conclusions i Treball Futur (**2 min 30 s**)

### Diapositiva 8 — Contrast Teoria vs. Pràctica i Conclusions *(1 min 30 s)*
> *"En tancar el projecte i comparar la teoria de mitja curs amb els resultats en Python, vam haver d'aplicar quatre ajustos importants: filtrar la frontera de Pareto abans de `curve_fit` (perquè `LZ4` domina `SNAPPY` i `ZSTD_11` llegeix més ràpid que `ZSTD_1`), adimensionalitzar les restriccions perquè `SLSQP` convergís, trobar per bisecció el llindar acoblat $S_{1,\min} = 0.373\text{ TB}$ i substituir l'arrodoniment simple pel MILP Pareto-estricte.*
> *Com a conclusions principals: la compressió multiplica per **4.80×** la capacitat efectiva de Hot, estalviem un **35.79%** respecte a la millor política d'un sol còdec, l'òptim global queda certificat per la bretxa dual, tenim un desplegament discret segur a **193.04 €/mes**, i els preus ombra ens indiquen clarament que convé ampliar lleugerament la capa Hot abans que tocar els SLAs."*

### Diapositiva 9 — Limitacions i Treball Futur *(1 min 00 s)*
> *"Finalment, assumim quatre limitacions: el model és estàtic d'un sol mes, usa una freqüència de lectura constant, suposa lectura completa de partició i s'ha calibrat sobre una mostra escalada amb soroll.*
> *Com a treball futur, proposem estendre el model a un horitzó multiperíode amb costos de migració entre capes, incorporar pics de consulta estocàstics mitjançant restriccions probabilístiques d'SLA, modelar el column pruning de Parquet i aplicar compressió diferenciada per columna aprofitant que 6 dels 21 sensors són constants. Amb això acabem la presentació i passem a explicar breument el codi."*

---

## BLOC DE CODI (2 minuts) — Diapositiva 10 *(Persona 4 o repartit)*

> *"El repositori `iiot-datalake-tiering-optimizer` està organitzat de manera modular i s'executa des de `main.py` amb tres etapes (`calibration`, `optimization` i `experiments`).*
> *1. `config_params.py` i `.json` centralitzen tots els paràmetres calibrats de `src/calibration.py` (`pyarrow` + `curve_fit`).*
> *2. `src/model.py` encapsula el problema dins la classe `DataLakeOptimizationModel`, on fem l'adimensionalització i retornem el gradient i els Jacobians analítics exactes.*
> *3. `src/solvers.py`, `kkt.py` i `pgd.py` executen els 10 multi-starts, comproven estacionarietat i complementarietat, calculen la bretxa dual i comparen amb `AL-PGD`.*
> *4. `src/experiments.py` genera els 8 baselines, resol el MILP discret amb `scipy.optimize.milp` i fa els escombrats de sensibilitat.*
> *5. Tota la lògica està coberta per **12 tests unitaris** a `tests/` (`unittest`), que comproven des dels gradients per diferències finites fins al certificat dual i el MILP, i passen tots en 1,7 segons."*

---

## TORN DE PREGUNTES (3 minuts) — Respostes ràpides de suport

- **Per què `trust-constr` sempre troba l'òptim global i `SLSQP` falla 2 de 10 cops?**  
  Perquè el problema és biconvex i té un mínim local a 184.59 €/mes. `trust-constr` usa mètode de punt interior amb regió de confiança i passos més conservadors, mentre que `SLSQP` fa passes SQP més agressives segons el punt inicial.
- **Per què `AL-PGD` triga més iteracions?**  
  Només usa informació de primer ordre (gradient) sense aproximar la curvatura (Hessiana BFGS), tot i que arriba exactament al mateix òptim global (`183.41 €`).
- **Com s'interpreta pràcticament $\lambda_1^* = 205.31\text{ €/TB·mes}$?**  
  Com que la tarifa d'ús $c_1^{\text{stor}} = 23\text{ €/TB·mes}$ ja està inclosa a l'objectiu, ampliar `Hot` de 1.20 a 1.40 TB estalvia 30.23 €/mes bruts; per tant, surt a compte sempre que qualsevol cost fix de reserva addicional sigui inferior a 151.15 €/TB·mes.
- **Per què el `MILP` amb 22 còdecs empitjora en mesura real (`228.62 €`)?**  
  Perquè la paràbola calibrada de CPU subestima el cost real de còdecs dominats com `ZSTD_1` i `SNAPPY`; en filtrar-los i deixar només els 5 còdecs Pareto-estrictes, el model i les mesures reals de `pyarrow` coincideixen (`193.04 €/mes` i 0 violacions d'SLA).
