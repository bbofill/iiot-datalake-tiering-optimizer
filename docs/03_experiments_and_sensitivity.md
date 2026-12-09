# Experimentació, anàlisi de sensibilitat i discussió

Aquest document recull la comparació de la solució òptima contra escenaris base (*baselines*), el refinament discret sobre còdecs reals d'Apache Parquet, les corbes de sensibilitat paramètrica i la discussió entre el model teòric i la implementació pràctica ([`src/experiments.py`](../src/experiments.py) i [`src/run_experiments.py`](../src/run_experiments.py)).

## 1. Avaluació d'escenaris base (*baselines*) i estalvi econòmic

Per mesurar l'estalvi del model biconvex ($C^* = 183.41\text{ €/mes}$ per als $10.0\text{ TB/mes}$ de les $5\,000$ turbines), s'han avaluat vuit estratègies no optimitzades o amb un sol còdec fix ([`results/baselines_comparison.csv`](../results/baselines_comparison.csv)), comprovant tant el desglossament de la factura mensual com el compliment de les capacitats físiques ($S_j$) i dels temps màxims de resposta SLA ($T_i$).

### 1.1 Comparativa quantitativa amb els escenaris base

| Escenari / Estratègia | Emm. (€/mes) | Accés + CPU (€/mes) | Cost total (€/mes) | Estalvi de $C^*$ (%) | Factible? | Incompliments operatius (Capacitat / SLA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B1` · 100% Hot sense comprimir (`NONE`, $r=1$)** | `230.00` | `45.20` | `275.20` | **`-33.35%`** (`-91.79 €`) | **No** | Supera la capacitat Hot `T1` en **`+8.80 TB`** ($10.0 > 1.2\text{ TB}$) |
| **`B2` · 100% Hot compressió màx. (`ZSTD_19`)** | `41.33` | `202.11` | `243.44` | **`-24.66%`** (`-60.03 €`) | **No** | Supera `T1` (`+0.60 TB`) i viola SLA `P1` (`+14.3 s`) i `P2` (`+23.5 s`) |
| **`B3` · 100% Warm sense comprimir (`NONE`, $r=1$)** | `125.00` | `904.00` | `1,029.00` | **`-82.18%`** (`-845.59 €`) | **No** | Supera `T2` (`+7.50 TB`) i viola SLA `P1` (`+10.5 s`) i `P2` (`+15.5 s`) |
| **`B4` · 100% Cold sense comprimir (`NONE`, $r=1$)** | `36.00` | `2,712.00` | `2,748.00` | **`-93.33%`** (`-2,564.59 €`) | **No** | Viola 4 dels 5 SLAs: `P1` (`+90 s`), `P2` (`+170 s`), `P3` (`+205 s`), `P4` (`+355 s`) |
| **`B5` · 100% Cold compressió màx. (`ZSTD_19`)** | `6.47` | `12,126.74` | `12,133.21` | **`-98.49%`** (`-11,949.80 €`) | **No** | Viola els 5 SLAs (lectura `P4` en `1,759 s > 250 s`; `P5` en `2,344 s > 1,500 s`) |
| **`B6` · *Tiering* estàtic per edat sense comprimir** | `81.53` | `611.50` | `693.03` | **`-73.54%`** (`-509.62 €`) | **No** | Respecta $S_j$, però el desbordament de `P4` a Cold viola SLA `P4` (`+248.9 s`) |
| **`B7a` · *Tiering* LP amb còdec únic `SNAPPY`** | `51.63` | `245.31` | `296.94` | **`-38.23%`** (`-113.53 €`) | **Sí** | Compleix totes les restriccions ($S_j$ i $T_i$) |
| **`B7b` · *Tiering* LP amb còdec únic `LZ4`** | `44.88` | `240.74` | `285.62` | **`-35.79%`** (`-102.21 €`) | **Sí** | Millor política factible amb un únic còdec (compleix $S_j$ i $T_i$) |
| **`OPT-Disc` · Òptim discret SLA-Safe (MILP)** | `40.98` | `148.53` | **`189.50`** | *(+3.32% vs. $C^*$)* | **Sí** | Compleix capacitats i SLAs amb còdecs Parquet reals |
| **`OPT-Cont` · Òptim global continu ($C^*$)** | **`37.04`** | **`146.36`** | **`183.41`** | *Referència* | **Sí** | Òptim global certificat ($\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$) |

![Comparativa de factura mensual i compliment de restriccions entre l'òptim i els escenaris base](../results/figures/fig5_baselines_monthly_bill.png)

### 1.2 Lectura econòmica i operativa dels escenaris base

1. Sense compressió (`NONE`, $r = 1$) no existeix cap assignació factible, ni tan sols optimitzant lliurement $x_{ij}$ per Programació Lineal (`HiGHS Status: Infeasible`). Amb $10.0\text{ TB}$ físics sense reduir, les capes `Hot` ($1.2\text{ TB}$) i `Warm` ($2.5\text{ TB}$) només poden absorbir $3.7\text{ TB}$; com a mínim $2.3\text{ TB}$ de les particions `P1` a `P4` han de passar a `Cold` (`Glacier`), on l'amplada de banda baixa ($B_3 = 0.005\text{ TB/s}$) fa incomplir l'SLA de `P4` ($498.95\text{ s} > 250\text{ s}$).
2. Enviar totes les dades a `Cold` rebaixa el cost de disc a $36.00\text{ €/mes}$ (o $6.47\text{ €/mes}$ amb `ZSTD_19`), però la tarifa de recuperació ($c_3^{\text{acc}} = 30.0\text{ €/TB}$) aplicada a les particions consultades sovint enfila la factura fins a **$2\,748.00\text{ €/mes}$** ($15$ vegades més car que $C^*$) o **$12\,133.21\text{ €/mes}$** amb compressió màxima, incomplint a més els SLAs operatius.
3. Si es resol un problema de Programació Lineal per a cadascun dels 22 còdecs aplicat de manera uniforme a tot el Data Lake, només `LZ4` ($r = 2.708$) i `SNAPPY` ($r = 2.381$) resulten factibles (els còdecs amb $r \ge 3.36$ superen el temps màxim de `P1` o `P2`). Respecte a la millor arquitectura factible d'un sol còdec (`Tiering LP + LZ4`, $285.62\text{ €/mes}$), escollir conjuntament capa i compressió per partició ($C^* = 183.41\text{ €/mes}$) estalvia un **35,79% ($102.21\text{ €/mes}$, o $1\,226.57\text{ €/any}$)**. Respecte a un escenari hipotètic `100% Hot` sense límit de capacitat ($275.20\text{ €/mes}$), l'estalvi és del **33,35%** utilitzant $8.3$ vegades menys espai NVMe ($1.20\text{ TB}$ en lloc de $10.00\text{ TB}$).

## 2. Distribució per capa i refinament discret sobre Apache Parquet

A la solució òptima contínua $(x^*, r^*)$, la compressió permet aprofitar molt més la quota limitada de la capa ràpida:
- **T1 (`Hot`, $S_1 = 1.20\text{ TB}$)**: allotja el 100% de `P1`, `P2` i `P3` i el 92,07% de `P4`. Són **$5.762\text{ TB}$ bruts** (el 57,6% del volum mensual) reduïts a exactament **$1.200\text{ TB}$ físics** (factor mitjà $4.80\times$), amb un nivell de compressió que creix a mesura que l'SLA és més folgat ($r_{1,1}^* = 3.21$, $r_{2,1}^* = 3.85$, $r_{3,1}^* = 5.21$ i $r_{4,1}^* = 5.56$).
- **T2 (`Warm`, $S_2 = 2.50\text{ TB}$)**: rep els **$0.238\text{ TB}$ bruts** restants de `P4` (7,93%) amb una compressió baixa ($r_{4,2}^* = 1.45$, és a dir, $0.164\text{ TB}$ físics i 6,57% d'ocupació), ja que a `Warm` hi sobra espai ($\lambda_2^* = 0$) i el sobrecost de lectura ($10.0\text{ €/TB}$) pesa més que l'estalvi de disc ($12.5\text{ €/TB·mes}$).
- **T3 (`Cold`, $S_3 = 10.00\text{ TB}$)**: guarda el 100% de l'històric `P5` (**$4.000\text{ TB}$ bruts** comprimits a **$2.053\text{ TB}$ físics** amb $r_{5,3}^* = 1.95$, 20,53% d'ús), atès que només es llegeix $f_5 = 0.1\text{ vegades/mes}$.

### 2.1 Refinament enter mixt (`MILP SLA-Safe`) per a la selecció de còdecs

En revisar la projecció discreta per arrodoniment al còdec més proper (`cp.project_r_to_codec`), apareix un problema operatiu en les particions amb SLA ajustat:
- A `P2`, on l'SLA està saturat al 100% a la solució contínua ($35.000\text{ s} / 35.0\text{ s}$ amb $r_{2,1}^* = 3.8455$), el còdec més proper en distància és `ZSTD_2` ($r = 4.3158 > r_{2,1}^*$). Aquest increment de compressió apuja el temps de lectura a **$40.351\text{ s}$** i incompleix l'SLA en **$+5.351\text{ s}$** (també s'hi produeix un excés lleu de $+0.17\text{ s}$ a `P1` en passar de $3.2128$ a `ZSTD_1` amb $3.3625$).
- Si simplement s'arrodonís `P2` cap avall (`ZSTD_1`, $r = 3.3625$) mantenint fix $x^*$, l'ocupació física de `Hot` pujaria a $1.249\text{ TB}$ i superaria el límit $S_1 = 1.20\text{ TB}$.

Per resoldre conjuntament l'elecció discreta de còdec i el límit de capacitat, s'ha implementat a `solve_discrete_parquet_milp` ([`src/experiments.py`](../src/experiments.py)) un problema de **Programació Lineal Entera Mixta (`MILP` amb `scipy.optimize.milp`)** que tria un còdec real del catàleg per a cada parell $(i, j)$ i reajusta les fraccions $x_{ij}$ complint totes les restriccions ([`results/discrete_refinement.json`](../results/discrete_refinement.json)):

| Mètode de projecció a Apache Parquet | P1 (`T1`) | P2 (`T1`) | P3 (`T1`) | P4 (`T1` / `T2`) | P5 (`T3`) | Cost model (€/mes) | Cost empíric `pyarrow` (€/mes) | Màx. violació SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Continu teòric ($C^*$)** | `r=3.21` | `r=3.85` | `r=5.21` | `92.1% r=5.56` / `7.9% r=1.45` | `r=1.95` | **`183.41`** | - | `0.000 s` (Compleix) |
| **Arrodoniment directe** | `ZSTD_1` | `ZSTD_2` | `ZSTD_13` | `92.1% ZSTD_19` / `7.9% NONE` | `SNAPPY` | `192.83` | `238.97` | **`+5.351 s` (Infactible)** |
| **Refinament `MILP SLA-Safe` (22 còdecs)** | `LZ4` | `ZSTD_1` | `ZSTD_16` | `80.5% ZSTD_19` / `19.5% NONE` | `SNAPPY` | **`189.50`** | `228.62` | **`0.000 s` (Compleix)** |
| **Refinament `MILP Pareto-Estricte` (5 còdecs)** | `LZ4` | `LZ4` | `ZSTD_11` | `66.6% ZSTD_19` / `33.4% NONE` | `LZ4` | `201.59` | **`193.04`** | **`0.000 s` (Compleix)** |

Sota la funció quadràtica del model, `MILP SLA-Safe` elimina la violació d'SLA i rebaixa el cost respecte a l'arrodoniment simple ($189.50\text{ €/mes}$ davant $192.83\text{ €/mes}$, un $+3.32\%$ sobre $C^*$), movent un 11,6% addicional de `P4` cap a `Warm` per compensar la compressió més baixa de `P1` (`LZ4`) i `P2` (`ZSTD_1`). Tot i així, quan aquesta solució de 22 còdecs s'avalua directament amb els factors reals de `pyarrow` ([`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv)), la factura puja a $228.62\text{ €/mes}$ (i l'SLA empíric de `P2` s'excedeix perquè `ZSTD_1` té un factor de lectura real de $3.57$, molt superior a l'estimat per la paràbola calibrada només sobre punts Pareto). Restringir el `MILP` als **5 còdecs Pareto-estrictes** (`NONE`, `LZ4`, `ZSTD_11`, `ZSTD_18`, `ZSTD_19`) evita aquesta limitació de l'aproximació quadràtica, descarta els còdecs dominats com `ZSTD_1` i `SNAPPY` i redueix el cost empíric real a **$193.04\text{ €/mes}$**, mantenint $0.000\text{ s}$ de violació d'SLA tant en el model com en les mesures directes.

![Distribució de dades per capa i refinament discret en Apache Parquet](../results/figures/fig6_tier_distribution_discrete_refinement.png)

## 3. Anàlisi de sensibilitat paramètrica: capacitat $S_1$ i límits SLA $T_i$

Mitjançant `solve_datalake_optimization` s'han executat escombrats paramètrics variant la capacitat de la capa ràpida $S_1$ i els límits de temps $T_i$.

### 3.1 Sensibilitat respecte a la capacitat de la capa ràpida $S_1$ (`Hot`)

L'escombrat sobre $S_1 \in [0.30, 3.50]\text{ TB}$ ([`results/sensitivity_s1.csv`](../results/sensitivity_s1.csv)) mostra cinc règims segons quines restriccions s'activen en cada tram:

| Règim d'infraestructura ($S_1$) | Punts mostrejats al CSV (TB) | Cost $C^*(S_1)$ al CSV (€/mes) | Preus ombra actius ($\lambda_j^*, \mu_i^*$) | Comportament físic del Data Lake |
| :--- | :---: | :---: | :---: | :--- |
| **R0 · Infactibilitat física** | `0.30`, `0.35` ($S_1 < 0.3731$) | *Infactible* | - | `P1` i `P2` no caben a `Hot+Warm` complint alhora $T_1=15\text{ s}$ i $T_2=35\text{ s}$. |
| **R1 · Saturació de `Hot` i SLAs crítics** | `0.38` $\to$ `0.55` (i transició a `0.60`) | `520.30` $\to$ `363.80` (`335.48` a `0.60`) | $\lambda_1^* \in [557.87, 3293.76]$, $\lambda_2^* > 0$ fins a `0.55`, $\mu_1^*, \mu_2^* > 0$ | `Hot` i `Warm` plenes fins a $0.55\text{ TB}$ (`Warm` allibera marge a `0.60 TB`); `P1` i `P2` desborden a `Warm` al límit del seu SLA. |
| **R2 · Tram lineal de desbordament de `P4`** | `0.80` $\to$ `1.20` (entrada a `0.70`: `286.07 €`; fi a $1.2427$) | `265.53` $\to$ `183.41` | **$\lambda_1^* = 205.31\text{ €/TB·mes}$ (constant)**, $\mu_2^* = 0.1159$ | Inclou el disseny base ($S_1=1.20$). Cada $+0.1\text{ TB}$ a `Hot` recupera $0.5565\text{ TB}$ bruts de `P4` des de `Warm` i redueix $C^*$ en $-20.53\text{ €/mes}$. |
| **R3 · Descompressió interna a `Hot`** | `1.30` $\to$ `2.00` (analític $[1.2427, 2.0442]$) | `164.77` $\to$ `131.74` | $\lambda_1^*$ baixa de `147.60` a `7.54`, **$\mu_i^* = 0$** | `Warm` ja queda buida ($0\text{ TB}$ des de $S_1 = 1.2427\text{ TB}$); ampliar $S_1$ redueix la compressió dins `Hot` i desactiva l'SLA de `P2`. |
| **R4 · Entrada de `P5` i marge lliure** | `2.25` $\to$ `3.50` ($\lambda_1^* = 0$ des de $2.8816$) | `130.38` $\to$ **`127.40`** | $\lambda_1^* = 5.23$ (`2.25` a `2.75`); **$\lambda_1^* = 0$** (`3.00`, `3.50`) | `Hot` absorbeix també `P5` des de `Cold`; a partir de **$S_1 \ge 2.8816\text{ TB}$** sobra capacitat física a `Hot` i el cost s'estabilitza en $127.40\text{ €/mes}$. |

Des del punt de vista de dimensionament, el valor nominal ($S_1 = 1.20\text{ TB}$) es troba a prop del final del tram lineal ($\lambda_1^* = 205.31\text{ €/TB·mes}$, que s'estén fins a $1.2427\text{ TB}$). Ampliar **$+0.20\text{ TB}$ la quota `Hot` (fins a $S_1 = 1.40\text{ TB}$)** fa baixar l'objectiu $C^*(S_1)$ de $183.41\text{ €}$ a **$153.18\text{ €/mes}$ ($-30.23\text{ €/mes}$, un -16,48%)**, buida completament `Warm` i deixa inactiu l'SLA de `P2`. Cal tenir present que la funció objectiu $C(x, r)$ ja cobra la tarifa d'ús $c_1^{\text{stor}} = 23.0\text{ €/TB·mes}$ per cada TB ocupat a `Hot`, però tracta $S_1$ com una quota sense cost fix de reserva; per tant, si ampliar la capacitat exigís contractar maquinari o reserva dedicada amb un sobrecost fix addicional, l'ampliació de $1.20$ a $1.40\text{ TB}$ resultarà rendible sempre que aquest sobrecost fix sigui inferior a $151.15\text{ €/TB·mes}$ ($30.23\text{ €} / 0.20\text{ TB}$). Més enllà de $S_1 = 1.80\text{ TB}$, el retorn marginal cau per sota de $21.35\text{ €/TB·mes}$.

![Sensibilitat paramètrica respecte a la capacitat de la capa ràpida S1](../results/figures/fig7_sensitivity_s1_capacity.png)

### 3.2 Sensibilitat respecte als límits SLA ($T_2$ i factor global $\tau$)

S'han fet dos escombrats sobre els temps màxims de lectura ([`results/sensitivity_t2.csv`](../results/sensitivity_t2.csv) i [`results/sensitivity_sla_global.csv`](../results/sensitivity_sla_global.csv)): variant individualment $T_2$ (partició `P2`, nominal $35.0\text{ s}$) i escalant tots els SLAs alhora segons $T_i(\tau) = \tau \, T_{i,\text{base}}$.

- **Relaxació dels SLAs ($\tau > 1.00$ o $T_2 > 35.0\text{ s}$)**: analíticament, la restricció de latència de `P2` deixa d'estar activa a partir de $T_2 \ge 36.021\text{ s}$ ($\tau \ge 1.0292$), quan $r_{2,1}^*$ arriba al seu equilibri purament econòmic ($3.9410$). Als primers punts mostrejats per sobre d'aquest llindar (`T_2 = 36.5 s` a [`sensitivity_t2.csv`](../results/sensitivity_t2.csv) i `tau = 1.05` a [`sensitivity_sla_global.csv`](../results/sensitivity_sla_global.csv)), $\mu_2^*$ passa a `0.0000` i el cost baixa només **$0.058\text{ €/mes}$** ($183.4087 \to 183.3509\text{ €/mes}$). Duplicar tots els temps màxims ($\tau = 2.00$) dóna exactament el mateix valor ($183.3509\text{ €/mes}$), fet que mostra que al punt base la factura està condicionada per la quota $S_1$ i no pels SLAs.
- **Enduriment dels SLAs ($\tau < 1.00$ o $T_2 \to 20.05\text{ s}$)**: reduir el marge de temps fa créixer ràpidament el cost i els preus ombra. Amb $\tau = 0.80$ ($T_1 = 12\text{ s}$, $T_2 = 28\text{ s}$) s'activa també l'SLA de `P1` ($\mu_1^* = 4.36\text{ €/s·mes}$, $\mu_2^* = 1.80\text{ €/s·mes}$) i el cost puja a $192.85\text{ €/mes}$. Amb $\tau = 0.70$ ($T_1 = 10.5\text{ s}$) s'activen tres particions alhora ($\mu_1^* = 28.00$, $\mu_2^* = 4.76$, $\mu_3^* = 0.17\text{ €/s·mes}$) i el cost arriba a **$220.64\text{ €/mes}$ (+20,3%)**, just abans del límit físic d'inviabilitat **$\tau_{\min} = 10.05 / 15.0 = 0.670$ (67,0%)** fixat per `P1`. De manera anàloga, en acostar $T_2$ al mínim físic sense compressió a `Hot` ($20.05\text{ s}$), $\mu_2^*$ puja fins a $703.46\text{ €/s·mes}$ a $T_2 = 20.1\text{ s}$ ($C^* = 328.33\text{ €/mes}$) perquè `P2` ha de reduir la compressió a $r_{2,1}^* = 1.165$, ocupant gairebé tota la capa `Hot` i desplaçant `P4` cap a `Warm`.
- **Superfície conjunta $C^*(S_1, \tau)$** ([`results/sensitivity_joint_grid.csv`](../results/sensitivity_joint_grid.csv)): la malla bidimensional mostra que per a $S_1 \ge 1.50\text{ TB}$ el cost gairebé no varia amb els SLAs entre $\tau = 80\%$ i $\tau = 160\%$ ($145.98\text{ €/mes}$), mentre que amb poca capacitat `Hot` ($S_1 \le 0.60\text{ TB}$) endurir els temps al 70% fa el sistema infactible.

![Sensibilitat dels SLAs i superfície conjunta FinOps](../results/figures/fig8_sensitivity_sla_finops.png)

## 4. Contrast entre teoria i pràctica i refinaments aplicats

Comparant l'anàlisi teòrica de la memòria de mitja curs (Seccions 5 a 8) amb els resultats numèrics i empírics obtinguts en Python, es poden destacar tant les propietats confirmades com els ajustos que ha calgut introduir al codi.

### 4.1 Propietats teòriques verificades

1. **Biconvexitat i presència de mínims locals (Secció 5)**: els productes acoblats $x_{ij}/r_{ij}$ i $x_{ij}(r_{ij}-1)^2$ fan que la matriu Hessiana conjunta no sigui semidefinida positiva. Tant `SLSQP` (2 de 10 arrencades en un mínim local de $184.59\text{ €/mes}$) com `AL-PGD` (6 de 10 arrencades en mínims locals de fins a $192.01\text{ €/mes}$) ho han posat de manifest, justificant l'estratègia *multi-start* i la certificació posterior mitjançant la cota dual Lagrangiana.
2. **Equilibri marginal i preus ombra (Seccions 6 i 7)**: l'Equació (10) es compleix amb residus inferiors a $1.4 \times 10^{-6}$ en tots els parells interiors actius, i el pendent de la corba $C^*(S_1)$ entre els punts mostrejats `0.80` i `1.20 TB` (tram lineal fins a $1.2427\text{ TB}$) coincideix amb $-\lambda_1^* = -205.31\text{ €/TB·mes}$ (Figura 7A).

### 4.2 Discrepàncies pràctiques i refinaments introduïts

En passar de les equacions contínues a fitxers Parquet reals amb `pyarrow` i *solvers* numèrics han aparegut quatre diferències pràctiques que s'han corregit al projecte:

| Aspecte analitzat | Hipòtesi inicial (Mitja curs) | Comportament observat a la pràctica | Refinament aplicat al codi |
| :--- | :--- | :--- | :--- |
| **1. Monotonia dels còdecs Parquet** | S'assumia que augmentar la ràtio $r$ sempre incrementa de manera monòtona la CPU i el temps de lectura. | A `pyarrow`, `LZ4` domina `SNAPPY` i `ZSTD_11` descomprimeix més ràpid ($10.7\text{ ms}$) que `ZSTD_1` ($14.0\text{ ms}$); l'ajust sobre els 22 còdecs donava $R_\beta^2 = 0.069$. | Filtratge previ de la **frontera de Pareto** a [`src/calibration.py`](../src/calibration.py) abans d'executar `curve_fit`, obtenint $R_\beta^2 = 0.9976$ sobre els còdecs no dominats. |
| **2. Escalat numèric dels *solvers*** | Les restriccions en unitats físiques (1) a (5) es poden passar directament a `SLSQP`. | La diferència d'escala entre $S_1 = 1.2$ i $T_5 = 1\,500$ causava errors de cerca lineal (`Positive directional derivative`) a `SLSQP`. | **Adimensionalització** de restriccions ($g_j^{\text{cap}}/S_j$, $g_i^{\text{lat}}/T_i$, $C/100$) i Jacobians analítics exactes a [`src/model.py`](../src/model.py), assolint `10/10` convergències. |
| **3. Condicions de viabilitat** | La Secció 8.1 comprovava $\sum S_j \ge \sum D_i/r_{\max}$ ($13.70 \ge 1.80\text{ TB}$) i $T_i \ge L_1 + D_i/B_1$. | Són condicions **necessàries però no suficients**: per a $S_1 \in [0, 0.373)\text{ TB}$ totes dues es compleixen, però el sistema és infactible per l'acoblament entre $S_1$ i els SLAs de `P1` i `P2`. | Cerca per **bisecció del llindar acoblat** (`find_exact_s1_feasibility_threshold` a [`src/experiments.py`](../src/experiments.py)), que situa el mínim real en $S_{1,\min} = 0.3731\text{ TB}$. |
| **4. Pas de $r_{ij}^*$ continu a còdec discret** | La Secció 8.2 plantejava arrodonir cada $r_{ij}^*$ al còdec més proper $\arg\min \lvert r_k - r_{ij}^* \rvert$. | Quan un SLA és actiu ($\mu_2^* > 0$), arrodonir cap amunt (`3.85` $\to$ `ZSTD_2` `4.32`) viola l'SLA en $+5.35\text{ s}$, i arrodonir cap avall amb $x^*$ fix supera $S_1$. | Model enter mixt **`MILP SLA-Safe` i `MILP Pareto-Estricte`** (`solve_discrete_parquet_milp` a [`src/experiments.py`](../src/experiments.py)), amb $0.0\text{ s}$ de violació i un cost discret de $189.50\text{ €/mes}$ ($193.04\text{ €/mes}$ empírics). |

## 5. Fitxers de resultats i figures generades

L'execució de `python3 main.py --step experiments` genera les taules i gràfiques d'aquest bloc dins [`results/`](../results/):

- Figures (`300 DPI`) a [`results/figures/`](../results/figures/):
  - [`fig5_baselines_monthly_bill.png`](../results/figures/fig5_baselines_monthly_bill.png): desglossament de factura mensual i mapa de compliment de capacitat i SLA.
  - [`fig6_tier_distribution_discrete_refinement.png`](../results/figures/fig6_tier_distribution_discrete_refinement.png): volum brut i físic comprimit per capa i comparació del refinament `MILP`.
  - [`fig7_sensitivity_s1_capacity.png`](../results/figures/fig7_sensitivity_s1_capacity.png): corba $C^*(S_1)$, tangent KKT $-\lambda_1^*$ i transició de règims per capa.
  - [`fig8_sensitivity_sla_finops.png`](../results/figures/fig8_sensitivity_sla_finops.png): sensibilitat de $T_2$, cascada de multiplicadors $\mu_i^*(\tau)$ i malla conjunta $C^*(S_1, \tau)$.
- Dades numèriques en CSV i JSON: [`baselines_comparison.csv`](../results/baselines_comparison.csv), [`discrete_refinement.json`](../results/discrete_refinement.json), [`sensitivity_s1.csv`](../results/sensitivity_s1.csv), [`sensitivity_sla_global.csv`](../results/sensitivity_sla_global.csv), [`sensitivity_t2.csv`](../results/sensitivity_t2.csv), [`sensitivity_joint_grid.csv`](../results/sensitivity_joint_grid.csv) i [`experiments_summary.json`](../results/experiments_summary.json).
