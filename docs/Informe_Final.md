# Optimització de l'Emmagatzematge i Recuperació de Dades en un Cloud Data Lake per a Telemetria IIoT

**Projecte 1 — Informe Final**  
*Assignatura:* Ajust de Models d'Optimització (Grau en Enginyeria de Dades, UAB)  
*Autors:* Blai Bofill Butinyà, Carlos Farres Lozano, David Carrillo Maíllo i Aiman El Yahyaoui Lazaar  

---

## 1. Introducció i Contextualització

En una planta industrial amb manteniment predictiu, milers de sensors envien dades contínuament cap a un *Cloud Data Lake* basat en **Apache Parquet**. Aquest volum de dades genera un dilema clar: d'una banda, les dades recents s'han de poder consultar en pocs segons per detectar fallades a temps; de l'altra, les dades antigues s'acumulen mes a mes i no es poden deixar totes al disc ràpid perquè és molt car i té una capacitat limitada.

El nostre objectiu en aquest projecte és decidir, per a cada bloc de dades segons la seva antiguitat:
1. **Quina fracció ($x_{ij}$) va a cada capa del núvol** (*Hot*, *Warm* o *Cold*).
2. **Quin factor de compressió ($r_{ij}$) apliquem** en format Parquet.

Si ho deixem tot a *Hot* sense comprimir, esgotem l'espai i disparem el cost; si ho enviem tot a *Cold* molt comprimit, les tarifes de lectura i el temps de descompressió en CPU fan incomplir els temps màxims de resposta (SLA).

Per treballar amb dades realistes, hem partit del conjunt públic **NASA CMAPSS** (`FD001`, amb 21 sensors de motors turbofan) i l'hem escalat per simular una flota de **5.000 turbines** que generen **10.0 TB/mes** de dades brutes. Aquest volum es reparteix en $N = 5$ particions temporals (`P1` a `P5`) i tres capes d'emmagatzematge (`T1 Hot`, `T2 Warm` i `T3 Cold`).

---

## 2. Revisió de la Literatura

El plantejament del projecte es recolza en quatre idees bàsiques de l'enginyeria de dades i l'optimització:
1. **Emmagatzematge jeràrquic (*Cloud Storage Tiering*)**: separar les dades segons la freqüència amb què es consulten permet equilibrar el preu del disc amb el cost de lectura i la latència (Armbrust et al., 2021; Mansouri et al., 2017).
2. **Format columnar Apache Parquet**: guardar les dades agrupades per columna millora molt la compressió (Abadi et al., 2006). Còdecs com `LZ4` o `SNAPPY` descomprimeixen molt ràpid, mentre que `ZSTD` redueix molt més la mida a canvi de més temps de CPU (Apache Parquet, 2024).
3. **Telemetria NASA CMAPSS**: proporciona sèries reals de 21 sensors fins a la fallada per mesurar la compressibilitat abans d'escalar a 5.000 turbines (Saxena et al., 2008).
4. **Optimització no lineal i KKT**: analitzar si el problema és convex o biconvex i revisar les condicions de Karush-Kuhn-Tucker (Boyd i Vandenberghe, 2004) ens permet validar la solució i interpretar els multiplicadors de Lagrange com a preus ombra.

---

## 3. Model Matemàtic

Per evitar problemes d'unitats entre la teoria i el codi en Python (`src/model.py`), treballem sempre en **TB** per a volums i capacitats ($D_i, S_j$), **TB/s** per a velocitats de lectura ($B_j$), **segons (s)** per a temps ($L_j, T_i$), **lectures/mes** per a freqüències ($f_i$) i **€** per a costos ($c_j^{\text{stor}}$ en €/TB·mes i $c_j^{\text{acc}}$ en €/TB).

### 3.1 Funció Objectiu i Restriccions

Volem minimitzar la factura mensual total $C(x, r)$:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{5} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right] \tag{1}$$

En paraules senzilles, per a cadascuna de les 5 particions i 3 capes sumem dos costos: el que costa **guardar les dades al disc** un cop comprimides ($c_j^{\text{stor}} \cdot \text{TB} / r$), més el que costa **llegir-les** multiplicat per les vegades al mes que es consulten ($f_i$) i per un recàrrec quadràtic de CPU en descomprimir ($1 + \alpha(r-1)^2$, que és zero quan no comprimim, $r=1$).

Aquest objectiu està subjecte a quatre regles:

$$\sum_{j=1}^{3} x_{ij} - 1 = 0 \qquad \forall i \in \{1,\dots,5\} \quad \text{(Cobertura: tot el 100\% s'ha de guardar)} \tag{2}$$

$$\sum_{i=1}^{5} \frac{D_i x_{ij}}{r_{ij}} - S_j \le 0 \qquad \forall j \in \{1,2,3\} \quad \text{(Capacitat: no superar l'espai físic } S_j\text{)} \tag{3}$$

$$\sum_{j=1}^{3} x_{ij} \left[ L_j + \frac{D_i}{B_j} \left(1 + \beta (r_{ij} - 1)^2\right) \right] - T_i \le 0 \qquad \forall i \in \{1,\dots,5\} \quad \text{(SLA: no superar el temps màxim } T_i\text{)} \tag{4}$$

$$x_{ij} \in [0, 1], \qquad r_{ij} \in [1, r_{\max}] \qquad \forall i, j \quad \text{(Domini de les variables)} \tag{5}$$

A la restricció (4), el temps de lectura d'una partició es calcula sumant la latència base de la capa ($L_j$) més el temps de transferència ($D_i / B_j$) multiplicat pel recàrrec de descompressió ($1 + \beta(r-1)^2$).

### 3.2 Biconvexitat, Condicions KKT i Preus Ombra

Si fixem la compressió $r$, el problema en $x$ és **lineal** (fàcil i amb un sol mínim). Si fixem el repartiment $x$, la segona derivada respecte a $r$ és positiva ($\frac{2c_j^{\text{stor}}D_i x_{ij}}{r_{ij}^3} + 2\alpha f_i c_j^{\text{acc}} D_i x_{ij} \ge 0$), de manera que en $r$ és **convex** (en forma de "U"). Però quan optimitzem $x$ i $r$ **alhora**, es multipliquen entre si ($x_{ij}/r_{ij}$) i el problema passa a ser **biconvex**: poden aparèixer mínims locals, fet que justifica provar diversos punts inicials (*multi-start*).

Associant multiplicadors $\nu_i$ a la cobertura (2), $\lambda_j \ge 0$ a la capacitat (3) i $\mu_i \ge 0$ als temps SLA (4), en un punt òptim s'han de complir les **4 condicions KKT**: estacionarietat ($\nabla \mathcal{L} = 0$), viabilitat primària (complir (2)–(5)), viabilitat dual ($\lambda_j^*, \mu_i^* \ge 0$) i complementarietat fluixa (si una capa o un SLA no està al 100%, el seu multiplicador és zero). A més, aquests multiplicadors actuen com a **preus ombra**:
- **$\lambda_j^*$ (€/TB·mes):** quants euros al mes estalviaríem si ampliéssim en $1\text{ TB}$ la capa $j$.
- **$\mu_i^*$ (€/s·mes):** quants euros al mes estalviaríem si poguéssim relaxar en $1\text{ segon}$ l'SLA de la partició $i$.

---

## 4. Dades, Escalat i Calibratge Empíric (`src/calibration.py`)

### 4.1 Paràmetres del Sistema

Les taules següents recullen els paràmetres del sistema desats a `config_params.json`:

| Capa ($j$) | Tecnologia | Espai $S_j$ (TB) | Disc $c_j^{\text{stor}}$ (€/TB·mes) | Lectura $c_j^{\text{acc}}$ (€/TB) | Latència $L_j$ (s) | Velocitat $B_j$ (TB/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T1 (Hot)** | NVMe / S3 Standard | 1.20 | 23.00 | 0.50 | 0.05 | 0.050 |
| **T2 (Warm)** | S3 Infrequent Access | 2.50 | 12.50 | 10.00 | 0.50 | 0.020 |
| **T3 (Cold)** | S3 Glacier Archive | 10.00 | 3.60 | 30.00 | 5.00 | 0.005 |

| Partició ($i$) | Antiguitat i ús | Volum $D_i$ (TB/mes) | Freqüència $f_i$ (lect./mes) | SLA màxim $T_i$ (s) |
| :--- | :--- | :---: | :---: | :---: |
| **P1** | Temps real (0–24 h) | 0.50 | 60.0 | 15.0 |
| **P2** | Operatiu (1–3 dies) | 1.00 | 30.0 | 35.0 |
| **P3** | Diagnòstic (3–7 dies) | 1.50 | 12.0 | 100.0 |
| **P4** | Tendències (1–4 set.) | 3.00 | 4.0 | 250.0 |
| **P5** | Històric (> 1 mes) | 4.00 | 0.1 | 1500.0 |

### 4.2 Anàlisi de NASA CMAPSS i Escalat a 10 TB/mes

Com que en un ordinador portàtil no podem guardar 10 TB reals, hem partit de `train_FD001.txt` (20.631 files de 100 motors amb 21 sensors). En analitzar-lo, vam veure que **6 sensors són constants** ($\sigma < 10^{-6}$) i **15 varien** amb el desgast del motor. Sabent que cada fila ocupa 208 bytes, una flota de **5.000 turbines** generaria **$4.808 \times 10^{10}$ files/mes = 10.0 TB/mes**. Per provar els compressors de veritat, vam crear una mostra manejable de **103.155 files** (**21.47 MB** en Parquet sense comprimir) afegint un 5% de soroll als sensors dinàmics per evitar còpies idèntiques.

![Variabilitat dels 21 sensors de CMAPSS i perfil de les 5 particions](../results/figures/fig1_sensor_analysis.png)

### 4.3 Benchmark en Apache Parquet i Ajust de $\alpha$ i $\beta$

Amb `pyarrow.parquet` hem provat **22 configuracions** (`NONE`, `SNAPPY`, `LZ4` i `ZSTD` nivells 1 a 19), mesurant la mida del fitxer, el temps d'escriptura i la mediana de 7 lectures monofil (amortitzant 1 escriptura per cada 100 lectures):

| Configuració | Mida (MB) | Factor $r$ | Lectura (ms) | Factor CPU rel. | Factor lectura rel. | Frontera Pareto (CPU / Lect.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NONE` | 21.471 | 1.000 | 3.924 | 1.000 | 1.000 | Sí / Sí |
| `SNAPPY` | 9.018 | 2.381 | 7.267 | 1.862 | 1.852 | No / No |
| `LZ4` | 7.930 | 2.708 | 5.026 | 1.313 | 1.281 | Sí / Sí |
| `ZSTD_1` | 6.385 | 3.363 | 14.006 | 3.557 | 3.569 | No / No |
| `ZSTD_11` | 4.106 | 5.229 | 10.701 | 3.223 | 2.727 | Sí / Sí |
| `ZSTD_18` | 3.868 | 5.551 | 11.244 | 5.234 | 2.865 | Sí / Sí |
| `ZSTD_19` | 3.858 | 5.565 | 11.392 | 5.851 | 2.903 | Sí / Sí |

En aquestes proves vam observar que `LZ4` guanya a `SNAPPY` en tot (comprimeix més i llegeix més ràpid), i que `ZSTD_11` llegeix més ràpid que `ZSTD_1`. Per això, abans d'ajustar $\alpha$ i $\beta$ amb `scipy.optimize.curve_fit`, vam filtrar la **frontera de Pareto** (descartant els còdecs dominats), obtenint:
- **$\alpha = 0.1666$** ($R^2 = 0.736$) per al cost de CPU.
- **$\beta = 0.0923$** ($R^2 = 0.998$) per al temps de descompressió.
- **$r_{\max} = 5.5648$** (`ZSTD_19`).

![Ajust empíric d'alpha i beta sobre la frontera de Pareto](../results/figures/fig2_parquet_calibration.png)

---

## 5. Resolució Numèrica, Validació KKT i PGD

A `src/model.py` hem programat la classe `DataLakeModel` amb les 30 variables ($x_{ij}, r_{ij}$) i les seves derivades analítiques exactes. Un detall important durant el desenvolupament va ser **normalitzar les restriccions**: com que barregem magnituds de $1.2\text{ TB}$ amb $1\,500\text{ s}$, sense escalar `SLSQP` fallava en la cerca lineal. En dividir les restriccions per $S_j$ i $T_i$ i l'objectiu per $100$, tots els algorismes van convergir sense problemes.

### 5.1 Comparativa *Multi-Start*: `SLSQP`, `trust-constr` i el nostre `AL-PGD`

Hem executat 10 arrencades aleatòries (`seed = 42`) a `src/solvers.py` i les hem comparat amb el nostre algorisme propi de **Gradient Descendent Projectat (`AL-PGD`)** implementat des de zero amb `numpy` a `src/pgd.py`. Aquest algorisme funciona en dues fases: va donant passos baixant el cost més una penalització $\rho$ si supera espai o temps (projectant cada fila de $x$ perquè sumi el 100%), i al final de cada ronda puja $\rho$ si encara hi ha infraccions.

| Mètrica (10 arrencades) | `SLSQP` (2n ordre) | `trust-constr` (2n ordre) | `AL-PGD` propi (1r ordre) |
| :--- | :---: | :---: | :---: |
| **Millor cost (€/mes)** | `183.4087` | `183.4087` | `183.4087` |
| **Mitjana / Pitjor (€/mes)** | `183.6451` / `184.5909` | **`183.4087` / `183.4087`** | `185.1288` / `192.0072` |
| **Encerts de l'òptim global** | `8 / 10` | **`10 / 10`** | `5 / 10` |
| **Iteracions mitjanes** | **`28.1`** | `84.1` | `397.9` |
| **Temps mitjà / arrencada** | **`9.15 ms`** | `317.38 ms` | `345.66 ms` |

`SLSQP` és el més ràpid, però en 2 de 10 arrencades cau en un mínim local de $184.59\text{ €/mes}$ (i `AL-PGD` en 5 de 10, per ser de primer ordre), confirmant la biconvexitat. `trust-constr` troba l'òptim global de **$183.41\text{ €/mes}$** en les 10 execucions.

![Comparativa Multi-Start entre SLSQP, trust-constr i PGD](../results/figures/fig3_solver_convergence_multistart.png)

### 5.2 Solució Òptima Global, KKT i Preus Ombra

El cost mínim global és **$C^* = 183.41\text{ €/mes}$** (`37.04 €` d'emmagatzematge i `146.36 €` de lectures/CPU):

| Partició | Capa assignada | Fracció $x_{ij}^*$ | Vol. brut (TB) | Vol. comprimit (TB) | $r_{ij}^*$ continu | Còdec més proper |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **P1** | **T1 (Hot)** | 1.0000 | 0.500 | 0.156 | 3.2128 | `ZSTD_1` |
| **P2** | **T1 (Hot)** | 1.0000 | 1.000 | 0.260 | 3.8455 | `ZSTD_2` |
| **P3** | **T1 (Hot)** | 1.0000 | 1.500 | 0.288 | 5.2089 | `ZSTD_13` |
| **P4** | **T1 (Hot)** | 0.9207 | 2.762 | 0.496 | 5.5648 | `ZSTD_19` |
| **P4** | **T2 (Warm)** | 0.0793 | 0.238 | 0.164 | 1.4476 | `NONE` |
| **P5** | **T3 (Cold)** | 1.0000 | 4.000 | 2.053 | 1.9485 | `SNAPPY` |

La capa **Hot** queda plena al **100%** ($1.20\text{ TB}$ físics concentrant $5.76\text{ TB}$ bruts amb una compressió mitjana de **$4.80\times$**), **Warm** recull només el petit sobrant de `P4` ($6.6\%$) i **Cold** guarda tot l'històric `P5` ($20.5\%$).

Al mòdul `src/kkt.py` hem verificat que la solució compleix les 4 condicions KKT. Els únics preus ombra actius són **$\lambda_1^* = 205.31\text{ €/TB}\cdot\text{mes}$ a la capacitat de `Hot` i **$\mu_2^* = 0.1159\text{ €/s}\cdot\text{mes}$** a l'SLA de `P2` (la resta són `0` perquè tenen marge lliure). Això demostra que el coll d'ampolla és l'espai a `Hot` i no els temps de resposta.

![Repartiment òptim per capa i colls d'ampolla KKT](../results/figures/fig4_optimal_allocation_kkt.png)

---

## 6. Experimentació, Sensibilitat i Discussió (`src/experiments.py`)

### 6.1 Comparació amb Escenaris Base (*Baselines*)

| Estratègia | Emm. (€/mes) | Accés + CPU (€/mes) | Total (€/mes) | Estalvi de $C^*$ | Factible? | Motiu / Incompliment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B1` · 100% Hot (`NONE`)** | 230.00 | 45.20 | 275.20 | -33.35% | **No** | Supera `Hot` en `+8.80 TB` |
| **`B2` · 100% Hot (`ZSTD_19`)** | 41.33 | 202.11 | 243.44 | -24.66% | **No** | Supera `Hot` (`+0.60 TB`) i viola SLA `P1`, `P2` |
| **`B3` · 100% Warm (`NONE`)** | 125.00 | 904.00 | 1,029.00 | -82.18% | **No** | Supera `Warm` (`+7.50 TB`) i viola SLA `P1`, `P2` |
| **`B4` · 100% Cold (`NONE`)** | 36.00 | 2,712.00 | 2,748.00 | -93.33% | **No** | Viola 4 SLAs (`P1` a `P4`) |
| **`B5` · 100% Cold (`ZSTD_19`)** | 6.47 | 12,126.74 | 12,133.21 | -98.49% | **No** | Viola tots 5 SLAs |
| **`B6` · Tiering estàtic (`NONE`)** | 81.53 | 611.50 | 693.03 | -73.54% | **No** | `P4` a `Cold` viola el seu SLA |
| **`B7a` · LP Còdec únic `SNAPPY`** | 51.63 | 245.31 | 296.94 | -38.23% | **Sí** | Factible amb còdec únic |
| **`B7b` · LP Còdec únic `LZ4`** | 44.88 | 240.74 | 285.62 | **-35.79%** | **Sí** | Millor política factible d'1 sol còdec |
| **`OPT-Cont` · Òptim global ($C^*$)** | **37.04** | **146.36** | **183.41** | *Referència* | **Sí** | Compleix totes les restriccions |

Sense compressió ($r=1$) cap estratègia és factible, i arxivar-ho tot a `Cold` dispara la factura fins a $2\,748\text{ €/mes}$ pel preu de lectura. Respecte a la millor política factible amb un sol còdec (`LP + LZ4`, $285.62\text{ €/mes}$), el nostre model estalvia un **35.79%** ($102.21\text{ €/mes}$, més de **$1\,226\text{ €/any}$**).

![Comparativa de factura mensual entre l'òptim i els escenaris base](../results/figures/fig5_baselines_monthly_bill.png)

### 6.2 Pas a Còdecs Reals (`MILP` sobre la Frontera de Pareto)

Si arrodonim directament els factors continus al còdec més proper, `P2` passa a `ZSTD_2` i supera el seu SLA de 35 s. Per obtenir una solució desplegable en Parquet sense violar cap regla, hem resolt un problema enter mixt (`scipy.optimize.milp`) escollint només entre els còdecs eficients de la frontera de Pareto (`NONE`, `LZ4`, `ZSTD_11`, `ZSTD_18`, `ZSTD_19`):
- **`P1` i `P2` (Hot):** `LZ4` (ràpid per no superar els 15 s i 35 s).
- **`P3` (Hot):** `ZSTD_11` (equilibrat).
- **`P4`:** `66.6%` a `Hot` amb `ZSTD_19` i `33.4%` a `Warm` amb `NONE`.
- **`P5` (Cold):** `LZ4`.

Aquesta solució real costa **$201.59\text{ €/mes}$** al model (un estalvi del **29.4%** davant `LP + LZ4`) amb **0.0 s** de violació d'SLA.

![Volum brut vs. físic comprimit per capa](../results/figures/fig6_tier_distribution_discrete_refinement.png)

### 6.3 Anàlisi de Sensibilitat ($S_1$, $T_2$ i $\tau$)

- **Capacitat `Hot` ($S_1$):** per sota de $0.40\text{ TB}$ (`S1 = 0.35 TB`) el sistema ja és infactible perquè `P1` i `P2` no caben a `Hot` complint els seus SLAs. Al voltant del punt base ($1.20\text{ TB}$), ampliar `Hot` a **$1.40\text{ TB}$** buida completament `Warm` i redueix la factura un **-16.48%** fins a **$153.18\text{ €/mes}$**. A partir de $S_1 = 3.00\text{ TB}$ sobra espai ($\lambda_1^* = 0$, cost estable a $127.40\text{ €/mes}$).
- **Límits SLA ($T_2$ i factor global $\tau$):** relaxar tots els SLAs ($\tau > 100\%$) gairebé no estalvia ($0.06\text{ €/mes}$) perquè el coll d'ampolla és $S_1$. En canvi, endurir-los fins al $\tau = 70\%$ puja la factura a **$220.64\text{ €/mes}$** (+20.3%).

![Sensibilitat respecte a la capacitat Hot S1](../results/figures/fig7_sensitivity_s1_capacity.png)

![Sensibilitat respecte als límits SLA](../results/figures/fig8_sensitivity_sla_finops.png)

---

## 7. Conclusions i Treball Futur

### 7.1 Conclusions Principals

1. **La compressió multiplica la capacitat de la capa ràpida:** combinar *tiering* i compressió permet encabir **$5.76\text{ TB}$ bruts** dins d'$1.20\text{ TB}$ físics a `Hot` (**4.8×**), mantenint allà tot el que es consulta sovint (`P1`–`P4`) i deixant només l'històric (`P5`) a `Cold`.
2. **Estalvi econòmic clar:** sense compressió no hi ha solució factible, i enviar dades actives a `Cold` multiplica la factura per 15. Enfront de la millor política factible amb un sol còdec (`LP + LZ4`), reduïm el cost un **35.79%** (**>1.200 €/any**).
3. **Validació numèrica i algorísmica:** `SLSQP` i el nostre `AL-PGD` confirmen l'existència de mínims locals per la biconvexitat, mentre que `trust-constr` assoleix l'òptim global ($183.41\text{ €/mes}$) en 10/10 arrencades i compleix totes les condicions KKT.
4. **Desplegament real factible:** triar còdecs eficients amb `MILP` garanteix **0.0 s** de violació d'SLA a **$201.59\text{ €/mes}$**.
5. **Recomanació pràctica (*FinOps*):** amb $\lambda_1^* = 205.31\text{ €/TB}\cdot\text{mes}$ enfront de $\mu_2^* = 0.12\text{ €/s}\cdot\text{mes}$, convé ampliar una mica la capa `Hot` (d'`1.20` a `1.40 TB`, estalviant un **16.5%**) abans que tocar els temps de resposta.

### 7.2 Limitacions i Treball Futur

- **Model estàtic d'un sol mes:** afegir diversos mesos seguits amb el cost de moure dades cap a capes fredes quan envelleixen.
- **Demanda constant:** incorporar pics puntuals de consultes quan hi ha alarmes a la planta.
- **Lectura completa de fitxer:** modelar la lectura selectiva només de les columnes necessàries en Parquet.
- **Compressió per sensor:** aprofitar que 6 sensors de CMAPSS són sempre constants i 15 van variant per aplicar còdecs diferents per columna.

---

## 8. Referències

1. Abadi, D. J., Madden, S. R., & Ferreira, M. C. (2006). *Integrating compression and execution in column-oriented database systems*. ACM SIGMOD, 671–682.
2. Apache Parquet. (2024). *Apache Parquet Documentation: File Format, Encodings and Compression Codecs*.
3. Armbrust, M., Ghodsi, A., Xin, R., & Zaharia, M. (2021). *Lakehouse: A new generation of open platforms that unify data warehousing and advanced analytics*. CIDR.
4. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
5. Mansouri, Y., Toosi, A. N., & Buyya, R. (2017). *Data storage management in cloud environments: Taxonomy, survey, and future directions*. ACM Computing Surveys, 50(6), 1–51.
6. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation*. IEEE PHM, 1–9.
