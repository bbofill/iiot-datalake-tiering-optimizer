# Resolució numèrica, validació KKT i gradient descendent projectat

Aquest document descriu la implementació numèrica del model biconvex a [`src/`](../src/__init__.py), l'execució *multi-start* dels *solvers* de segon ordre, la verificació de les condicions de Karush-Kuhn-Tucker (KKT) i la comparativa amb l'algorisme de primer ordre `AL-PGD` (reproduïbles amb [`src/run_optimization.py`](../src/run_optimization.py) i desats a [`results/optimal_solution.json`](../results/optimal_solution.json)).

## 1. Implementació a `scipy.optimize` i condicionament numèric

A partir dels paràmetres de [`config_params.py`](../config_params.py) ($N = 5$ particions, $M = 3$ capes, $\alpha = 0.166600$, $\beta = 0.092322$, $r_{\max} = 5.564800$), la classe `DataLakeOptimizationModel` ([`src/model.py`](../src/model.py)) agrupa les variables en un únic vector $z = (\mathrm{vec}(x), \mathrm{vec}(r)) \in \mathbb{R}^{30}$, amb cotes $x_{ij} \in [0, 1]$ i $r_{ij} \in [1, r_{\max}]$.

Durant el desenvolupament es van aplicar dues mesures numèriques necessàries per estabilitzar la convergència:

1. Es van programar en forma tancada el gradient $\nabla_z C(x, r)$, la matriu lineal de cobertura $A_{\text{cov}}$ ($\sum_j x_{ij} = 1$) i els Jacobians analítics exactes $\nabla_z g_j^{\text{cap}}(x, r)$ i $\nabla_z g_i^{\text{lat}}(x, r)$, evitant aproximacions per diferències finites. Al terme $1/r_{ij}$ s'hi va afegir un tall de seguretat (`r_safe = max(r, 0.1)`) per si un pas intern surt momentàniament de la caixa.
2. Les magnituds físiques del problema abasten cinc ordres de magnitud, des de $S_1 = 1.2\text{ TB}$ fins a $T_5 = 1\,500\text{ s}$. Sense escalar, `SLSQP` s'aturava abans d'hora amb errors de cerca lineal (`Positive directional derivative for linesearch`). En dividir l'objectiu per $C_{\text{scale}} = 100.0$ i adimensionalitzar les desigualtats ($\tilde{g}_j^{\text{cap}} = g_j^{\text{cap}} / S_j \le 0$ i $\tilde{g}_i^{\text{lat}} = g_i^{\text{lat}} / T_i \le 0$), les 10 execucions van convergir en tots tres algorismes.

## 2. Execució *multi-start*: `SLSQP` enfront de `trust-constr`

Com es va demostrar a la Secció 5 de la memòria de mitja curs, el problema conjunt en $(x, r)$ és biconvex i pot presentar mínims locals. Per comprovar-ho s'han generat 10 punts inicials deterministes (`seed = 42`) a [`src/solvers.py`](../src/solvers.py) mostrejant $x^{(0)}$ amb una distribució de Dirichlet sobre el símplex $\Delta_3^5$ i $r^{(0)}$ de manera uniforme a $[1, r_{\max}]$.

La taula següent resumeix les 10 execucions per a `SLSQP` i `trust-constr` ([`results/multistart_runs.csv`](../results/multistart_runs.csv)):

| Execució | `SLSQP` Cost (€/mes) | `SLSQP` Iter. / Temps (ms) | `trust-constr` Cost (€/mes) | `trust-constr` Iter. / Temps (ms) | Resultat de la conca |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `MS_00` | `183.408679` | 32 / 11.99 | `183.408680` | 100 / 297.27 | Òptim global en tots dos |
| `MS_01` | `183.408679` | 24 / 9.14 | `183.408681` | 70 / 205.11 | Òptim global en tots dos |
| `MS_02` | `183.408679` | 27 / 9.91 | `183.408679` | 77 / 202.87 | Òptim global en tots dos |
| `MS_03` | **`184.590927`** | 27 / 10.45 | `183.408682` | 96 / 260.22 | **Mínim local** a `SLSQP` (+1.18 €) |
| `MS_04` | `183.408679` | 32 / 11.84 | `183.408680` | 108 / 281.52 | Òptim global en tots dos |
| `MS_05` | `183.408679` | 29 / 10.59 | `183.408680` | 83 / 208.20 | Òptim global en tots dos |
| `MS_06` | `183.408679` | 30 / 11.16 | `183.408679` | 77 / 203.51 | Òptim global en tots dos |
| `MS_07` | `183.408679` | 23 / 8.70 | `183.408679` | 99 / 266.56 | Òptim global en tots dos |
| `MS_08` | `183.408679` | 21 / 7.78 | `183.408679` | 98 / 253.84 | Òptim global en tots dos |
| `MS_09` | **`184.590927`** | 27 / 10.14 | `183.408679` | 76 / 208.42 | **Mínim local** a `SLSQP` (+1.18 €) |

`SLSQP` resol cada arrencada en només $10.07\text{ ms}$ de mitjana ($27.2$ iteracions) i troba l'òptim global $C^* = 183.408679\text{ €/mes}$ en 8 de 10 casos, però queda atrapat en un mínim local de $184.590927\text{ €/mes}$ a `MS_03` i `MS_09` ($+1.182\text{ €/mes}$). Això confirma a la pràctica que un sol punt inicial no és suficient en aquest model. Per la seva banda, `trust-constr` (punt interior amb regió de confiança i Hessiana BFGS) assoleix l'òptim global en les 10 arrencades ($\sigma = 8.62 \times 10^{-7}\text{ €}$ i violació primal nul·la), amb un cost computacional superior ($233.54\text{ ms}$ de mitjana, $88.4$ iteracions) i retornant directament els multiplicadors de Lagrange.

## 3. Solució òptima $(x^*, r^*)$ i projecció inicial a Parquet

L'òptim global té un cost mensual total de **$C^* = 183.4087\text{ €/mes}$**, repartit entre **$37.0443\text{ €/mes}$** d'emmagatzematge físic ($20.20\%$) i **$146.3644\text{ €/mes}$** de lectures i CPU de descompressió ($79.80\%$).

### 3.1 Assignació activa per partició i capa

La taula següent mostra els parells amb assignació positiva ($x_{ij}^* > 0$), els volums bruts i comprimits, els factors continus $r_{ij}^*$ i el còdec Apache Parquet més proper segons `cp.project_r_to_codec` ([`results/optimal_allocation.csv`](../results/optimal_allocation.csv)):

| Partició | Capa assignada | Frac. $x_{ij}^*$ | Vol. brut (TB) | Vol. comprimit (TB) | $r_{ij}^*$ continu | Còdec més proper ($r_{\text{disc}}$) | Latència partició (s) / SLA (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** (Temps real) | **T1 (Hot)** | `1.0000` | `0.5000` | `0.1556` | `3.2128` | `ZSTD_1` (`3.3625`) | `14.570` / `15.0` (`97.1%`) |
| **P2** (Operatiu) | **T1 (Hot)** | `1.0000` | `1.0000` | `0.2600` | `3.8455` | `ZSTD_2` (`4.3158`) | `35.000` / `35.0` (**`100.0%`**) |
| **P3** (Diagnòstic) | **T1 (Hot)** | `1.0000` | `1.5000` | `0.2880` | `5.2089` | `ZSTD_13` (`5.2094`) | `79.114` / `100.0` (`79.1%`) |
| **P4** (Tendències) | **T1 (Hot)** | `0.9207` | `2.7621` | `0.4964` | `5.5648` | `ZSTD_19` (`5.5648`) | `173.715` / `250.0` (`69.5%`) |
| **P4** (Tendències) | **T2 (Warm)** | `0.0793` | `0.2379` | `0.1643` | `1.4476` | `NONE` (`1.0000`) | *(mateixa partició P4)* |
| **P5** (Històric) | **T3 (Cold)** | `1.0000` | `4.0000` | `2.0528` | `1.9485` | `SNAPPY` (`2.3809`) | `871.452` / `1500.0` (`58.1%`) |

Ocupació física de cada capa:
- **T1 (Hot)**: `1.2000 TB` de `1.2000 TB` (**100% saturada**; concentra `5.7621 TB` bruts de P1 a P4 amb una compressió mitjana ponderada de $4.80\times$).
- **T2 (Warm)**: `0.1643 TB` de `2.5000 TB` (`6.57%`; recull els `0.2379 TB` bruts de P4 que ja no caben a `Hot`).
- **T3 (Cold)**: `2.0528 TB` de `10.0000 TB` (`20.53%`; emmagatzema la totalitat de l'històric P5).

Cal notar un detall important quan es passa de $r_{ij}^*$ continu al catàleg discret de Parquet per arrodoniment directe: el cost discret puja a $192.8305\text{ €/mes}$ ($+5.14\%$), però com que `P2` té l'SLA de $35.0\text{ s}$ actiu al 100%, arrodonir $r_{2,1}^* = 3.8455$ cap amunt fins a `ZSTD_2` ($r = 4.3158$) fa pujar el temps de lectura en $+5.351\text{ s}$ i viola l'SLA. Al document [`03_experiments_and_sensitivity.md`](03_experiments_and_sensitivity.md) es resol aquest punt mitjançant un model enter mixt (`MILP`) que garanteix la factibilitat discreta.

## 4. Verificació numèrica de les condicions KKT, dualitat i preus ombra

El mòdul [`src/kkt.py`](../src/kkt.py) avalua sobre $(x^*, r^*)$ les quatre condicions KKT formulades a la Secció 6 de la memòria de mitja curs i calcula la cota inferior dual Lagrangiana.

### 4.1 Comprovació de les quatre condicions KKT

| Condició KKT | Magnitud avaluada | Valor numèric | Estat (`tol = 1e-5`) |
| :--- | :--- | :---: | :---: |
| **1. Estacionarietat ($x$)** | $\max_{i,j} \lvert \partial \mathcal{L} / \partial x_{ij} \rvert$ (Eq. 8) | `0.000e+00` | Compleix |
| **1. Estacionarietat ($r$)** | $\max_{i,j} \lvert \partial \mathcal{L} / \partial r_{ij} \rvert$ (Eq. 9) | `6.704e-07` | Compleix |
| **1. Equilibri interior** | Màx. residu Eq. (10) en parells $(i,j)$ actius interiors | `1.341e-06` | Compleix |
| **2. Viabilitat primària** | $\max_i \lvert h_i(x^*) \rvert$, $\max g_j^{\text{cap}}$, $\max g_i^{\text{lat}}$ | `0.000e+00` | Compleix |
| **3. Viabilitat dual** | $\min(\lambda^*, \mu^*, \xi^*, \xi^{\text{kkt}}, \eta^*, \bar{\eta}^*)$ | `0.000e+00` ($\ge -10^{-5}$) | Compleix |
| **4. Complementarietat fluixa** | Màx. producte multiplicador $\times$ restricció (Eqs. 11 a 13) | `6.951e-07` | Compleix |

Per comprovar la viabilitat dual dels parells inactius ($x_{ij}^* = 0$), on $r_{ij}$ no afecta l'objectiu primal, s'ha avaluat $\xi_{ij}^{\text{kkt}}$ sobre el factor canònic òptim $r_{ij}^{\text{kkt}}$ obtingut de l'Equació (10), verificant $\xi_{ij}^{\text{kkt}} \ge 0$ als 15 parells. D'altra banda, una estimació independent per mínims quadrats acotats sobre la solució de `SLSQP` recupera els mateixos multiplicadors ($\lambda_1^* = 205.3074$, $\mu_2^* = 0.115869$).

### 4.2 Comprovació de l'Equació (10) d'equilibri interior

En tots els parells amb assignació activa ($x_{ij}^* > 0$) i compressió interior ($1 < r_{ij}^* < r_{\max}$), la igualtat marginal $\frac{c_j^{\text{stor}} + \lambda_j^*}{(r_{ij}^*)^2} = 2(r_{ij}^* - 1)\left(\alpha f_i c_j^{\text{acc}} + \frac{\mu_i^* \beta}{B_j}\right)$ es compleix amb errors d'entre $10^{-9}$ i $10^{-6}$:

| Parell $(i, j)$ | $r_{ij}^*$ Solver | $r_{ij}^{\text{kkt}}$ Analític | Esquerra Eq. (10) | Dreta Eq. (10) | Error absolut |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **(P1, T1)** | `3.212766` | `3.212766` | `22.118817` | `22.118816` | `1.34e-06` |
| **(P2, T1)** | `3.845459` | `3.845459` | `15.439160` | `15.439160` | `9.43e-09` |
| **(P3, T1)** | `5.208910` | `5.208911` | `8.414459` | `8.414458` | `2.03e-07` |
| **(P4, T2)** | `1.447573` | `1.447573` | `5.965256` | `5.965256` | `5.26e-07` |
| **(P5, T3)** | `1.948542` | `1.948542` | `0.948163` | `0.948163` | `8.23e-09` |

Al parell **(P4, T1)** la compressió arriba a la cota superior $r_{4,1}^* = r_{\max} = 5.564800$, fet que activa el multiplicador de cota $\bar{\eta}_{4,1}^* = 11.9617 > 0$ d'acord amb l'Equació (9).

### 4.3 Certificat d'optimalitat global per dualitat Lagrangiana

Com que les condicions KKT per si soles són necessàries però no suficients en un problema biconvex, s'ha avaluat exactament la funció dual Lagrangiana $d(\lambda^*, \mu^*) = \sum_i \min_j \min_{r \in [1, r_{\max}]} \Phi_{ij}(r; \lambda_j^*, \mu_i^*) - \sum_j \lambda_j^* S_j - \sum_i \mu_i^* T_i$:
- Cota inferior dual: $d(\lambda^*, \mu^*) = 183.40867862\text{ €/mes}$.
- Cost primal òptim: $C(x^*, r^*) = 183.40867920\text{ €/mes}$.
- Bretxa de dualitat: $\Delta_{\text{dual}} = 5.780 \times 10^{-7}\text{ €}$ ($3.15 \times 10^{-9}$ en termes relatius).

Una bretxa de dualitat pràcticament nul·la certifica matemàticament que $C^* = 183.4087\text{ €/mes}$ és el mínim global del problema.

### 4.4 Preus ombra ($\lambda_j^*, \mu_i^*$) i validació per diferències finites

Per contrastar la interpretació marginal dels multiplicadors, s'ha tornat a resoldre el problema pertorbant cada límit ($S_j + 10^{-3}\text{ TB}$ i $T_i + 10^{-2}\text{ s}$) i comparant $-\Delta C^* / \Delta b_k$ amb el multiplicador KKT ([`results/kkt_multipliers.csv`](../results/kkt_multipliers.csv)):

| Paràmetre / Restricció | Multiplicador KKT | Dif. finita ($-\Delta C^*/\Delta b$) | Error relatiu | Lectura econòmica (FinOps) |
| :--- | :---: | :---: | :---: | :--- |
| **Capacitat $S_1$ (T1 Hot)** | **`205.3074 €/TB·mes`** | `205.3078 €/TB·mes` | `0.0002%` | Coll d'ampolla principal: cada TB addicional a `Hot` estalvia $205.31\text{ €/mes}$ en evitar el desbordament de P4 a `Warm` i rebaixar la compressió. |
| **Capacitat $S_2$ (T2 Warm)** | `0.0000 €/TB·mes` | `0.0005 €/TB·mes` | - | Capacitat lliure (`6.6%` d'ús); ampliar `Warm` no redueix el cost. |
| **Capacitat $S_3$ (T3 Cold)** | `0.0000 €/TB·mes` | `0.0005 €/TB·mes` | - | Capacitat lliure (`20.5%` d'ús); ampliar `Cold` no aporta estalvi. |
| **SLA $T_1$ (P1, 15 s)** | `0.0000 €/s·mes` | `0.0000 €/s·mes` | - | Compleix amb marge ($14.57\text{ s} < 15.0\text{ s}$). |
| **SLA $T_2$ (P2, 35 s)** | **`0.1159 €/s·mes`** | `0.1153 €/s·mes` | `0.486%` | Restricció activa: relaxar $T_2$ en $1\text{ s}$ permet comprimir una mica més P2 a `Hot` i estalviar $0.116\text{ €/mes}$. |
| **SLA $T_3, T_4, T_5$** | `0.0000 €/s·mes` | `0.0000 €/s·mes` | - | Compleixen amb marge ($20.9\text{ s}$, $76.3\text{ s}$ i $628.5\text{ s}$). |

## 5. Comparativa amb Gradient Descendent Projectat (`AL-PGD`)

A [`src/pgd.py`](../src/pgd.py) s'ha programat un algorisme iteratiu de primer ordre basat en **Gradient Descendent Projectat sobre el Lagrangià Augmentat (AL-PGD)**. En cada iteració interna es fa un pas de Barzilai-Borwein amb cerca d'Armijo utilitzant només $\nabla_{x,r}\mathcal{L}_\rho$, es projecta cada fila de $x$ de forma exacta sobre el símplex unitari en temps $O(M \log M)$ (algorisme de Duchi et al., 2008) i es retalla $r$ a $[1, r_{\max}]$. Al bucle extern s'actualitzen els multiplicadors $\tilde{\lambda}, \tilde{\mu}$ i el paràmetre de penalització $\rho$.

Els resultats sobre els mateixos 10 punts inicials es mostren a [`results/solver_comparison.csv`](../results/solver_comparison.csv):

| Mètrica (10 *multi-starts*) | `SLSQP` (2n ordre) | `trust-constr` (2n ordre BFGS) | `AL-PGD` (1r ordre projectat) |
| :--- | :---: | :---: | :---: |
| **Millor cost obtingut (€/mes)** | `183.408679` | `183.408679` | `183.408679` |
| **Pitjor cost / Mitjana (€/mes)** | `184.5909` / `183.6451` | `183.4087` / `183.4087` | `192.0072` / `185.7797` |
| **Encerts de l'òptim global** | `8 / 10` | **`10 / 10`** | `4 / 10` |
| **Execucions factibles** | `10 / 10` | `10 / 10` | `10 / 10` |
| **Iteracions (millor / mitjana)** | `27` / **`27.2`** | `98` / `88.4` | `369` / `349.7` |
| **Temps per arrencada (millor / mitjana)** | `9.72 ms` / **`10.07 ms`** | `249.32 ms` / `233.54 ms` | `121.04 ms` / `116.80 ms` |
| **Temps total 10 arrencades** | **`100.73 ms`** | `2335.41 ms` | `1168.00 ms` |
| **Màx. violació primal (millor)** | `5.21e-11` | **`0.00e+00`** | `4.59e-09` |
| **Màx. residu estacionarietat KKT** | `1.45e-04` | `6.70e-07` | **`3.92e-07`** |

`AL-PGD` arriba exactament al mateix òptim global (`183.408679 €/mes`, residu KKT `3.92e-07`) sense fer servir aproximacions quadràtiques de `scipy.optimize`, però en utilitzar només informació de primer ordre és més sensible al punt de partida (`4/10` encerts globals i unes $12.9$ vegades més iteracions que `SLSQP`). Per fer escombrats paramètrics ràpids, la combinació de `SLSQP` i `trust-constr` resulta més eficient i robusta.

![Multi-start i corbes de convergència entre solvers](../results/figures/fig3_solver_convergence_multistart.png)

![Solució òptima global i colls d'ampolla KKT](../results/figures/fig4_optimal_allocation_kkt.png)

## 6. Funció reutilitzable per a les anàlisis de sensibilitat

El mòdul [`src/solvers.py`](../src/solvers.py) exposa la funció `solve_datalake_optimization` per executar els escombrats de sensibilitat sobre $S_j$ i $T_i$:

```python
import config_params as cp
from src import solve_datalake_optimization

# Exemple 1: variació de la capacitat a la capa Hot (S_1)
params = cp.get_params()
params["S"][0] = 1.5  # TB
res_s1 = solve_datalake_optimization(params=params, n_starts=5, method="both")
print(res_s1["cost_opt"], res_s1["kkt"]["multipliers"]["lambda"])

# Exemple 2: enduriment de l'SLA de la partició P2 (T_2)
params = cp.get_params()
params["T"][1] = 30.0  # segons
res_t2 = solve_datalake_optimization(params=params, n_starts=5, method="both")
print(res_t2["cost_opt"], res_t2["kkt"]["multipliers"]["mu"])
```
