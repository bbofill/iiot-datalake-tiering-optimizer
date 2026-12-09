# Síntesi de resultats, conclusions i treball futur

Aquest document integra els resultats dels tres blocs d'implementació del projecte: el calibratge empíric amb Apache Parquet ([`01_data_and_calibration.md`](01_data_and_calibration.md)), la resolució numèrica i verificació KKT ([`02_numerical_optimization_kkt.md`](02_numerical_optimization_kkt.md)) i l'avaluació d'escenaris base i sensibilitat ([`03_experiments_and_sensitivity.md`](03_experiments_and_sensitivity.md)).

## 1. Visió conjunta del model implementat

El sistema dimensiona l'emmagatzematge mensual de telemetria d'una flota de **5.000 turbines** amb **21 sensors** ($\sum_{i=1}^5 D_i = 10.0\text{ TB/mes}$, corresponents a $4.808 \times 10^{10}$ files mensuals a uns $3.71\text{ Hz}$ per turbina) sobre fitxers columnars **Apache Parquet** distribuïts en tres capes al núvol: **T1 Hot** (`NVMe / S3 Standard`), **T2 Warm** (`S3 Infrequent Access`) i **T3 Cold** (`S3 Glacier Archive`).

Per a cada partició $i \in \{1, \dots, 5\}$ i capa $j \in \{1, 2, 3\}$, el model determina la fracció de dades assignada $x_{ij} \in [0, 1]$ i el factor de compressió $r_{ij} \in [1, r_{\max}]$ que minimitzen la factura mensual d'emmagatzematge i lectura:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{5} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right]$$

subjecte a cobertura completa ($\sum_{j=1}^3 x_{ij} = 1$), capacitat física de cada capa ($\sum_{i=1}^5 D_i x_{ij}/r_{ij} \le S_j$) i límits de temps SLA en lectura ($\sum_{j=1}^3 x_{ij}\left[L_j + \frac{D_i}{B_j}(1 + \beta(r_{ij}-1)^2)\right] \le T_i$).

## 2. Resum quantitatiu del projecte

| Bloc del projecte | Resultat obtingut | Fitxer de referència |
| :--- | :--- | :--- |
| **Calibratge empíric Parquet** | $\alpha = 0.1666$ ($R^2 = 0.736$), $\beta = 0.0923$ ($R^2 = 0.998$), $r_{\max} = 5.5648$ (`ZSTD_19`) sobre la frontera de Pareto dels 22 còdecs provats amb `pyarrow`. | [`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv) |
| **Òptim global continu ($C^*$)** | **$183.4087\text{ €/mes}$** ($37.04\text{ €}$ d'emmagatzematge i $146.36\text{ €}$ d'accés i CPU), amb bretxa de dualitat Lagrangiana $\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$. | [`results/optimal_solution.json`](../results/optimal_solution.json) |
| **Comparativa de *solvers*** | `SLSQP` ($10.1\text{ ms}$/execució, `8/10` òptims globals), `trust-constr` ($233.5\text{ ms}$/execució, **`10/10` òptims globals**) i `AL-PGD` (`4/10`, arriba al mateix $C^*$). | [`results/solver_comparison.csv`](../results/solver_comparison.csv) |
| **Discretització en Parquet** | El refinament `MILP SLA-Safe` obté **$189.50\text{ €/mes}$** sense cap violació d'SLA, i `MILP Pareto-Estricte` obté **$193.04\text{ €/mes}$** sobre els temps empírics de `pyarrow`. | [`results/discrete_refinement.json`](../results/discrete_refinement.json) |
| **Estalvi respecte a *baselines*** | **`-35.79%`** respecte a la millor política factible amb un sol còdec (`LP + LZ4`, $285.62\text{ €/mes}$) i **`-33.35%`** respecte a `100% Hot` ocupant $8.3\times$ menys espai NVMe. | [`results/baselines_comparison.csv`](../results/baselines_comparison.csv) |
| **Sensibilitat i preus ombra** | Saturació a la capa `Hot` ($\lambda_1^* = 205.31\text{ €/TB·mes}$): ampliar la quota $S_1$ d'$1.20$ a $1.40\text{ TB}$ redueix l'objectiu un **`-16.48%` brut** ($153.18\text{ €/mes}$, abans d'un eventual cost fix de reserva). | [`results/kkt_multipliers.csv`](../results/kkt_multipliers.csv), [`results/sensitivity_s1.csv`](../results/sensitivity_s1.csv) |

## 3. Conclusions tècniques i econòmiques

1. **Ús de la compressió per ampliar la capacitat efectiva de la capa ràpida**: optimitzar alhora l'assignació i la compressió permet allotjar $5.76\text{ TB}$ bruts (el 57,6% de les dades mensuals) dins d'$1.20\text{ TB}$ físics a `Hot` (factor mitjà $4.80\times$), ajustant el nivell de compressió de cada partició segons el marge disponible del seu SLA (`P1` amb $r=3.21$ fins a `P4` amb $r=5.56$).
2. **Inviabilitat d'operar sense compressió i sobrecost de l'arxiu fred en dades actives**: amb $r = 1$ no és possible complir simultàniament les quotes físiques $S_j$ i els temps màxims $T_i$. A l'altre extrem, enviar particions amb consultes freqüents a `Cold` (`Glacier`) dispara la factura per sobre dels $2\,748\text{ €/mes}$ a causa del preu per recuperació.
3. **Necessitat d'un pas discret `MILP` filtrat per Pareto posterior a la relaxació contínua**: l'arrodoniment simple de $r_{ij}^*$ al còdec més proper incompleix SLAs actius ($+5.35\text{ s}$ a `P2`). A més, com que l'aproximació quadràtica de CPU té un ajust moderat ($R^2 = 0.736$) i subestima el cost real dels còdecs dominats (`ZSTD_1`, `SNAPPY`), el `MILP` sobre els 22 còdecs prediu $189.50\text{ €/mes}$ al model però puja a $228.62\text{ €/mes}$ empírics. Restringir el `MILP` als 5 còdecs Pareto-estrictes alinea model i mesures reals ($193.04\text{ €/mes}$ empírics amb $0.0\text{ s}$ de violació d'SLA).
4. **Utilitat pràctica dels multiplicadors KKT per dimensionar el núvol**: comparar $\lambda_1^* = 205.31\text{ €/TB·mes}$ amb $\mu_2^* = 0.116\text{ €/s·mes}$ mostra que el cost del sistema base està limitat per la quota $S_1$ a `Hot` i no pels SLAs. Flexibilitzar els temps de resposta només estalvia $0.06\text{ €/mes}$. En canvi, apujar $S_1$ d'$1.20$ a $1.40\text{ TB}$ genera un estalvi operatiu brut de $30.23\text{ €/mes}$ (la tarifa per TB ocupat $c_1^{\text{stor}} = 23\text{ €/TB·mes}$ ja està inclosa a l'objectiu, de manera que l'ampliació és rendible sempre que qualsevol cost fix addicional de reserva de quota sigui inferior a $151.15\text{ €/TB·mes}$).

## 4. Limitacions del model actual i línies de treball futur

### 4.1 Limitacions de la formulació i de l'experimentació

1. **Aproximació quadràtica del cost de CPU i còdecs dominats**: mentre que la latència de lectura sobre la frontera de Pareto segueix de molt a prop una paràbola ($R^2 = 0.998$), el cost amortitzat de CPU presenta un esglaó pronunciat als nivells alts de `Zstd` ($R^2 = 0.736$) i els còdecs fora de la frontera (`SNAPPY`, `ZSTD_1` a `ZSTD_5`) queden molt per sobre de la corba contínua. Per això cal filtrar el catàleg discret a la frontera de Pareto abans de desplegar la solució.
2. **Hipòtesi de lectura completa de partició**: tant el cost d'accés ($f_i c_j^{\text{acc}} D_i x_{ij}$) com la transferència a l'SLA ($D_i / B_j$) suposen que cada consulta llegeix tota la partició. En consultes analítiques reals sobre Apache Parquet, la projecció d'un subconjunt de columnes i el filtratge per blocs (*predicate pushdown*) redueixen els bytes efectivament llegits.
3. **Extrapolació des de mostra escalada amb soroll sintètic**: els factors $r_{ij}$ i els temps relatius s'han calibrat sobre una mostra de $21.47\text{ MB}$ (`103.155` files, 5 rèpliques de `FD001` amb soroll gaussià del $5\%$) i s'han extrapolat linealment a $10\text{ TB/mes}$. Tot i que el soroll evita la deduplicació trivial, una flota real de 5.000 turbines amb condicions operatives més heterogènies pot presentar més entropia i ràtios de compressió lleugerament inferiors.
4. **Demanda mensual estacionària**: el model treballa amb una freqüència mitjana $f_i$ constant dins del mes i sense costos de transició entre capes.

### 4.2 Treball futur

1. **Modelització dinàmica multiperíode**: estendre la formulació a un horitzó $t \in \{1, \dots, H\}$ incorporant el cost de migrar dades entre capes ($c_{j \to j'}^{\text{mig}}$) i de recomprimir fitxers Parquet a mesura que les particions envelleixen.
2. **Demanda estocàstica i pics de consulta**: substituir $f_i$ constant per processos d'arribada variables (pics de lectures durant episodis d'alarma a planta) mitjançant optimització robusta o restriccions probabilístiques d'SLA ($\mathbb{P}(\text{Latència}_i \le T_i) \ge 1 - \epsilon$).
3. **Compressió diferenciada per columnes dins de Parquet**: aprofitar que 6 dels 21 sensors de CMAPSS són constants i 15 són dinàmics per assignar codificacions específiques per grup de columnes (`RLE/Dictionary` per a canals constants o discrets i `BYTE_STREAM_SPLIT` amb `ZSTD` per a sèries en coma flotant).
