# Optimització d'emmagatzematge i compressió en un Cloud Data Lake IIoT

Repositori de codi i experimentació del **Projecte 1** de l'assignatura *Ajust de Models d'Optimització* (Grau en Enginyeria de Dades, UAB). El projecte modela i resol l'assignació jeràrquica de dades (*tiering*) i el nivell de compressió columnar en **Apache Parquet** per al flux mensual de telemetria d'una flota industrial de 5.000 turbines.

## Plantejament del problema

En un entorn de manteniment predictiu, guardar tota la telemetria en capes ràpides (NVMe / S3 Standard) sense comprimir encareix la factura d'emmagatzematge i supera les quotes físiques disponibles. Arxivar-ho tot en capes fredes (Glacier) amb compressió alta redueix l'espai en disc, però penalitza el consum de CPU i el temps de lectura fins a incomplir els acords de nivell de servei (SLA).

A partir del conjunt públic **NASA CMAPSS** (`FD001`, 21 sensors físics), escalat sintèticament a un volum de **10,0 TB/mes** dividit en $N = 5$ particions temporals i tres capes d'emmagatzematge (*Hot*, *Warm* i *Cold*), resolem el problema biconvex següent:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{N} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right]$$

subjecte a la cobertura total de cada partició ($\sum_{j=1}^3 x_{ij} = 1$), la capacitat física de cada capa ($\sum_{i=1}^N D_i x_{ij} / r_{ij} \le S_j$), els límits de temps de recuperació SLA ($\sum_{j=1}^3 x_{ij}\left[L_j + \frac{D_i}{B_j}(1 + \beta(r_{ij}-1)^2)\right] \le T_i$) i els dominis $x_{ij} \in [0, 1]$, $r_{ij} \in [1, r_{\max}]$.

## Estructura del repositori

```text
iiot-datalake-tiering-optimizer/
├── main.py                              # Punt d'entrada CLI per executar les fases del projecte
├── config_params.py                     # Interfície Python amb els paràmetres calibrats i catàleg de còdecs
├── config_params.json                   # Paràmetres del sistema i resultats del calibratge en JSON
├── requirements.txt                     # Dependències de Python
├── pyproject.toml                       # Configuració del paquet i de pytest
├── CMAPSSData/
│   └── train_FD001.txt                  # Dades originals NASA CMAPSS (20.631 files x 26 columnes)
├── src/
│   ├── calibration.py                   # Escalat de CMAPSS, benchmark amb pyarrow i ajust d'alpha i beta
│   ├── model.py                         # Formulació del model, gradients/Jacobians exactes i escalat
│   ├── solvers.py                       # Resolució multi-start amb SLSQP i trust-constr
│   ├── kkt.py                           # Verificació KKT, cota dual Lagrangiana i diferències finites
│   ├── pgd.py                           # Algorisme de primer ordre AL-PGD amb projecció al símplex
│   ├── experiments.py                   # Escenaris base, LP per còdec fix, MILP discret i sensibilitat
│   ├── run_optimization.py              # Script de resolució numèrica i generació de les figures 3-4
│   └── run_experiments.py               # Script d'experimentació i generació de les figures 5-8
├── scripts/
│   └── inspect_dataset.py               # Script breu per inspeccionar les dimensions de FD001
├── tests/                               # Proves unitàries de derivades, KKT, MILP i fitxers de sortida
├── docs/
│   ├── 01_data_and_calibration.md       # Dades, escalat a 10 TB/mes i calibratge empíric en Parquet
│   ├── 02_numerical_optimization_kkt.md # Resolució numèrica, validació KKT i comparativa amb AL-PGD
│   ├── 03_experiments_and_sensitivity.md# Escenaris base, discretització MILP i anàlisi de sensibilitat
│   ├── 04_executive_report.md           # Síntesi de resultats, conclusions i treball futur
│   └── references/                      # Enunciat, guia i memòria de mitja curs en PDF
└── results/
    ├── *.csv / *.json                   # Taules numèriques exportades per cada fase
    └── figures/                         # Gràfiques del projecte (fig1 a fig8, PNG 300 DPI)
```

## Instal·lació i execució

Instal·lació de les llibreries necessàries:

```bash
python3 -m pip install -r requirements.txt
```

Execució completa o per etapes des de la línia de comandes:

```bash
# Executa tot el flux (calibratge -> optimització i KKT -> baselines, MILP i sensibilitat)
python3 main.py

# Executa només una etapa concreta
python3 main.py --step calibration
python3 main.py --step optimization
python3 main.py --step experiments

# Opcions addicionals
python3 main.py --step calibration --live-benchmark   # Repeteix les mesures d'escriptura/lectura a disc amb pyarrow
python3 main.py --step experiments --plots-only       # Regenera les figures 5-8 a partir dels CSV/JSON desats
```

Per passar els tests automàtics (funciona tant amb `unittest` com amb `pytest`):

```bash
python3 -m unittest discover -s tests -v
```

## Resum dels resultats principals

- **Calibratge empíric sobre Parquet (`pyarrow` + `curve_fit`)**: en mesurar 22 configuracions (`NONE`, `LZ4`, `SNAPPY` i `ZSTD` nivells 1 a 19), `LZ4` ($r = 2.71$) supera `SNAPPY` tant en ràtio com en velocitat de lectura, i nivells alts com `ZSTD_11` descomprimeixen més ràpid ($10.7\text{ ms}$) que `ZSTD_1` ($14.0\text{ ms}$). Ajustant la frontera de Pareto s'obtenen $\alpha = 0.1666 \pm 0.0142$ ($R^2 = 0.7364$), $\beta = 0.0923 \pm 0.0013$ ($R^2 = 0.9976$) i $r_{\max} = 5.5648$.
- **Òptim global i verificació KKT**: el mètode `SLSQP` és el més ràpid ($\approx 10.1\text{ ms}$ per execució), però cau en un mínim local de $184.59\text{ €/mes}$ en 2 de 10 arrencades, confirmant la biconvexitat del model. `trust-constr` arriba a **$C^* = 183.41\text{ €/mes}$** ($37.04\text{ €}$ d'emmagatzematge i $146.36\text{ €}$ d'accés i CPU) en les 10 arrencades, resultat que també assoleix `AL-PGD` i que queda certificat globalment per una bretxa de dualitat Lagrangiana de $5.78 \times 10^{-7}\text{ €}$.
- **Comparació amb escenaris base**: cap estratègia sense compressió ($r = 1$) no pot complir alhora les capacitats $S_j$ i els SLAs $T_i$. Respecte a la millor política factible amb un sol còdec (`Tiering LP + LZ4`, $285.62\text{ €/mes}$), el model redueix la factura mensual un **35,79%** ($102.21\text{ €/mes}$ d'estalvi).
- **Discretització factible en Parquet (`MILP`)**: arrodonir directament $r_{ij}^*$ al còdec més proper incompleix l'SLA de `P2` en $+5.35\text{ s}$ en passar a `ZSTD_2`. El reajust enter mixt (`MILP SLA-Safe`) selecciona còdecs reals respectant tots els SLAs amb un cost de $189.50\text{ €/mes}$ ($193.04\text{ €/mes}$ avaluat directament amb els temps empírics de `pyarrow` sobre els 5 còdecs Pareto-estrictes).
- **Sensibilitat i preus ombra**: la capa `Hot` queda saturada al 100% amb un multiplicador $\lambda_1^* = 205.31\text{ €/TB·mes}$, molt per sobre de la pressió de l'únic SLA actiu ($\mu_2^* = 0.1159\text{ €/s·mes}$ a `P2`). Ampliar la quota `Hot` de $1.20\text{ TB}$ a $1.40\text{ TB}$ rebaixa el cost operatiu del model fins a $153.18\text{ €/mes}$ ($-30.23\text{ €/mes}$ bruts, ja incloent la tarifa d'ús $c_1^{\text{stor}} = 23\text{ €/TB·mes}$), de manera que l'ampliació surt a compte sempre que un eventual recàrrec fix de reserva d'infraestructura sigui inferior a $151.15\text{ €/TB·mes}$ en aquest tram.

## Documentació tècnica detallada

Els informes de cada bloc i les figures generades es poden consultar a `docs/`:

1. [Dades, escalat sintètic i calibratge empíric en Apache Parquet](docs/01_data_and_calibration.md)
2. [Resolució numèrica, condicions KKT i gradient descendent projectat](docs/02_numerical_optimization_kkt.md)
3. [Escenaris base, refinament discret MILP i anàlisi de sensibilitat](docs/03_experiments_and_sensitivity.md)
4. [Síntesi de resultats, conclusions i línies de treball futur](docs/04_executive_report.md)

## Autors

Treball realitzat en grup per a l'assignatura *Ajust de Models d'Optimització* (UAB):

- Blai Bofill Butinyà
- Carlos Farres Lozano
- David Carrillo Maíllo
- Aiman El Yahyaoui Lazaar
