# Implementació de dades i calibratge empíric

Aquest document recull la definició dels paràmetres del sistema, l'escalat sintètic del conjunt de dades NASA CMAPSS i el calibratge empíric dels coeficients de compressió Apache Parquet implementats a [`src/calibration.py`](../src/calibration.py) i exportats a [`config_params.py`](../config_params.py) i [`config_params.json`](../config_params.json).

## 1. Paràmetres del sistema i unitats homogènies

Per mantenir la consistència dimensional entre les equacions del model matemàtic i els algorismes d'optimització en Python, tots els paràmetres treballen en una base decimal homogènia: **TB** ($1\text{ TB} = 1\,000\text{ GB}$) per a volums i capacitats ($D_i, S_j$), **TB/s** per a amplades de banda ($B_j$), **segons (s)** per a latències i acords SLA ($L_j, T_i$), **lectures/mes** per a freqüències de consulta ($f_i$) i **€** per a les tarifes unitàries ($c_j^{\text{stor}}$ en $\text{€}/\text{TB}\cdot\text{mes}$ i $c_j^{\text{acc}}$ en $\text{€}/\text{TB}$).

### 1.1 Capes d'emmagatzematge ($j \in \{1, 2, 3\}$)

| Capa ($j$) | Perfil tecnològic | Capacitat $S_j$ (TB) | Cost emm. $c_j^{\text{stor}}$ (€/TB·mes) | Cost acc. $c_j^{\text{acc}}$ (€/TB) | Latència base $L_j$ (s) | Amplada de banda $B_j$ (TB/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T1 (Hot)** | NVMe / S3 Standard | 1.2 | 23.0 | 0.50 | 0.05 | 0.050 |
| **T2 (Warm)** | S3 Infrequent Access | 2.5 | 12.5 | 10.00 | 0.50 | 0.020 |
| **T3 (Cold)** | S3 Glacier Archive | 10.0 | 3.6 | 30.00 | 5.00 | 0.005 |

### 1.2 Particions de telemetria ($N = 5$, flota de 5.000 turbines)

| Partició ($i$) | Antiguitat i ús operatiu | Volum $D_i$ (TB/mes) | Freqüència $f_i$ (lect./mes) | SLA màxim $T_i$ (s) | Temps mín. Hot $L_1 + D_i/B_1$ (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | Temps real (0 a 24 h) | 0.5 | 60.0 | 15.0 | 10.05 |
| **P2** | Operatiu (1 a 3 dies) | 1.0 | 30.0 | 35.0 | 20.05 |
| **P3** | Diagnòstic setmanal (3 a 7 dies) | 1.5 | 12.0 | 100.0 | 30.05 |
| **P4** | Tendències mensuals (1 a 4 set.) | 3.0 | 4.0 | 250.0 | 60.05 |
| **P5** | Arxiu històric (> 1 mes) | 4.0 | 0.1 | 1500.0 | 80.05 |
| **Total** | **Flota completa (5.000 turbines)** | **10.0** | - | - | - |

### 1.3 Comprovació de les condicions necessàries de viabilitat (Secció 8.1)

Amb el factor màxim de compressió mesurat $r_{\max} = 5.5648$ (`ZSTD_19`), el volum mínim comprimit dels $10.0\text{ TB/mes}$ queda molt per sota de la capacitat física total de les tres capes:

$$\sum_{i=1}^{5} \frac{D_i}{r_{\max}} = \frac{10.0}{5.5648} = 1.80\text{ TB} \;\le\; \sum_{j=1}^{3} S_j = 13.70\text{ TB}.$$

A més, per a totes cinc particions es verifica la desigualtat estricta $T_i > L_1 + D_i / B_1$ (condició de Slater respecte al temps mínim sense compressió a la capa `Hot`), de manera que el domini factible és compacte i no buit.

## 2. Anàlisi de NASA CMAPSS i escalat sintètic a 10 TB/mes

S'ha pres com a base el fitxer `train_FD001.txt` del conjunt **NASA CMAPSS**, format per **20.631 registres** i **26 columnes** (`unit_number`, `time_cycles`, 3 paràmetres operacionals i **21 sensors físics**) corresponents a 100 motors turbofan, amb una durada d'entre 128 i 362 cicles per motor (mitjana de 206.31 cicles).

L'estudi estadístic dels canals ([`results/sensor_analysis.csv`](../results/sensor_analysis.csv)) mostra dos comportaments diferenciats:
- Sis sensors són constants ($\sigma < 10^{-6}$): `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18` i `sensor_19`. En un format columnar com Parquet, aquestes columnes gairebé no ocupen espai un cop comprimides.
- Els quinze sensors restants presenten variació física associada a la degradació tèrmica i mecànica; els coeficients de variació més alts corresponen a `sensor_4` ($\mathrm{CV}=0.639\%$, $\mu=1408.93$, $\sigma=9.00$) i `sensor_11` ($\mathrm{CV}=0.562\%$, $\mu=47.54$, $\sigma=0.267$).

En memòria bruta, cada fila de 26 nombres en coma flotant de 64 bits ocupa **208 bytes** ($4.29\text{ MB}$ per a tot `FD001`). Escalar aquest flux fins a $10\text{ TB/mes}$ ($10^{13}\text{ bytes}$) equival a **$4.808 \times 10^{10}$ files/mes** repartides entre **5.000 turbines**, és a dir, **$9.615 \times 10^{6}$ files per turbina i mes** (una freqüència de mostreig contínua d'uns **$3.71\text{ Hz}$** durant 30 dies).

Per executar les proves de compressió amb un volum manejable i reproduïble, s'ha generat una mostra escalada cinc vegades (`103.155` files, equivalent a 500 turbines i $21.47\text{ MB}$ en Parquet sense comprimir) afegint soroll gaussià de petita amplitud ($\sigma_{\text{soroll}} = 0.05\,\sigma_k$, arrodonit a 4 decimals) sobre els 15 sensors dinàmics per evitar que els algorismes de compressió treguin profit de còpies idèntiques.

![Anàlisi dels 21 sensors de CMAPSS i perfil de les particions](../results/figures/fig1_sensor_analysis.png)

## 3. Proves de compressió en Apache Parquet (`pyarrow.parquet`)

S'han escrit 22 fitxers Parquet (`use_dictionary=False`) provant `NONE`, `LZ4`, `SNAPPY` i `ZSTD` (nivells 1 a 19). Per mesurar el temps de descompressió sense interferències de concurrència, cada fitxer s'ha llegit 7 vegades en un sol fil (`use_threads=False`) després d'una lectura prèvia d'escalfament, prenent-ne la mediana. El cost relatiu de CPU s'ha calculat amortitzant una escriptura per cada 100 lectures al llarg del cicle de vida ($\text{CPU}_{\text{amort}} = \text{CPU}_{\text{lectura}} + \text{CPU}_{\text{escriptura}}/100$).

La taula següent recull les configuracions més representatives (les 22 mesures completes es troben a [`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv)):

| Configuració | Mida (MB) | Ràtio $r$ | CPU escriptura (ms) | Lectura mediana (ms) | Factor CPU rel. | Factor lectura rel. | Frontera Pareto (CPU / Lect.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NONE` | 21.471 | 1.000 | 9.915 | 3.924 | 1.000 | 1.000 | Sí / Sí |
| `SNAPPY` | 9.018 | 2.381 | 23.182 | 7.267 | 1.862 | 1.852 | No / No |
| `LZ4` | 7.930 | 2.708 | 25.713 | 5.026 | 1.313 | 1.281 | Sí / Sí |
| `ZSTD_1` | 6.385 | 3.363 | 32.156 | 14.006 | 3.557 | 3.569 | No / No |
| `ZSTD_3` | 4.499 | 4.773 | 38.204 | 12.557 | 3.210 | 3.200 | No / No |
| `ZSTD_6` | 4.236 | 5.069 | 87.056 | 11.120 | 2.973 | 2.834 | Sí / No |
| `ZSTD_11` | 4.106 | 5.229 | 227.966 | 10.701 | 3.223 | 2.727 | Sí / Sí |
| `ZSTD_17` | 3.996 | 5.373 | 817.018 | 11.439 | 4.862 | 2.915 | Sí / No |
| `ZSTD_18` | 3.868 | 5.551 | 985.631 | 11.244 | 5.234 | 2.865 | Sí / Sí |
| `ZSTD_19` | 3.858 | 5.565 | 1226.322 | 11.392 | 5.851 | 2.903 | Sí / Sí |

En aquestes mesures es veu que `LZ4` supera `SNAPPY` tant en factor de compressió ($2.708$ davant $2.381$) com en rapidesa de lectura ($5.026\text{ ms}$ davant $7.267\text{ ms}$). També s'observa un comportament propi de `Zstd`: els nivells baixos (`ZSTD_1` a `ZSTD_5`) triguen més a descomprimir que nivells intermedis o alts com `ZSTD_11` o `ZSTD_18` ($10.70\text{ ms}$ davant $14.01\text{ ms}$), perquè la major inversió de CPU es produeix durant l'escriptura (que puja fins a $1226.3\text{ ms}$ a `ZSTD_19`) generant fluxos més curts de descodificar en lectura.

## 4. Ajust empíric de $\alpha$ i $\beta$ (`scipy.optimize.curve_fit`)

El model matemàtic aproxima la penalització de compressió mitjançant les funcions quadràtiques $1 + \alpha(r - 1)^2$ i $1 + \beta(r - 1)^2$. Com que en un desplegament real no té sentit escollir un còdec que comprimeixi menys i alhora sigui més lent que un altre disponible, l'ajust amb `scipy.optimize.curve_fit` s'aplica sobre la **frontera Pareto-eficient** de configuracions no dominades:

- Penalització de cost de CPU ($\alpha$), ajustada sobre els $n = 11$ punts Pareto-eficients de CPU:
  $$\alpha = 0.1666 \pm 0.0142 \quad (R^2 = 0.7364,\; \mathrm{RMSE} = 0.7462).$$
- Penalització de latència de descompressió ($\beta$), ajustada sobre els $n = 5$ punts Pareto-eficients de lectura (`NONE`, `LZ4`, `ZSTD_11`, `ZSTD_18`, `ZSTD_19`):
  $$\beta = 0.0923 \pm 0.0013 \quad (R^2 = 0.9976,\; \mathrm{RMSE} = 0.0413).$$
- Factor màxim de compressió admès: $r_{\max} = 5.5648$ (`ZSTD_19`).

Si s'ajustessin les 22 configuracions sense descartar els còdecs dominats (`SNAPPY` i `ZSTD_1` a `ZSTD_5`), s'obtindrien $\alpha_{\text{all}} = 0.1590$ ($R^2 = 0.5729$) i $\beta_{\text{all}} = 0.1112$ ($R^2 = 0.0691$). Filtrar la frontera eficient permet que la corba de latència s'ajusti amb molta precisió ($R^2 = 0.9976$). En canvi, l'ajust d'$\alpha$ ($R^2 = 0.7364$) és més moderat fins i tot sobre la frontera de Pareto perquè el consum d'escriptura de `Zstd` es manté contingut fins al nivell 15 i creix de manera molt brusca als nivells 16 a 19 ($669.5$ fins a $1226.3\text{ ms}$), un comportament més esglaonat que una paràbola simple i que també fa que la corba contínua quedi per sota del cost empíric dels còdecs dominats.

![Ajust empíric d'alpha i beta sobre Apache Parquet](../results/figures/fig2_parquet_calibration.png)

## 5. Interfície de configuració (`config_params`)

Els vectors calibrats i el catàleg discret de còdecs s'importen des de [`config_params.py`](../config_params.py) a la resta de mòduls del projecte:

```python
import config_params as cp

D, f, T = cp.D, cp.f, cp.T
S, c_stor, c_acc, L, B = cp.S, cp.c_stor, cp.c_acc, cp.L, cp.B
alpha, beta, r_max = cp.ALPHA, cp.BETA, cp.R_MAX

# Projecció simple d'un factor continu r_ij* al còdec Parquet més proper
codec_real = cp.project_r_to_codec(3.0)
```
