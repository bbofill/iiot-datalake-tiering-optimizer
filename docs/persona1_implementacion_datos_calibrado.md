# Implementación de Datos y Calibrado Empírico

> **Entregable de la Persona 1** (relevo hacia Persona 2 para optimización numérica y Persona 4 para integración en el Informe Final).  
> Script reproducible: [`persona1_data_calibration.py`](../persona1_data_calibration.py) · Configuración exportada: [`config_params.py`](../config_params.py) / [`config_params.json`](../config_params.json).

---

## 1. Definición de Parámetros del Sistema y Unidades Homogéneas

Para garantizar la consistencia dimensional entre las ecuaciones del modelo matemático y los *solvers* numéricos en Python, todos los parámetros operan en una base homogénea decimal: **TB** ($1\text{ TB} = 1\,000\text{ GB}$) para volúmenes y capacidades ($D_i, S_j$), **TB/s** para anchos de banda ($B_j$), **segundos (s)** para latencias y acuerdos SLA ($L_j, T_i$), **lecturas/mes** para frecuencias ($f_i$) y **€** para tarifas unitarias ($c_j^{\text{stor}}$ en $\text{€}/\text{TB}\cdot\text{mes}$, $c_j^{\text{acc}}$ en $\text{€}/\text{TB}$).

### 1.1 Capas de Almacenamiento ($j \in \{1, 2, 3\}$)

| Capa ($j$) | Perfil Tecnológico | Capacidad $S_j$ (TB) | Coste Alm. $c_j^{\text{stor}}$ (€/TB·mes) | Coste Acc. $c_j^{\text{acc}}$ (€/TB) | Latencia Base $L_j$ (s) | Ancho de Banda $B_j$ (TB/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T1 — Hot** | NVMe / S3 Standard | 1.2 | 23.0 | 0.50 | 0.05 | 0.050 |
| **T2 — Warm** | S3 Infrequent Access | 2.5 | 12.5 | 10.00 | 0.50 | 0.020 |
| **T3 — Cold** | S3 Glacier Archive | 10.0 | 3.6 | 30.00 | 5.00 | 0.005 |

### 1.2 Particiones de Telemetría ($N = 5$, Flota de 5.000 Turbinas)

| Partición ($i$) | Antigüedad / Uso Operativo | Volumen $D_i$ (TB/mes) | Frecuencia $f_i$ (lect./mes) | SLA Máximo $T_i$ (s) | Tiempo Mín. Hot $L_1 + D_i/B_1$ (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | Tiempo Real (0–24 h) | 0.5 | 60.0 | 15.0 | 10.05 |
| **P2** | Operativo (1–3 días) | 1.0 | 30.0 | 35.0 | 20.05 |
| **P3** | Diagnóstico Semanal (3–7 días) | 1.5 | 12.0 | 100.0 | 30.05 |
| **P4** | Tendencias Mensuales (1–4 sem.) | 3.0 | 4.0 | 250.0 | 60.05 |
| **P5** | Archivo Histórico (> 1 mes) | 4.0 | 0.1 | 1500.0 | 80.05 |
| **Total** | **Flota completa (5.000 turbinas)** | **10.0** | — | — | — |

### 1.3 Verificación de Viabilidad Teórica (Sección 8.1)

1. **Viabilidad de capacidad global**: Con el factor máximo de compresión empírico $r_{\max} = 5.5648$ (Zstd nivel 19), el volumen mínimo comprimido de los $10.0\text{ TB/mes}$ es:
   $$\sum_{i=1}^{5} \frac{D_i}{r_{\max}} = \frac{10.0}{5.5648} = 1.80\text{ TB} \;\le\; \sum_{j=1}^{3} S_j = 13.70\text{ TB}.$$
2. **Viabilidad estricta de SLA por partición**: Para todas las particiones se cumple $T_i > L_1 + D_i / B_1$ con margen positivo (*Slater*), garantizando que el dominio factible es no vacío y compacto.

---

## 2. Análisis de NASA CMAPSS y Escalado Sintético a 10 TB/mes

Se utilizó el conjunto **NASA CMAPSS (`train_FD001.txt`)**, que contiene **20.631 registros** y **26 columnas** (`unit_number`, `time_cycles`, 3 parámetros operacionales y **21 sensores físicos**) correspondientes a 100 motores turbofán (entre 128 y 362 ciclos por motor, media 206.31 ciclos).

- **Análisis de los 21 sensores** ([`results/sensor_analysis.csv`](../results/sensor_analysis.csv)):
  - **6 sensores constantes** ($\sigma < 10^{-6}$): `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18` y `sensor_19`. En formato columnar Parquet estos canales alcanzan compresión casi total.
  - **15 sensores dinámicos**: presentan variabilidad real de degradación térmica y mecánica, destacando por coeficiente de variación `sensor_4` ($\mathrm{CV}=0.639\%$, $\mu=1408.93$, $\sigma=9.00$) y `sensor_11` ($\mathrm{CV}=0.562\%$, $\mu=47.54$, $\sigma=0.267$).
- **Escalado sintético a escala industrial (10 TB/mes)**:
  - Cada fila de 26 variables numéricas de 64 bits ocupa **208 bytes/fila** en memoria bruta ($4.29\text{ MB}$ para `FD001`).
  - Alcanzar $10\text{ TB/mes}$ ($10^{13}\text{ bytes}$) equivale a **$4.808 \times 10^{10}$ filas/mes** en toda la flota de **5.000 turbinas**, es decir, **$9.615 \times 10^{6}$ filas/turbina/mes** (equivalente a una frecuencia de muestreo continua de **$\approx 3.71\text{ Hz}$** por turbina durante 30 días).
  - Para las pruebas de compresión reproducibles se generó una muestra sintética escalada $5\times$ (`103.155` filas, equivalente a 500 turbinas, $\approx 21.47\text{ MB}$ en Parquet sin comprimir) añadiendo perturbación gaussiana realista ($\sigma_{\text{ruido}} = 0.05\,\sigma_k$, redondeada a 4 decimales) sobre los 15 sensores dinámicos para evitar deduplicación trivial entre copias.

![Análisis de sensores CMAPSS y perfil de particiones](../results/figures/fig1_sensor_analysis.png)

---

## 3. Pruebas de Compresión en Apache Parquet (`pyarrow.parquet`)

Se escribieron 22 ficheros Parquet reales (`use_dictionary=False`) cubriendo **NONE**, **LZ4**, **SNAPPY** y **ZSTD (niveles 1 a 19)**. Para aislar la latencia de descompresión se realizaron 7 lecturas monohilo (`use_threads=False`) tras calentamiento, tomando la mediana. El coste computacional relativo se calculó amortizando 1 escritura cada 100 lecturas de ciclo de vida ($\text{CPU}_{\text{amort}} = \text{CPU}_{\text{lectura}} + \text{CPU}_{\text{escritura}}/100$).

La tabla siguiente resume las configuraciones clave (la tabla completa de 22 filas se encuentra en [`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv)):

| Configuración | Tamaño (MB) | Ratio $r$ | CPU Escritura (ms) | Lectura Mediana (ms) | Factor CPU Rel. | Factor Lectura Rel. | Frontera Pareto (CPU / Lect.) |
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

**Hallazgo empírico clave**: `LZ4` domina estrictamente a `SNAPPY` tanto en ratio ($2.708$ frente a $2.381$) como en velocidad de lectura ($5.026\text{ ms}$ frente a $7.267\text{ ms}$). Asimismo, los niveles bajos de Zstd (`ZSTD_1`–`ZSTD_5`) quedan dominados en latencia de descompresión por niveles intermedios/altos (`ZSTD_11`, `ZSTD_18`–`ZSTD_19`), mientras que el coste de CPU de compresión crece de forma muy pronunciada a partir de `ZSTD_16` ($669.5\text{ ms}$ hasta $1226.3\text{ ms}$ en `ZSTD_19`).

---

## 4. Ajuste Empírico de $\alpha$ y $\beta$ (`scipy.optimize.curve_fit`)

El modelo de optimización emplea las funciones de penalización cuadráticas $1 + \alpha(r - 1)^2$ y $1 + \beta(r - 1)^2$ como envolvente continua sobre decisiones operativas racionales. Por ello, el ajuste mediante `scipy.optimize.curve_fit` se realiza sobre la **frontera Pareto-eficiente** de códecs (aquellos que no están dominados por otro códec con mayor ratio y menor coste/tiempo simultáneamente), excluyendo configuraciones dominadas como `SNAPPY` o `ZSTD_1`–`ZSTD_5`:

- **Coeficiente de penalización de coste CPU ($\alpha$)**: ajustado sobre los $n = 11$ puntos Pareto-eficientes de coste CPU:
  $$\alpha = 0.1666 \pm 0.0142 \quad (R^2 = 0.7364,\; \mathrm{RMSE} = 0.7462).$$
- **Coeficiente de penalización de latencia de descompresión ($\beta$)**: ajustado sobre los $n = 5$ puntos Pareto-eficientes de lectura (`NONE`, `LZ4`, `ZSTD_11`, `ZSTD_18`, `ZSTD_19`):
  $$\beta = 0.0923 \pm 0.0013 \quad (R^2 = 0.9976,\; \mathrm{RMSE} = 0.0413).$$
- **Límite técnico de compresión**: $r_{\max} = 5.5648$ (`ZSTD_19`).

*(Como referencia de sensibilidad, si se ajustan las 22 configuraciones sin filtrar códecs dominados, los valores resultantes son $\alpha_{\text{all}} = 0.1590$ con $R^2=0.5729$ y $\beta_{\text{all}} = 0.1112$ con $R^2=0.0691$, confirmando la necesidad de filtrar la frontera eficiente para representar fielmente el compromiso real).*

![Ajuste empírico de alpha y beta sobre Apache Parquet](../results/figures/fig2_parquet_calibration.png)

---

## 5. Uso para la Persona 2 (Optimización Numérica)

Todos los parámetros calibrados y la tabla discreta de proyección de códecs quedan listos para importarse directamente desde [`config_params.py`](../config_params.py):

```python
import config_params as cp

# Vectores del sistema (unidades homogéneas: TB, TB/s, s, EUR)
D, f, T = cp.D, cp.f, cp.T
S, c_stor, c_acc, L, B = cp.S, cp.c_stor, cp.c_acc, cp.L, cp.B
alpha, beta, r_max = cp.ALPHA, cp.BETA, cp.R_MAX

# Proyectar una solución continua r_ij* al códec Parquet real más cercano
codec_real = cp.project_r_to_codec(3.0)
```
