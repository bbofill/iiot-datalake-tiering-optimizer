# Experimentación, Análisis de Sensibilidad y Discusión (*Resultats i Discussió*)

> **Entregable de la Persona 3** (relevo directo hacia la **Persona 4** para la integración del bloque completo de *Resultats i Discussió* en el Informe Final y la Presentación Final).  
> Módulo experimental: [`src/experiments.py`](../src/experiments.py) · Script reproducible: [`src/persona3_run_experiments.py`](../src/persona3_run_experiments.py) · Datos y resúmenes: [`results/persona3_baselines_comparison.csv`](../results/persona3_baselines_comparison.csv), [`results/persona3_discrete_refinement.json`](../results/persona3_discrete_refinement.json), [`results/persona3_summary.json`](../results/persona3_summary.json).

---

## 1. Evaluación de Escenarios Base (*Baselines*) y Ahorro Económico Real

Para cuantificar el valor económico y operativo del modelo de optimización biconvexo ($C^* = 183.41\text{ €/mes}$ para los $10.0\text{ TB/mes}$ de telemetría de las $5\,000$ turbinas), se han evaluado ocho estrategias no optimizadas o parcialmente optimizadas en [`src/experiments.py`](../src/experiments.py), comprobando tanto su desglose de factura mensual (almacenamiento frente a acceso/CPU) como el cumplimiento estricto de capacidades físicas ($S_j$) y tiempos máximos de respuesta SLA ($T_i$).

### 1.1 Comparativa Cuantitativa: Óptimo frente a *Baselines*

La tabla siguiente resume todos los escenarios evaluados sobre el mismo sistema calibrado ([`results/persona3_baselines_comparison.csv`](../results/persona3_baselines_comparison.csv)):

| Escenario / Estrategia | Alm. (€/mes) | Acceso + CPU (€/mes) | Coste Total (€/mes) | Ahorro de $C^*$ (%) | ¿Factible? | Incumplimientos Operativos (Capacidad / SLA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B1` · 100% Hot sin comprimir (`NONE`, $r=1$)** | `230.00` | `45.20` | `275.20` | **`-33.35%`** (`-91.79 €`) | **No** | Desborda capacidad Hot `T1` en **`+8.80 TB`** ($10.0 > 1.2\text{ TB}$) |
| **`B2` · 100% Hot compresión máx. (`ZSTD_19`)** | `41.33` | `202.11` | `243.44` | **`-24.66%`** (`-60.03 €`) | **No** | Desborda `T1` (`+0.60 TB`) y viola SLA `P1` (`+14.3 s`) y `P2` (`+23.5 s`) |
| **`B3` · 100% Warm sin comprimir (`NONE`, $r=1$)** | `125.00` | `904.00` | `1,029.00` | **`-82.18%`** (`-845.59 €`) | **No** | Desborda `T2` (`+7.50 TB`) y viola SLA `P1` (`+10.5 s`) y `P2` (`+15.5 s`) |
| **`B4` · 100% Cold sin comprimir (`NONE`, $r=1$)** | `36.00` | `2,712.00` | `2,748.00` | **`-93.33%`** (`-2,564.59 €`) | **No** | Viola 4 de 5 SLAs: `P1` (`+90 s`), `P2` (`+170 s`), `P3` (`+205 s`), `P4` (`+355 s`) |
| **`B5` · 100% Cold compresión máx. (`ZSTD_19`)** | `6.47` | `12,126.74` | `12,133.21` | **`-98.49%`** (`-11,949.80 €`) | **No** | Viola **los 5 SLAs** (lectura `P4` en `1,759 s > 250 s`; `P5` en `2,344 s > 1,500 s`) |
| **`B6` · *Tiering* estático por edad sin comprimir** | `81.53` | `611.50` | `693.03` | **`-73.54%`** (`-509.62 €`) | **No** | Respeta $S_j$, pero el desborde de `P4` a Cold viola SLA `P4` (`+248.9 s`) |
| **`B7a` · *Tiering* LP con códec único `SNAPPY`** | `51.63` | `245.31` | `296.94` | **`-38.23%`** (`-113.53 €`) | **Sí** | Cumple todas las restricciones ($S_j$ y $T_i$) |
| **`B7b` · *Tiering* LP con códec único `LZ4`** | `44.88` | `240.74` | `285.62` | **`-35.79%`** (`-102.21 €`) | **Sí** | **Mejor política de códec único factible** (cumple $S_j$ y $T_i$) |
| **`OPT-Disc` · Óptimo Discreto SLA-Safe (MILP)** | `40.98` | `148.53` | **`189.50`** | *(+3.32% vs. $C^*$)* | **Sí** | Cumple 100% capacidad y SLAs con códecs Parquet reales |
| **`OPT-Cont` · Óptimo Global Continuo ($C^*$)** | **`37.04`** | **`146.36`** | **`183.41`** | *Referencia* | **Sí** | Óptimo global certificado ($\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$) |

![Comparativa de factura mensual y cumplimiento de restricciones entre Óptimo y Baselines](../results/figures/fig5_baselines_monthly_bill.png)

### 1.2 Hallazgos Económicos y Operativos de los *Baselines*

1. **Inviabilidad estructural del Data Lake sin compresión ($r = 1$)**: Ninguna política sin compresión (`NONE`), ni siquiera optimizando libremente el reparto $x_{ij}$ mediante Programación Lineal (`HiGHS Status: Infeasible`), puede satisfacer simultáneamente las cuotas físicas $S_j$ y los SLAs $T_i$. Al ocupar $10.0\text{ TB}$ físicos, las capas rápidas `Hot` ($1.2\text{ TB}$) y `Warm` ($2.5\text{ TB}$) solo alojan $3.7\text{ TB}$, forzando al menos $2.3\text{ TB}$ de `P1–P4` hacia `Cold` (`Glacier`), cuyo ancho de banda reducido ($B_3 = 0.005\text{ TB/s}$) provoca violaciones severas de SLA ($498.95\text{ s} > 250\text{ s}$ en `P4`).
2. **La trampa FinOps del archivado masivo en frío (`100% Cold`)**: Aunque archivar los $10\text{ TB}$ en `Cold` reduce el coste puro de disco a solo $36.00\text{ €/mes}$ (o $6.47\text{ €/mes}$ con `ZSTD_19`), las tarifas de recuperación ($c_3^{\text{acc}} = 30.0\text{ €/TB}$) multiplicadas por la frecuencia de consulta de las particiones operativas disparan la factura hasta **$2\,748.00\text{ €/mes}$** ($15.0\times$ más caro que $C^*$) y hasta **$12\,133.21\text{ €/mes}$** si además se aplica compresión máxima, incumpliendo todos los SLAs de planta.
3. **Ahorro real frente a arquitecturas viables de códec corporativo único**: Al evaluar mediante Programación Lineal los 22 códecs de Parquet aplicados de forma uniforme a todo el Data Lake, **únicamente `LZ4` ($r = 2.708$) y `SNAPPY` ($r = 2.381$) resultan globalmente factibles** (códecs con $r \ge 3.36$ violan el SLA de `P1` o `P2`, y `NONE` desborda las capas rápidas). Frente a la mejor arquitectura factible de códec único (`Tiering LP + LZ4`, $285.62\text{ €/mes}$), la optimización conjunta de asignación y compresión por partición ($C^* = 183.41\text{ €/mes}$) logra un **ahorro neto real del $35.79\%$ ($102.21\text{ €/mes}$, o $1\,226.57\text{ €/año}$)**. Frente a un Data Lake `100% Hot` sin límite de cuota ($275.20\text{ €/mes}$), el ahorro es del **$33.35\%$ ($91.79\text{ €/mes}$)** utilizando $8.3\times$ menos espacio SSD/NVMe ($1.20\text{ TB}$ frente a $10.00\text{ TB}$).

---

## 2. Distribución Óptima por Capa y Refinamiento Práctico de Discretización Parquet

En la solución óptima continua $(x^*, r^*)$, la compresión selectiva actúa como un **multiplicador virtual de capacidad** sobre la capa `Hot`:
- **T1 (`Hot`, $S_1 = 1.20\text{ TB}$)**: aloja el $100\%$ de `P1`, `P2`, `P3` y el $92.07\%$ de `P4`, concentrando **$5.762\text{ TB}$ brutos** ($57.6\%$ de toda la telemetría mensual) comprimidos en exactamente **$1.200\text{ TB}$ físicos** (factor efectivo $4.80\times$), con compresión creciente según disminuye la urgencia de lectura ($r_{1,1}^* = 3.21 \to r_{2,1}^* = 3.85 \to r_{3,1}^* = 5.21 \to r_{4,1}^* = 5.56$).
- **T2 (`Warm`, $S_2 = 2.50\text{ TB}$)**: actúa como válvula de amortiguación para los **$0.238\text{ TB}$ brutos** restantes de `P4` ($7.93\%$), aplicando baja compresión ($r_{4,2}^* = 1.45$, $0.164\text{ TB}$ físicos, $6.57\%$ de uso) porque en `Warm` la tarifa de lectura ($10.0\text{ €/TB}$) penaliza el sobrecoste CPU más que el disco ($12.5\text{ €/TB·mes}$) y existe capacidad sobrante ($\lambda_2^* = 0$).
- **T3 (`Cold`, $S_3 = 10.00\text{ TB}$)**: recibe el $100\%$ del archivo histórico `P5` (**$4.000\text{ TB}$ brutos** $\to$ **$2.053\text{ TB}$ físicos** con $r_{5,3}^* = 1.95$, $20.53\%$ de uso), dado que su frecuencia de auditoría/reentrenamiento es mínima ($f_5 = 0.1\text{ lect./mes}$).

### 2.1 Refinamiento Algorítmico (`MILP SLA-Safe`): Corrección de la Proyección Discreta

Al inspeccionar la proyección discreta ingenua (`cp.project_r_to_codec`, redondeo por distancia euclídea simple $|r_k - r_{ij}^*|$) reportada al final del Paso 2, se detectó una discrepancia operativa crítica:
- En `P2` (cuyo SLA está saturado al $100\%$ en el óptimo continuo: $35.000\text{ s} / 35.0\text{ s}$ con $r_{2,1}^* = 3.8455$), redondear al códec más cercano asigna `ZSTD_2` ($r = 4.3158 > r_{2,1}^*$), lo que eleva la latencia de lectura a **$40.351\text{ s}$**, provocando una **violación de SLA de $+5.351\text{ s}$ ($115.3\%$ del límite)** (además de una ligera violación de $+0.17\text{ s}$ en `P1` al redondear $3.2128 \to 3.3625$).
- Si simplemente se redondeara `P2` hacia abajo (`ZSTD_1`, $r = 3.3625$) manteniendo fijo $x^*$, el volumen físico ocupado en `Hot` subiría de $1.200\text{ TB}$ a $1.249\text{ TB}$, violando entonces la capacidad $S_1 = 1.20\text{ TB}$.

Para resolver de forma exacta este acoplamiento entre discretización de códecs y capacidad física, en [`src/experiments.py`](../src/experiments.py) (`solve_discrete_parquet_milp`) se implementó un **refinamiento de Programación Lineal Entera Mixta (`MILP SLA-Safe` con `scipy.optimize.milp`)** que selecciona exactamente un códec real del catálogo `pyarrow` por par $(i, j)$ y reajusta simultáneamente las fracciones $x_{ij}$ garantizando el $100\%$ de cumplimiento de capacidad y SLAs ([`results/persona3_discrete_refinement.json`](../results/persona3_discrete_refinement.json)):

| Método de Proyección a Apache Parquet | P1 (`T1`) | P2 (`T1`) | P3 (`T1`) | P4 (`T1` / `T2`) | P5 (`T3`) | Coste Modelo (€/mes) | Coste Empírico `pyarrow` (€/mes) | Máx. Violación SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Continuo Teórico ($C^*$)** | `r=3.21` | `r=3.85` | `r=5.21` | `92.1% r=5.56` / `7.9% r=1.45` | `r=1.95` | **`183.41`** | — | `0.000 s` (Cumple) |
| **Redondeo Ingenuo (Paso 2)** | `ZSTD_1` | `ZSTD_2` | `ZSTD_13` | `92.1% ZSTD_19` / `7.9% NONE` | `SNAPPY` | `192.83` | `238.16` | **`+5.351 s` (Infactible)** |
| **Refinamiento `MILP SLA-Safe` (22 códecs)** | `LZ4` | `ZSTD_1` | `ZSTD_16` | `80.5% ZSTD_19` / `19.5% NONE` | `SNAPPY` | **`189.50`** | `228.62` | **`0.000 s` (Cumple)** |
| **Refinamiento `MILP Pareto-Estricto` (5 códecs)** | `LZ4` | `LZ4` | `ZSTD_11` | `66.6% ZSTD_19` / `33.4% NONE` | `LZ4` | `201.59` | **`193.04`** | **`0.000 s` (Cumple)** |

**Doble hallazgo del refinamiento**:
1. Bajo la envolvente cuadrática del modelo, `MILP SLA-Safe` elimina por completo la violación de SLA **y además reduce el coste respecto al redondeo ingenuo** ($189.50\text{ €/mes}$ frente a $192.83\text{ €/mes}$, a solo $+3.32\%$ de la cota continua ideal $C^*$), desplazando suavemente un $11.6\%$ adicional de `P4` hacia `Warm` para absorber la menor compresión segura de `P1` (`LZ4`) y `P2` (`ZSTD_1`).
2. Al evaluar las soluciones discretas directamente contra los tiempos y consumos de CPU reales medidos en `pyarrow` ([`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv)), restringir el `MILP` a los **5 códecs Pareto-estrictos** (`NONE`, `LZ4`, `ZSTD_11`, `ZSTD_18`, `ZSTD_19`) evita códecs empíricamente dominados como `ZSTD_1` y `SNAPPY` (cuya latencia real en `pyarrow` queda por encima de la envolvente cuadrática), reduciendo la factura empírica real de $228.62\text{ €/mes}$ a **$193.04\text{ €/mes}$** con **$0.000\text{ s}$ de violación SLA tanto teórica como empírica**.

![Distribución de datos por capa y refinamiento práctico de discretización Parquet](../results/figures/fig6_tier_distribution_discrete_refinement.png)

---

## 3. Análisis de Sensibilidad Paramétrica: Capacidad $S_1$ y Límites SLA $T_i$

Utilizando el *solver* multi-start con validación KKT de la Persona 2 (`solve_datalake_optimization`), se ejecutaron barridos paramétricos unidimensionales y bidimensionales variando la capacidad rápida $S_1$ y el rigor de los acuerdos de nivel de servicio $T_i$.

### 3.1 Sensibilidad respecto a la Capacidad de la Capa Rápida $S_1$ (`Hot`)

El barrido sobre $S_1 \in [0.30, 3.50]\text{ TB}$ ([`results/persona3_sensitivity_s1.csv`](../results/persona3_sensitivity_s1.csv)) revela **cinco regímenes estructurales bien diferenciados**, gobernados por la activación y desactivación de los multiplicadores de Lagrange:

| Régimen de Infraestructura ($S_1$) | Rango de $S_1$ (TB) | Coste $C^*(S_1)$ (€/mes) | Precios Sombra Activos ($\lambda_j^*, \mu_i^*$) | Comportamiento Físico del Data Lake |
| :--- | :---: | :---: | :---: | :--- |
| **R0 · Infactibilidad Física** | $S_1 < 0.373$ | *Infactible* | — | Ni siquiera `P1` y `P2` caben en `Hot+Warm` cumpliendo $T_1=15\text{ s}$ y $T_2=35\text{ s}$. |
| **R1 · Colapso Doble (`Hot`+`Warm` llenos)** | $[0.373,\; 0.58]$ | `520.30` $\to$ `349.40` | $\lambda_1^* \in [582, 3294]$, $\lambda_2^* \in [5, 59]$, $\mu_1^*, \mu_2^* > 0$ | Ambas capas rápidas saturadas al $100\%$; `P1` y `P2` forzadas a desbordar parcialmente a `Warm` al límite de su SLA. |
| **R2 · Meseta Afín de Desborde `P4`** | $[0.75,\; 1.29]$ | `275.80` $\to$ `165.40` | **$\lambda_1^* = 205.31\text{ €/TB·mes}$ (constante)**, $\mu_2^* = 0.116$ | *(Incluye el punto base $S_1=1.20$)* Cada $+0.1\text{ TB}$ en `Hot` rescata exactamente $0.556\text{ TB}$ brutos de `P4` desde `Warm`, reduciendo $C^*$ linealmente en $-20.53\text{ €/mes}$. |
| **R3 · Descompresión Interna en `Hot`** | $[1.30,\; 2.04]$ | `164.77` $\to$ `131.45` | $\lambda_1^*$ cae de `147.60` $\to$ `5.23`, **$\mu_i^* = 0$** | `Warm` queda vacío ($0\text{ TB}$); ampliar $S_1$ relaja la sobrecompresión en `Hot` (elimina el cuello SLA $\mu_2^*=0$ desde $S_1 \ge 1.30\text{ TB}$). |
| **R4 · Migración de `P5` y Holgura Total** | $[2.05,\; 3.50]$ | `131.40` $\to$ **`127.40`** | $\lambda_1^* = 5.23$ hasta $2.88\text{ TB}$; luego **$\lambda_1^* = 0$** | `Hot` absorbe también el histórico `P5` desde `Cold`; a partir de **$S_1 \ge 2.882\text{ TB}$** sobra capacidad física y la factura alcanza su suelo absoluto ($127.40\text{ €/mes}$). |

**Recomendación directa de dimensionamiento FinOps**: el diseño nominal ($S_1 = 1.20\text{ TB}$) se encuentra justo al final de la rampa de máximo retorno marginal ($\lambda_1^* = 205.31\text{ €/TB·mes}$). Ampliar apenas **$+0.20\text{ TB}$ la cuota `Hot` (hasta $S_1 = 1.40\text{ TB}$)** reduce la factura mensual de $183.41\text{ €}$ a **$153.18\text{ €/mes}$ (`-16.48%` adicional)**, vacía por completo la capa `Warm` y desactiva el cuello de botella de latencia en `P2` ($\mu_2^* \to 0$). A partir de $S_1 > 1.80\text{ TB}$ aparecen fuertes rendimientos decrecientes ($\lambda_1^* < 21.3\text{ €/TB·mes}$).

![Sensibilidad paramétrica respecto a la capacidad de la capa rápida S1](../results/figures/fig7_sensitivity_s1_capacity.png)

### 3.2 Sensibilidad respecto a los Acuerdos de Nivel de Servicio ($T_2$ y Factor Global $\tau$)

Se realizaron dos barridos complementarios sobre los límites de tiempo ([`results/persona3_sensitivity_t2.csv`](../results/persona3_sensitivity_t2.csv) y [`results/persona3_sensitivity_sla_global.csv`](../results/persona3_sensitivity_sla_global.csv)): (A) variación individual del único SLA activo en el diseño base ($T_2$ de la partición operativa `P2`, nominal $35.0\text{ s}$) y (B) escalado uniforme de todos los SLAs mediante $T_i(\tau) = \tau \, T_{i,\text{base}}$.

1. **Asimetría extrema entre endurecer y relajar SLAs**:
   - **Relajación ($\tau > 1.00$ o $T_2 > 35.0\text{ s}$)**: flexibilizar $T_2$ por encima de **$36.02\text{ s}$** ($\tau \ge 1.03$) desactiva por completo la restricción de latencia ($\mu_2^* = 0$, permitiendo que $r_{2,1}^*$ alcance su equilibrio puramente económico $r_{2,1}^{\text{econ}} = 3.9410$), pero **solo ahorra $0.058\text{ €/mes}$** ($183.409 \to 183.351\text{ €/mes}$). Incluso duplicando todos los tiempos límite ($\tau = 2.00$), el ahorro es idéntico ($0.058\text{ €/mes}$), demostrando que en el punto nominal el sistema está limitado por **capacidad física ($S_1$)** y no por tiempos de respuesta.
   - **Endurecimiento ($\tau < 1.00$ o $T_2 \to 20.05\text{ s}$)**: exigir tiempos más estrictos dispara exponencialmente el sobrecoste y los precios sombra. Al reducir el margen global al $\mathbf{80\%}$ ($\tau = 0.80$: $T_1 = 12\text{ s}, T_2 = 28\text{ s}$), se activa simultáneamente el cuello de botella de tiempo real `P1` ($\mu_1^* = 4.36\text{ €/s·mes}$, $\mu_2^* = 1.80\text{ €/s·mes}$) y el coste sube a $192.85\text{ €/mes}$. Al $\mathbf{70\%}$ ($\tau = 0.70$: $T_1 = 10.5\text{ s}$), se activa una **cascada triple** ($\mu_1^* = 28.00$, $\mu_2^* = 4.76$, $\mu_3^* = 0.17\text{ €/s·mes}$) elevando el coste a **$220.64\text{ €/mes}$ (`+20.3%`)**, antes de alcanzar el muro físico de inviabilidad en **$\tau_{\min} = 10.05 / 15.0 = 0.670$ ($67.0\%$)** impuesto por la partición `P1`.
   - De igual modo, al acercar $T_2$ a su límite físico en `Hot` sin compresión ($L_1 + D_2/B_1 = 20.05\text{ s}$), $\mu_2^*$ escala cuatro órdenes de magnitud (desde $0.116\text{ €/s·mes}$ en $35\text{ s}$ hasta **$703.46\text{ €/s·mes}$** en $20.1\text{ s}$, con $C^* = 328.33\text{ €/mes}$) porque `P2` se ve obligada a descomprimirse ($r_{2,1}^* = 1.165 \approx 1$), consumiendo $0.86\text{ TB}$ de los $1.20\text{ TB}$ de `Hot` y expulsando toda la partición `P4` hacia `Warm`.

2. **Superficie conjunta FinOps $C^*(S_1, \tau)$** ([`results/persona3_sensitivity_joint_grid.csv`](../results/persona3_sensitivity_joint_grid.csv)): el mapa bidimensional confirma que cuando $S_1 \ge 1.50\text{ TB}$ el coste es prácticamente insensible a los SLAs entre $\tau = 80\%$ y $\tau = 160\%$ ($145.98\text{ €/mes}$ constantes), mientras que con capacidad `Hot` restringida ($S_1 \le 0.80\text{ TB}$) endurecer un $20\%$ los SLAs puede volver el sistema directamente infactible (`INF` para $S_1 \le 0.60\text{ TB}, \tau = 70\%$).

![Sensibilidad de SLAs y superficie conjunta FinOps](../results/figures/fig8_sensitivity_sla_finops.png)

---

## 4. Contraste Teoría vs. Práctica y Refinamientos Documentados

Al contrastar las predicciones teóricas formuladas en la memoria de mitad de curso (Secciones 5–8) con la implementación empírica y numérica completa (Pasos 1–3), se obtienen cinco conclusiones fundamentales de ingeniería y modelado:

### 4.1 Predicciones Teóricas Confirmadas Experimentalmente

1. **Biconvexidad y existencia real de mínimos locales (Sección 5)**: La teoría predijo que los términos bilineales/acoplados $x_{ij}/r_{ij}$ y $x_{ij}(r_{ij}-1)^2$ harían la Hessiana conjunta indefinida, exigiendo *multi-start*. En la práctica, tanto `SLSQP` (`2/10` ejecuciones atrapadas en $184.59\text{ €/mes}$) como el algoritmo de primer orden `AL-PGD` (`6/10` ejecuciones en mínimos locales de hasta $192.01\text{ €/mes}$) confirmaron empíricamente la no-convexidad conjunta, mientras que `trust-constr` + *multi-start* y la cota inferior dual Lagrangiana ($\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$) permitieron certificar el óptimo global exacto.
2. **Equilibrio marginal de compresión y precios sombra FinOps (Secciones 6 y 7)**: La Ecuación (10) de equilibrio interior entre ahorro físico y penalización CPU/SLA se cumple con error $< 1.4 \times 10^{-6}$ en todos los pares activos interiores, y la derivada de la curva empírica $C^*(S_1)$ coincide exactamente con $-\lambda_1^* = -205.31\text{ €/TB·mes}$ a lo largo de toda la meseta afín $S_1 \in [0.75, 1.29]\text{ TB}$ (Figura 7A).

### 4.2 Discrepancias Teoría vs. Práctica y Refinamientos Aplicados

Durante la transición del modelo matemático idealizado al código sobre datos reales `NASA CMAPSS` y `pyarrow`, surgieron **cuatro discrepancias prácticas** que requirieron refinamientos explícitos en el proyecto:

| Aspecto Evaluado | Expectativa Teórica (Mitad de Curso) | Hallazgo Empírico / Práctico | Refinamiento Aplicado en el Código Final |
| :--- | :--- | :--- | :--- |
| **1. Monotonía de códecs Parquet** | Se asumía que mayor ratio $r$ implica siempre mayor tiempo de lectura y CPU monótonos. | En `pyarrow`, `LZ4` domina estrictamente a `SNAPPY` y `ZSTD_11` descomprime más rápido ($10.7\text{ ms}$) que `ZSTD_1` ($14.0\text{ ms}$); el ajuste bruto sobre los 22 códecs daba $R_\beta^2 = 0.069$. | **Filtrado de Frontera de Pareto** en [`persona1_data_calibration.py`](../persona1_data_calibration.py) antes de `curve_fit`, elevando el ajuste de latencia a $R_\beta^2 = 0.9976$ y representando solo decisiones operativas racionales. |
| **2. Escalado numérico en *solvers* NLP** | Las ecuaciones canónicas (1)–(5) son directamente resolubles por `SLSQP`. | Las cinco órdenes de magnitud entre $S_1 = 1.2$ y $T_5 = 1\,500$ provocaban fallos de búsqueda lineal (`Positive directional derivative`) en `SLSQP`. | **Adimensionalización de restricciones** ($g_j^{\text{cap}}/S_j$, $g_i^{\text{lat}}/T_i$, $C/100$) y Jacobianos analíticos exactos en [`src/model.py`](../src/model.py), logrando `10/10` convergencias y desescalado exacto de duales. |
| **3. Condición suficiente vs. necesaria de viabilidad** | La Sección 8.1 estableció $\sum S_j \ge \sum D_i/r_{\max}$ ($13.70 \ge 1.80\text{ TB}$) y $T_i \ge L_1 + D_i/B_1$ como condiciones de viabilidad. | Dichas condiciones son **necesarias pero no suficientes**: para $S_1 \in [0.0, 0.373)\text{ TB}$ ambas se cumplen holgadamente, pero el problema es **infactible** por el acoplamiento entre $S_1$ y los SLAs de `P1`/`P2`. | **Búsqueda por bisección de frontera acoplada** (`find_exact_s1_feasibility_threshold` en [`src/experiments.py`](../src/experiments.py)), determinando el umbral real exacto $S_{1,\min} = 0.3731\text{ TB}$. |
| **4. Proyección continua $\to$ discreta** | La Sección 8.2 proponía proyectar cada $r_{ij}^*$ al códec discreto más cercano $\arg\min |r_k - r_{ij}^*|$. | Cuando una restricción SLA está activa ($\mu_2^* > 0$), redondear hacia arriba (`3.85` $\to$ `ZSTD_2` `4.32`) **viola el SLA** en $+5.35\text{ s}$, y redondear hacia abajo con $x^*$ fijo viola $S_1$. | **Refinamiento `MILP SLA-Safe` y `MILP Pareto-Estricto`** (`solve_discrete_parquet_milp` en [`src/experiments.py`](../src/experiments.py)), garantizando $0.0\text{ s}$ de violación SLA y reduciendo el coste discreto a $189.50\text{ €/mes}$ ($193.04\text{ €/mes}$ empíricos reales). |

---

## 5. Guía de Integración Rápida para la Persona 4 (*Informe Final y Presentación*)

Todos los artefactos del bloque **Resultats i Discussió** quedan generados, verificados y listos en el repositorio para su integración directa:

1. **Texto estructurado**: Este documento ([`docs/persona3_resultados_sensibilidad_discusion.md`](persona3_resultados_sensibilidad_discusion.md)) contiene la redacción completa con notación y unidades $100\%$ homogéneas respecto a la memoria de mitad de curso y los entregables de las Personas 1 y 2 (`TB`, `TB/s`, `s`, `€/mes`, `€/TB·mes`, `€/s·mes`).
2. **Catálogo completo de figuras en alta resolución (`300 DPI`) en [`results/figures/`](../results/figures/)**:
   - *De Persona 1*: [`fig1_sensor_analysis.png`](../results/figures/fig1_sensor_analysis.png) y [`fig2_parquet_calibration.png`](../results/figures/fig2_parquet_calibration.png).
   - *De Persona 2*: [`fig3_solver_convergence_multistart.png`](../results/figures/fig3_solver_convergence_multistart.png) y [`fig4_optimal_allocation_kkt.png`](../results/figures/fig4_optimal_allocation_kkt.png).
   - *De Persona 3 (nuevas)*:
     - [`fig5_baselines_monthly_bill.png`](../results/figures/fig5_baselines_monthly_bill.png): Comparativa de factura mensual desglosada y mapa de cumplimiento Capacidad/SLA (*Óptimo vs. Baselines*).
     - [`fig6_tier_distribution_discrete_refinement.png`](../results/figures/fig6_tier_distribution_discrete_refinement.png): Distribución de volumen bruto vs. físico comprimido por capa y corrección `MILP SLA-Safe` de la discretización Parquet.
     - [`fig7_sensitivity_s1_capacity.png`](../results/figures/fig7_sensitivity_s1_capacity.png): Curva de sensibilidad $C^*(S_1)$, tangente KKT $-\lambda_1^*$ y transición de regímenes de almacenamiento.
     - [`fig8_sensitivity_sla_finops.png`](../results/figures/fig8_sensitivity_sla_finops.png): Sensibilidad del SLA activo $T_2$, cascada de multiplicadores $\mu_i^*(\tau)$ y superficie conjunta FinOps $C^*(S_1, \tau)$.
3. **Tablas exportadas en CSV/JSON en [`results/`](../results/)**:
   - [`persona3_baselines_comparison.csv`](../results/persona3_baselines_comparison.csv)
   - [`persona3_discrete_refinement.json`](../results/persona3_discrete_refinement.json)
   - [`persona3_sensitivity_s1.csv`](../results/persona3_sensitivity_s1.csv)
   - [`persona3_sensitivity_sla_global.csv`](../results/persona3_sensitivity_sla_global.csv)
   - [`persona3_sensitivity_t2.csv`](../results/persona3_sensitivity_t2.csv)
   - [`persona3_sensitivity_joint_grid.csv`](../results/persona3_sensitivity_joint_grid.csv)
   - [`persona3_summary.json`](../results/persona3_summary.json)
