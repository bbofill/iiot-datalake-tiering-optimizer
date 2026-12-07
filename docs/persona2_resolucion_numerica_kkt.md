# Resolución Numérica, Validación KKT y Gradiente Descendente

> **Entregable de la Persona 2** (relevo hacia Persona 3 para experimentación/sensibilidad y Persona 4 para integración en el Informe Final).  
> Paquete modular: [`src/`](../src/__init__.py) · Script reproducible: [`src/persona2_run_optimization.py`](../src/persona2_run_optimization.py) · Resultados exportados: [`results/persona2_optimal_solution.json`](../results/persona2_optimal_solution.json).

---

## 1. Implementación del Modelo en `scipy.optimize` y Escalado Numérico

A partir de los parámetros calibrados exportados por la Persona 1 en [`config_params.py`](../config_params.py) ($N = 5$ particiones, $M = 3$ capas, $\alpha = 0.166600$, $\beta = 0.092322$, $r_{\max} = 5.564800$), se implementó la clase `DataLakeOptimizationModel` en [`src/model.py`](../src/model.py) sobre el vector de decisión $z = (\operatorname{vec}(x), \operatorname{vec}(r)) \in \mathbb{R}^{30}$, sujeto a los límites $x_{ij} \in [0, 1]$ y $r_{ij} \in [1, r_{\max}]$.

Para evitar errores de aproximación por diferencias finitas y garantizar convergencia de segundo orden:

1. **Gradientes y Jacobianos analíticos exactos**: se programaron en forma cerrada $\nabla_z C(x, r)$, la matriz constante de cobertura $A_{\text{cov}}$ ($\sum_j x_{ij} = 1$), el Jacobiano de capacidad $\nabla_z g_j^{\text{cap}}(x, r)$ y el Jacobiano de latencia SLA $\nabla_z g_i^{\text{lat}}(x, r)$. En el término $1/r_{ij}$ se incorporó una cota de seguridad numérica (`r_safe = max(r, 0.1)`) para proteger pasos intermedios fuera de caja en métodos de punto interior.
2. **Acondicionamiento y escalado adimensional**: las magnitudes brutas del problema abarcan cinco órdenes de magnitud —desde capacidades $S_1 = 1.2\text{ TB}$ hasta límites SLA $T_5 = 1\,500\text{ s}$ y costes $C \approx 183\text{ €}$. En pruebas iniciales sin escalar, `SLSQP` sufría terminaciones prematuras por error de búsqueda lineal (`Positive directional derivative for linesearch`). Al normalizar el objetivo por $C_{\text{scale}} = 100.0$ y adimensionalizar las desigualdades ($\tilde{g}_j^{\text{cap}} = g_j^{\text{cap}} / S_j \le 0$ y $\tilde{g}_i^{\text{lat}} = g_i^{\text{lat}} / T_i \le 0$), **todas las ejecuciones (`10/10`) alcanzaron convergencia exitosa** en los tres *solvers* evaluados.

---

## 2. Ejecución *Multi-Start*: `SLSQP` frente a `trust-constr`

Como se demostró en la Sección 5 de la memoria de mitad de curso, el problema conjunto en $(x, r)$ es **biconvexo** (no globalmente convexo), por lo que un optimizador local puede converger a mínimos subóptimos según el punto de partida. Para explorar la cuenca de atracción, se generaron **10 puntos iniciales reproducibles** (`seed = 42`) en [`src/solvers.py`](../src/solvers.py) mediante muestreos de Dirichlet sobre el símplex $\Delta_3^5$ para $x^{(0)}$ y uniformes en $[1, r_{\max}]$ para $r^{(0)}$.

La tabla siguiente recoge el comportamiento de `SLSQP` y `trust-constr` sobre las 10 ejecuciones idénticas (detalle completo en [`results/persona2_multistart_runs.csv`](../results/persona2_multistart_runs.csv)):

| Ejecución | `SLSQP` Coste (€/mes) | `SLSQP` Iter. / Tiempo (ms) | `trust-constr` Coste (€/mes) | `trust-constr` Iter. / Tiempo (ms) | Diagnóstico de Cuenca |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `MS_00` | `183.408679` | 32 / 11.99 | `183.408680` | 100 / 297.27 | Óptimo global en ambos |
| `MS_01` | `183.408679` | 24 / 9.14 | `183.408681` | 70 / 205.11 | Óptimo global en ambos |
| `MS_02` | `183.408679` | 27 / 9.91 | `183.408679` | 77 / 202.87 | Óptimo global en ambos |
| `MS_03` | **`184.590927`** | 27 / 10.45 | `183.408682` | 96 / 260.22 | **Mínimo local** en `SLSQP` (+1.18 €) |
| `MS_04` | `183.408679` | 32 / 11.84 | `183.408680` | 108 / 281.52 | Óptimo global en ambos |
| `MS_05` | `183.408679` | 29 / 10.59 | `183.408680` | 83 / 208.20 | Óptimo global en ambos |
| `MS_06` | `183.408679` | 30 / 11.16 | `183.408679` | 77 / 203.51 | Óptimo global en ambos |
| `MS_07` | `183.408679` | 23 / 8.70 | `183.408679` | 99 / 266.56 | Óptimo global en ambos |
| `MS_08` | `183.408679` | 21 / 7.78 | `183.408679` | 98 / 253.84 | Óptimo global en ambos |
| `MS_09` | **`184.590927`** | 27 / 10.14 | `183.408679` | 76 / 208.42 | **Mínimo local** en `SLSQP` (+1.18 €) |

- **`SLSQP`**: extremadamente rápido ($\approx 10.07\text{ ms}$ de media por arranque, $27.2$ iteraciones), alcanza el óptimo global $C^* = 183.408679\text{ €/mes}$ en **8/10 arranques**, pero queda atrapado en un **mínimo local de $184.590927\text{ €/mes}$** en `MS_03` y `MS_09` ($+1.182\text{ €/mes}$). Esto confirma experimentalmente la predicción teórica de la Sección 5 sobre la necesidad del *multi-start*.
- **`trust-constr` (con Hessiana BFGS)**: método de región de confianza y punto interior que alcanzó el óptimo global en **10/10 arranques** ($\sigma = 8.62 \times 10^{-7}\text{ €}$, $0.0$ de violación primal en el mejor punto), a costa de un mayor tiempo por ejecución ($233.54\text{ ms}$ de media, $88.4$ iteraciones). Además, proporciona directamente los multiplicadores duales de alta precisión.

---

## 3. Solución Óptima Global $(x^*, r^*)$ y Proyección Discreta a Parquet

El óptimo global alcanzado presenta un **coste mensual total de $C^* = 183.4087\text{ €/mes}$**, desglosado en:
- **Coste de almacenamiento físico**: **$37.0443\text{ €/mes}$** ($20.20\%$ de la factura).
- **Coste de acceso y CPU de descompressión**: **$146.3644\text{ €/mes}$** ($79.80\%$ de la factura).

### 3.1 Reparto Óptimo y Proyección al Catálogo Discreto de Códecs

La tabla siguiente detalla las asignaciones activas ($x_{ij}^* > 0$), los volúmenes brutos y comprimidos, los factores continuos $r_{ij}^*$ y su proyección al códec Apache Parquet más cercano mediante `cp.project_r_to_codec` ([`results/persona2_optimal_allocation.csv`](../results/persona2_optimal_allocation.csv)):

| Partición | Capa Asignada | Frac. $x_{ij}^*$ | Vol. Bruto (TB) | Vol. Comprimido (TB) | $r_{ij}^*$ Continuo | Códec Proyectado ($r_{\text{disc}}$) | Latencia Partición (s) / SLA (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** (Tiempo Real) | **T1 — Hot** | `1.0000` | `0.5000` | `0.1556` | `3.2128` | `ZSTD_1` (`3.3625`) | `14.570` / `15.0` (`97.1%`) |
| **P2** (Operativo) | **T1 — Hot** | `1.0000` | `1.0000` | `0.2600` | `3.8455` | `ZSTD_2` (`4.3158`) | `35.000` / `35.0` (**`100.0%`**) |
| **P3** (Diagnóstico) | **T1 — Hot** | `1.0000` | `1.5000` | `0.2880` | `5.2089` | `ZSTD_13` (`5.2094`) | `79.114` / `100.0` (`79.1%`) |
| **P4** (Tendencias) | **T1 — Hot** | `0.9207` | `2.7621` | `0.4964` | `5.5648` | `ZSTD_19` (`5.5648`) | `173.715` / `250.0` (`69.5%`) |
| **P4** (Tendencias) | **T2 — Warm** | `0.0793` | `0.2379` | `0.1643` | `1.4476` | `NONE` (`1.0000`) | *(misma partición P4)* |
| **P5** (Histórico) | **T3 — Cold** | `1.0000` | `4.0000` | `2.0528` | `1.9485` | `SNAPPY` (`2.3809`) | `871.452` / `1500.0` (`58.1%`) |

**Uso físico por capa**:
- **T1 (Hot)**: `1.2000 TB` / `1.2000 TB` (**`100.0%` saturada**; agrupa `5.7621 TB` brutos de P1–P4 gracias a una compresión media ponderada de $4.80\times$).
- **T2 (Warm)**: `0.1643 TB` / `2.5000 TB` (`6.57%`; absorbe exactamente el desbordamiento de `0.2379 TB` brutos de P4 que no cabe en Hot).
- **T3 (Cold)**: `2.0528 TB` / `10.0000 TB` (`20.53%`; aloja el $100\%$ del archivo histórico P5).

**Nota práctica sobre la discretización en Parquet**: al proyectar $r_{ij}^*$ al códec más cercano en distancia absoluta sin considerar la frontera SLA, el coste discreto resulta en $192.8305\text{ €/mes}$ ($+5.14\%$), pero `P2` pasa de $r_{2,1}^* = 3.8455$ a `ZSTD_2` ($r = 4.3158$), lo que incrementa su tiempo de lectura en $+5.351\text{ s}$ sobre el SLA activo de $35.0\text{ s}$. En un despliegue real, cualquier partición con SLA saturado debe redondearse hacia el códec Pareto-eficiente inmediatamente **inferior** (`LZ4` con $r = 2.7076$ o `ZSTD_1` con $r = 3.3625$) para preservar la viabilidad estricta del SLA.

---

## 4. Verificación Numérica de las Condiciones KKT, Dualidad y Precios Sombra

El módulo [`src/kkt.py`](../src/kkt.py) verifica explícitamente las cuatro condiciones KKT (Sección 6 del informe de mitad de curso) y certifica la optimalidad global mediante la cota inferior dual Lagrangiana.

### 4.1 Verificación de las 4 Condiciones KKT

| Condición KKT | Magnitud Evaluada | Valor Numérico Obtenido | Estado (`tol = 1e-5`) |
| :--- | :--- | :---: | :---: |
| **1. Estacionariedad** | $\max_{i,j} \lvert \partial \mathcal{L} / \partial x_{ij} \rvert$ (Ec. 8) | `0.000e+00` | Cumple |
| **1. Estacionariedad** | $\max_{i,j} \lvert \partial \mathcal{L} / \partial r_{ij} \rvert$ (Ec. 9) | `6.704e-07` | Cumple |
| **1. Equilibrio interior** | Máx. residuo Ec. (10) en $(i,j)$ activos interiores | `1.341e-06` | Cumple |
| **2. Viabilidad Primaria** | $\max_i \lvert h_i(x^*) \rvert$, $\max g_j^{\text{cap}}$, $\max g_i^{\text{lat}}$ | `0.000e+00` | Cumple |
| **3. Viabilidad Dual** | $\min(\lambda^*, \mu^*, \xi^*, \xi^{\text{kkt}}, \eta^*, \bar{\eta}^*)$ | `0.000e+00` ($\ge -10^{-5}$) | Cumple |
| **4. Complementariedad** | Máx. producto multiplicador $\times$ restricción (Ecs. 11–13) | `6.951e-07` | Cumple |

*(Nota técnica de implementación: al evaluar la viabilidad dual de $\xi_{ij}^*$, los pares inactivos $x_{ij}^* = 0$ también se evaluaron en su compresión canónica óptima $r_{ij}^{\text{kkt}}$ de la Ec. (10), confirmando $\xi_{ij}^{\text{kkt}} \ge 0$ en los 15 pares. Asimismo, la estimación independiente por mínimos cuadrados acotados sobre la solución de `SLSQP` reprodujo exactamente los mismos multiplicadores: $\lambda_1^* = 205.3074$, $\mu_2^* = 0.115869$).*

### 4.2 Verificación Analítica de la Ecuación (10)

En todos los pares con asignación activa ($x_{ij}^* > 0$) y compresión estrictamente interior ($1 < r_{ij}^* < r_{\max}$), el equilibrio marginal $\frac{c_j^{\text{stor}} + \lambda_j^*}{(r_{ij}^*)^2} = 2(r_{ij}^* - 1)\left(\alpha f_i c_j^{\text{acc}} + \frac{\mu_i^* \beta}{B_j}\right)$ se verifica con precisión de $10^{-9}$ a $10^{-6}$:

| Par $(i, j)$ | $r_{ij}^*$ Solver | $r_{ij}^{\text{kkt}}$ Analítico | Izquierda Ec. (10) | Derecha Ec. (10) | Error Absoluto |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **(P1, T1)** | `3.212766` | `3.212766` | `22.118817` | `22.118816` | `1.34e-06` |
| **(P2, T1)** | `3.845459` | `3.845459` | `15.439160` | `15.439160` | `9.43e-09` |
| **(P3, T1)** | `5.208910` | `5.208911` | `8.414459` | `8.414458` | `2.03e-07` |
| **(P4, T2)** | `1.447573` | `1.447573` | `5.965256` | `5.965256` | `5.26e-07` |
| **(P5, T3)** | `1.948542` | `1.948542` | `0.948163` | `0.948163` | `8.23e-09` |

*(En **(P4, T1)** la compresión satura la cota superior $r_{4,1}^* = r_{\max} = 5.564800$, activando su multiplicador dual de cota $\bar{\eta}_{4,1}^* = 11.9617 > 0$ conforme a la Ec. 9).*

### 4.3 Certificado Global por Dualidad Lagrangiana

Evaluando la función dual Lagrangiana exacta $d(\lambda^*, \mu^*) = \sum_i \min_j \min_{r \in [1, r_{\max}]} \Phi_{ij}(r; \lambda_j^*, \mu_i^*) - \sum_j \lambda_j^* S_j - \sum_i \mu_i^* T_i$ se obtiene:
- **Cota inferior dual**: $d(\lambda^*, \mu^*) = 183.40867862\text{ €/mes}$.
- **Coste primal óptimo**: $C(x^*, r^*) = 183.40867920\text{ €/mes}$.
- **Brecha de dualidad**: $\Delta_{\text{dual}} = 5.780 \times 10^{-7}\text{ €}$ (relativa $3.15 \times 10^{-9}$).

Dado que la brecha de dualidad es prácticamente cero, **queda certificado matemáticamente que $C^* = 183.4087\text{ €/mes}$ es el óptimo global del problema biconvexo**.

### 4.4 Precios Sombra ($\lambda_j^*, \mu_i^*$), Validación por Diferencias Finitas e Interpretación FinOps

Para validar la interpretación marginal de los multiplicadores, se re-resolvió el modelo perturbando cada límite ($S_j + 10^{-3}\text{ TB}$ y $T_i + 10^{-2}\text{ s}$) y comparando $-\Delta C^* / \Delta b_k$ frente al valor KKT ([`results/persona2_kkt_multipliers.csv`](../results/persona2_kkt_multipliers.csv)):

| Parámetro / Restricción | Multiplicador KKT | Dif. Finita ($-\Delta C^*/\Delta b$) | Error Relativo | Lectura Económica (FinOps) |
| :--- | :---: | :---: | :---: | :--- |
| **Capacidad $S_1$ (T1 Hot)** | **`205.3074 €/TB·mes`** | `205.3078 €/TB·mes` | `0.0002%` | **Cuello de botella crítico**: cada $1\text{ TB}$ adicional de Hot ahorra $\approx 205.31\text{ €/mes}$ al evitar el desbordamiento de P4 hacia Warm y reducir la sobrecompresión. |
| **Capacidad $S_2$ (T2 Warm)** | `0.0000 €/TB·mes` | `0.0005 €/TB·mes` | — | Capacidad libre (`6.6%` uso); ampliar Warm no reduce la factura. |
| **Capacidad $S_3$ (T3 Cold)** | `0.0000 €/TB·mes` | `0.0005 €/TB·mes` | — | Capacidad libre (`20.5%` uso); ampliar Cold no aporta ahorro. |
| **SLA $T_1$ (P1 — 15 s)** | `0.0000 €/s·mes` | `0.0000 €/s·mes` | — | Cumple con holgura ($14.57\text{ s} < 15.0\text{ s}$). |
| **SLA $T_2$ (P2 — 35 s)** | **`0.1159 €/s·mes`** | `0.1153 €/s·mes` | `0.486%` | **SLA activo**: relajar $T_2$ en $1\text{ s}$ permite comprimir más P2 en Hot y ahorrar $\approx 0.116\text{ €/mes}$ marginales. |
| **SLA $T_3, T_4, T_5$** | `0.0000 €/s·mes` | `0.0000 €/s·mes` | — | Cumplen con holgura ($20.9\text{ s}$, $76.3\text{ s}$ y $628.5\text{ s}$). |

---

## 5. Comparativa con Gradiente Descendente Proyectado (`AL-PGD`)

En [`src/pgd.py`](../src/pgd.py) se implementó un algoritmo iterativo de primer orden basado en **Gradiente Descendente Proyectado con Lagrangiano Aumentado (AL-PGD)**:

- En cada paso interno se calcula únicamente el gradiente de primer orden $\nabla_{x,r}\mathcal{L}_\rho(x, r; \tilde{\lambda}, \tilde{\mu})$ con tamaño de paso adaptativo de Barzilai–Borwein y retroceso de Armijo.
- La proyección de $x$ sobre las restricciones de cobertura y no negatividad ($\Delta_3^N$) es **exacta y cerrada** en $O(M \log M)$ mediante el algoritmo de Duchi et al. (2008), mientras que $r$ se proyecta por acotación sobre $[1, r_{\max}]$.
- En el bucle externo se actualizan los multiplicadores escalados $\tilde{\lambda}, \tilde{\mu}$ y el parámetro de penalización $\rho$ hasta satisfacer las desigualdades de capacidad y SLA.

La comparativa sobre los mismos 10 arranques iniciales se resume a continuación ([`results/persona2_solver_comparison.csv`](../results/persona2_solver_comparison.csv)):

| Métrica (10 *Multi-Starts*) | `SLSQP` (2.º orden) | `trust-constr` (2.º orden BFGS) | `AL-PGD` (1.er orden proyectado) |
| :--- | :---: | :---: | :---: |
| **Mejor coste obtenido (€/mes)** | `183.408679` | `183.408679` | `183.408679` |
| **Peor coste / Media (€/mes)** | `184.5909` / `183.6451` | `183.4087` / `183.4087` | `192.0072` / `185.7797` |
| **Aciertos del óptimo global** | `8 / 10` | **`10 / 10`** | `4 / 10` |
| **Ejecuciones factibles** | `10 / 10` | `10 / 10` | `10 / 10` |
| **Iteraciones (mejor / media)** | `27` / **`27.2`** | `98` / `88.4` | `369` / `349.7` |
| **Tiempo por arranque (mejor / media)** | `9.72 ms` / **`10.07 ms`** | `249.32 ms` / `233.54 ms` | `121.04 ms` / `116.80 ms` |
| **Tiempo total 10 arranques** | **`100.73 ms`** | `2\,335.41 ms` | `1\,168.00 ms` |
| **Máx. violación primal (mejor)** | `5.21e-11` | **`0.00e+00`** | `4.59e-09` |
| **Máx. residuo estacionariedad KKT** | `1.45e-04` | `6.70e-07` | **`3.92e-07`** |

**Conclusiones de la comparativa**:
1. **Convergencia y coste**: `AL-PGD` converge exactamente al mismo óptimo global (`183.408679 €/mes`, residuo KKT `3.92e-07`), validando la implementación independiente sin depender de *solvers* comerciales ni aproximaciones cuadráticas de `scipy.optimize`.
2. **Sensibilidad a mínimos locales**: al utilizar únicamente información de primer orden y penalizaciones crecientes de Lagrangiano aumentado, `AL-PGD` es más sensible al punto inicial (`4/10` aciertos globales frente a `8/10` de `SLSQP` y `10/10` de `trust-constr`), necesitando $\approx 12.9\times$ más iteraciones que `SLSQP`.
3. **Eficiencia**: `SLSQP` escalado es el método más rápido para barridos masivos ($\approx 10\text{ ms}$ por ejecución), mientras que `trust-constr` ofrece la máxima robustez global (`10/10`) y multiplicadores duales directos.

![Multi-start y curvas de convergencia entre solvers](../results/figures/fig3_solver_convergence_multistart.png)

![Solución óptima global y cuellos de botella KKT](../results/figures/fig4_optimal_allocation_kkt.png)

---

## 6. Relevo para la Persona 3 (Experimentación y Sensibilidad)

La Persona 3 dispone tanto de los resultados base persistidos en JSON/CSV como de una API Python reutilizable (`solve_datalake_optimization`) para ejecutar los barridos paramétricos sobre $T_i$ y $S_j$:

```python
import config_params as cp
from src import solve_datalake_optimization

# Ejemplo 1: barrido de capacidad en capa Hot (S_1)
params = cp.get_params()
params["S"][0] = 1.5  # TB
res_s1 = solve_datalake_optimization(params=params, n_starts=5, method="both")
print(res_s1["cost_opt"], res_s1["kkt"]["multipliers"]["lambda"])

# Ejemplo 2: barrido de SLA estricto en partición P2 (T_2)
params = cp.get_params()
params["T"][1] = 30.0  # segundos
res_t2 = solve_datalake_optimization(params=params, n_starts=5, method="both")
print(res_t2["cost_opt"], res_t2["kkt"]["multipliers"]["mu"])
```
