# Síntesis Ejecutiva, Conclusiones y Gobernanza FinOps

> **Módulo 4 · Integración Global del Proyecto, Conclusiones Técnicas y Trabajo Futuro**  
> Conecta la formulación matemática biconvexa con el calibrado empírico [`01_data_and_calibration.md`](01_data_and_calibration.md), la certificación KKT/dual [`02_numerical_optimization_kkt.md`](02_numerical_optimization_kkt.md) y el análisis experimental [`03_experiments_and_sensitivity.md`](03_experiments_and_sensitivity.md).

---

## 1. Visión Integrada del Problema y formulación Matemática

El sistema gestiona el flujo mensual de telemetría de una flota industrial de **5.000 turbinas** equipadas con **21 sensores** ($\sum_{i=1}^5 D_i = 10.0\text{ TB/mes}$, equivalentes a $4.808 \times 10^{10}$ registros mensuales a $\approx 3.71\text{ Hz}$ por turbina), almacenado en formato columnar **Apache Parquet** sobre tres capas jerárquicas en la nube: **T1 Hot** (`NVMe / S3 Standard`), **T2 Warm** (`S3 Infrequent Access`) y **T3 Cold** (`S3 Glacier Archive`).

Para cada partición temporal $i \in \{1, \dots, 5\}$ y capa $j \in \{1, 2, 3\}$, el optimizador decide simultáneamente la fracción de asignación $x_{ij} \in [0, 1]$ y el factor continuo de compresión $r_{ij} \in [1, r_{\max}]$ minimizando la factura mensual conjunta de almacenamiento físico y cómputo/lectura:

$$\min_{x, r} \; C(x, r) = \sum_{i=1}^{5} \sum_{j=1}^{3} \left[ c_j^{\text{stor}} \frac{D_i x_{ij}}{r_{ij}} + f_i c_j^{\text{acc}} D_i x_{ij} \left(1 + \alpha (r_{ij} - 1)^2\right) \right]$$

sujeto a conservación total ($\sum_{j=1}^3 x_{ij} = 1$), cuotas físicas por capa ($\sum_{i=1}^5 D_i x_{ij}/r_{ij} \le S_j$) y acuerdos de nivel de servicio de latencia ($\sum_{j=1}^3 x_{ij}\left[L_j + \frac{D_i}{B_j}(1 + \beta(r_{ij}-1)^2)\right] \le T_i$).

---

## 2. Resumen Ejecutivo de Resultados Cuantitativos

| Dimensión del Proyecto | Resultado Clave Verificado | Evidencia / Artefacto |
| :--- | :--- | :--- |
| **Calibrado Empírico Parquet** | $\alpha = 0.1666$ ($R^2 = 0.736$), $\beta = 0.0923$ ($R^2 = 0.998$), $r_{\max} = 5.5648$ (`ZSTD_19`) sobre frontera Pareto de 22 códecs `pyarrow`. | [`results/parquet_benchmark.csv`](../results/parquet_benchmark.csv) |
| **Óptimo Global Continuo ($C^*$)** | **$183.4087\text{ €/mes}$** ($37.04\text{ €}$ disco + $146.36\text{ €}$ acceso/CPU), certificado globalmente con brecha de dualidad $\Delta_{\text{dual}} = 5.78 \times 10^{-7}\text{ €}$. | [`results/optimal_solution.json`](../results/optimal_solution.json) |
| **Validación Multi-Solver** | `SLSQP` ($10.1\text{ ms}$/run, `8/10` global), `trust-constr` ($233.5\text{ ms}$/run, **`10/10` global**), `AL-PGD` de 1.er orden (`4/10` global, converge al mismo $C^*$). | [`results/solver_comparison.csv`](../results/solver_comparison.csv) |
| **Refinamiento Discreto Parquet** | `MILP SLA-Safe` logra **$189.50\text{ €/mes}$** ($0.0\text{ s}$ violación SLA), y `MILP Pareto-Estricto` logra **$193.04\text{ €/mes}$ empíricos reales** en `pyarrow`. | [`results/discrete_refinement.json`](../results/discrete_refinement.json) |
| **Ahorro frente a *Baselines*** | **`-35.79%`** frente a la mejor arquitectura factible de códec único (`LP + LZ4`, $285.62\text{ €/mes}$) y **`-33.35%`** frente a `100% Hot` usando $8.3\times$ menos SSD. | [`results/baselines_comparison.csv`](../results/baselines_comparison.csv) |
| **Gobernanza FinOps (KKT)** | Cuello crítico en capacidad `Hot` ($\lambda_1^* = 205.31\text{ €/TB·mes}$): ampliar $S_1$ de $1.20$ a $1.40\text{ TB}$ reduce la factura un **`-16.48%` adicional** ($153.18\text{ €/mes}$). | [`results/kkt_multipliers.csv`](../results/kkt_multipliers.csv), [`results/sensitivity_s1.csv`](../results/sensitivity_s1.csv) |

---

## 3. Conclusiones Principales

1. **La compresión selectiva actúa como multiplicador virtual de capacidad rápida**: En lugar de tratar el *tiering* y la compresión como decisiones aisladas, el modelo concentra $5.76\text{ TB}$ brutos ($57.6\%$ del volumen mensual) dentro de solo $1.20\text{ TB}$ físicos de almacenamiento `Hot` ($4.80\times$ de reducción efectiva), graduando la compresión de forma estrictamente monótona con la holgura de latencia de cada partición (`P1` $r=3.21 \to$ `P4` $r=5.56$).
2. **Inviabilidad del Data Lake sin compresión y trampa del archivado en frío**: Sin compresión ($r=1$), ninguna política lineal puede cumplir simultáneamente capacidades y SLAs. En el extremo opuesto, archivar datos operativos en `Cold` (`Glacier`) dispara la factura por encima de $2\,748\text{ €/mes}$ debido a las tarifas de recuperación por consulta.
3. **Necesidad de acoplar optimización continua y programación entera (`MILP`) en producción**: El redondeo ingenuo al códec más cercano viola los SLAs activos ($+5.35\text{ s}$ en `P2`). La etapa posterior `MILP SLA-Safe` resuelve exactamente la naturaleza discreta de Apache Parquet con sobrecoste mínimo ($+3.32\%$ respecto a la cota continua ideal).
4. **Valor accionable de los precios sombra KKT para ingeniería FinOps**: Los multiplicadores duales ($\lambda_1^* = 205.31\text{ €/TB·mes}$ frente a $\mu_2^* = 0.116\text{ €/s·mes}$) demuestran cuantitativamente que el sistema nominal está limitado por cuota SSD en `Hot` y no por SLAs: negociar tiempos de respuesta más laxos apenas ahorra $0.06\text{ €/mes}$, mientras que adquirir $+0.20\text{ TB}$ en `Hot` ahorra $>30\text{ €/mes}$ inmediatos.

---

## 4. Limitaciones y Líneas de Trabajo Futuro

1. **Optimización dinámica multi-periodo (*Dynamic Lifecycle Tiering*)**: Extender la formulación estática mensual a un horizonte multi-mes $t \in \{1, \dots, H\}$ incorporando costes explícitos de transición entre capas ($c_{j \to j'}^{\text{mig}}$) y recodificación de ficheros Parquet al envejecer una partición.
2. **Demanda estocástica y colas de lectura concurrentes**: Sustituir la frecuencia media determinista $f_i$ por procesos de llegada estocásticos (Poisson / picos por tormentas de alarmas en planta) mediante optimización robusta o restricciones probabilísticas (*chance constraints* $\mathbb{P}(\text{Latencia}_i \le T_i) \ge 1 - \epsilon$).
3. **Compresión heterogénea por grupos de columnas (*Column-Group Parquet Encoding*)**: Aprovechar que 6 de los 21 sensores de CMAPSS son constantes de régimen y 15 son dinámicos para asignar codificaciones diferenciadas por familia de columnas (`RLE/Dictionary` + `BYTE_STREAM_SPLIT` + `ZSTD`) dentro de un mismo archivo Parquet.
