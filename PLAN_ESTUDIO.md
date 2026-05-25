# Plan de Estudio: Guía de Presentación del Caso Técnico
## Rappi AI Analytics: Sistema de Análisis Inteligente para Operaciones
Este documento resume el enfoque estratégico, técnico y operativo de la solución en 7 pasos ordenados, diseñado para preparar la defensa técnica de 30 minutos ante un jurado mixto (ingeniería y negocio).

---

### PASO 1: DEFINICIÓN DEL SCOPE (ALCANCE) Y EL APPROACH (ENFOQUE)

* **El Alcance (Scope):**
  * **Geografía y Cobertura:** Cubre operaciones en 9 países de Latinoamérica (Argentina, Brasil, Chile, Colombia, Costa Rica, Ecuador, México, Perú y Uruguay) analizando cientos de zonas geográficas.
  * **Verticales:** Enfocado en la vertical de Restaurantes y Supermercados/Retail a través del seguimiento semanal de conversión, cobertura y calidad operativa.
  * **Métricas y Variables:** Cubre 12 KPIs clave de negocio cargados a nivel de zona (ej. *Lead Penetration*, *Perfect Orders*, *Gross Profit UE*, *Turbo Adoption*, etc.) y volumen de órdenes agregadas.
  * **Datos Temporales:** Analiza un histórico de 9 semanas (de L8W a L0W, donde L0W es la semana actual de corte).
  * **Exclusiones deliberadas:** Se excluye la conexión directa de escritura a bases de datos de producción (usando en su lugar un motor relacional local en memoria SQLite para garantizar velocidad y portabilidad durante la demo) y flujos multi-agente complejos que ralentizarían el tiempo de respuesta en vivo.

* **El Enfoque (Approach):**
  * *Enfoque de Negocio:* Democratizar el acceso a datos transaccionales para gerentes y analistas de operaciones de Rappi. Traduce queries complejas de base de datos a un lenguaje natural y calcula desvíos estadísticos clave para que los analistas tomen decisiones en segundos en lugar de pasar horas programando en SQL o armando hojas de cálculo.
  * *Enfoque Técnico:* Arquitectura desacoplada en tres capas:
    1. **UI Interactiva (Streamlit):** Acceso intuitivo para usuarios de negocio.
    2. **Orquestación Conversacional (LangGraph Agent):** Ciclo determinista e iterativo de ReAct (Reasoning + Action) respaldado por `MemorySaver` para la persistencia del estado conversacional.
    3. **Capa Relacional (SQLite en memoria):** Conversión dinámica de lenguaje natural a SQL mediante herramientas del agente, garantizando consistencia relacional y velocidad de respuesta.
  * *Enfoque de Entregabilidad:* El usuario interactúa de forma conversacional y tiene dos canales de consumo: un chat dinámico capaz de graficar tendencias/barras con Plotly, y un generador autónomo de reportes ejecutivos en Markdown de ~900 palabras (redactado por Claude 3.5 Sonnet a partir de análisis de Pandas) exportable de inmediato a PDF corporativo, JSON de sistema, o un ZIP con los CSVs detallados.

---

### PASO 2: EJECUCIÓN DE LA DEMO EN VIVO

* **Paso A: Ejecución en Modo Simulado/Demo (Backend y Analizador Estadístico)**
  * **Comandos del CLI:**
    Para ejecutar pruebas de la lógica analítica sin levantar la interfaz web o interactuar manualmente, se utiliza el entorno virtual (`env`) y se invoca la ejecución del módulo estadístico directamente desde la consola:
    ```powershell
    # 1. Asegurar la activación del entorno virtual
    .\env\Scripts\activate
    
    # 2. Ejecutar el pipeline de análisis estadístico en modo simulación
    python -c "import sys; sys.path.append('.'); from utils.insights import run_insights; report, raw, cost = run_insights(); print(f'=== REPORTE SIMULADO ===\n{report[:500]}...\n=== COSTO: ${cost} USD ===')"
    ```
  * **Talking Points (Guion en Español):**
    > *"Jurado, en este modo simulado ejecutamos directamente nuestro motor de Pandas y Numpy sobre el dataset histórico. El script realiza automáticamente cinco análisis estadísticos secuenciales sin intervención de la interfaz gráfica: calcula desvíos Z-Score comparando zonas homólogas por país, detecta rachas de decaimiento consecutivo, correlaciones de Pearson, anomalías WoW mayores al 10% y clasifica oportunidades de crecimiento operacionales. Esto nos permite auditar y validar el pipeline matemático y la API de Anthropic de forma rápida, robusta y reproducible en cualquier pipeline de CI/CD sin depender del frontend."*

* **Paso B: Ejecución en Modo Real (Interfaz Streamlit e Interacción Conversacional)**
  * **Comandos de Ejecución:**
    ```powershell
    # 1. Asegurar que las variables de entorno estén cargadas (.env con ANTHROPIC_API_KEY)
    # 2. Levantar la aplicación de Streamlit
    streamlit run app.py
    ```
    El comando levantará el navegador por defecto apuntando a `http://localhost:8501`.
  * **Talking Points (Guion en Español):**
    > *"Ahora inicializaremos el frontend interactivo en tiempo real. Al levantar la interfaz, se cargan en 300 milisegundos más de 13,000 registros en una base de datos SQLite en memoria. A la izquierda, la barra de configuración nos permite ingresar la API key de Anthropic y alternar entre los dos módulos principales. En el canal conversacional, utilizaremos un agente orquestado en LangGraph. Cuando el usuario envía una pregunta como '¿Qué zonas tienen alto Lead Penetration pero bajo Perfect Orders?', el LLM no inventa datos; utiliza la herramienta 'execute_sql' para correr una consulta optimizada en la base de datos relacional y luego 'create_chart' para pintar un gráfico Plotly interactivo en la pantalla del usuario. Además, podemos ver en tiempo real el paso a paso del razonamiento del bot usando Streamlit Status."*

* **Explicación de Parámetros y Opciones del Sistema:**
  El sistema se controla dinámicamente mediante la configuración del sidebar y las rutas lógicas del agente:
  * **Módulo "Rappi Bot":** Activa la interfaz de chat interactiva. Reinicializa la memoria conversacional persistente del hilo (`thread_id`) al pulsar "Nueva Conversación".
  * **Módulo "Insights":** Activa el motor estadístico en batch. Ejecuta `run_insights()` para interactuar con la API de Anthropic, devolviendo el reporte en pantalla y habilitando botones dinámicos de descarga.
  * **Opciones de Exportación:**
    * **PDF:** Genera un documento corporativo formateado con `fpdf2` que incluye el reporte analítico y tablas detalladas con los registros de anomalías, tendencias y benchmarking.
    * **JSON:** Exporta una estructura cruda con el texto y diccionarios de datos para su consumo por otros microservicios operacionales de Rappi.
    * **CSV (ZIP):** Comprime en un solo archivo ZIP el reporte ejecutivo y cinco archivos CSV independientes para que el equipo de Strategy & Operations pueda abrirlos directamente en Excel.
  * *Nota de Diseño:* En un entorno de producción, es posible instanciar flags en el entry point de Python (`python app.py --demo` o `python app.py --live --no-fallback`) para inyectar configuraciones alternativas del agente, omitiendo llamadas fallback a queries simplificadas o forzando la sincronización inmediata a almacenes externos.

---

### PASO 3: MOSTRAR LOS DATOS RECOLECTADOS Y PROCESADOS

* **Archivos y Evidencia a Mostrar:**
  * **Datos Raw:** `data/Sistema de Análisis Inteligente para Operaciones Rappi - Dummy Data.xlsx` (Hojas `RAW_INPUT_METRICS` y `RAW_ORDERS`).
  * **Pipeline de Datos Interno:** `utils/data_loader.py` (Carga y limpieza con pandas, eliminación de duplicados mediante `drop_duplicates` sobre la clave primaria compuesta `[COUNTRY, CITY, ZONE, METRIC]`, cálculo de `summary` con Z-Scores normalizados por métrica a nivel global).
  * **Salidas del Sistema:**
    * Reportes PDF: `rappi_insights.pdf`
    * Reportes ZIP/CSV: `rappi_insights.zip` (que extrae tablas independientes de anomalías, tendencias, benchmarks, correlaciones y oportunidades).
    * Historial de Chat: `chat_history.json`

* **Esquema de Datos (Data Schema - SQLite Tables):**

| Tabla | Campo | Tipo | Descripción Operativa del Negocio / Contexto |
| :--- | :--- | :--- | :--- |
| **input_metrics** | `COUNTRY` | string | Código ISO de 2 dígitos del país. Permite segmentar estrategias por marcos regulatorios y monedas. |
| **input_metrics** | `CITY` | string | Ciudad de la operación. Nivel clave para la asignación de presupuestos regionales de marketing. |
| **input_metrics** | `ZONE` | string | Nombre de la zona física o barrio. Delimita la cobertura de los repartidores y la densidad de restaurantes. |
| **input_metrics** | `ZONE_TYPE` | string | Segmentación socioeconómica (`Wealthy` / `Non Wealthy`). Determina la elasticidad precio y la propensión a la compra Pro. |
| **input_metrics** | `ZONE_PRIORITIZATION` | string | Prioridad estratégica (`High Priority`, `Prioritized`, `Not Prioritized`). Define la urgencia operativa de intervención. |
| **input_metrics** | `METRIC` | string | Clave del indicador de rendimiento (ver Glosario de Métricas abajo). |
| **input_metrics** | `L8W` a `L0W` | float | Serie temporal de 9 semanas consecutivas de la métrica (L8W = hace 8 semanas, L0W = semana actual). |
| **orders** | `COUNTRY`, `CITY`, `ZONE` | string | Clave primaria compuesta de localización geográfica para enlazar con métricas. |
| **orders** | `METRIC` | string | Fijo a "Orders". Indica el volumen transaccional total semanal de la zona. |
| **orders** | `L8W` a `L0W` | float | Serie temporal de volumen de pedidos semanales. Clave para ponderar el impacto financiero de las zonas. |
| **summary** | *Campos idénticos* | - | Tabla de puntajes normalizados (Z-Score semanal de cada zona contra el promedio de su métrica). Rango aprox. -1 a +1. Permite comparar métricas de unidades dispares bajo una misma escala de performance. |

#### Glosario de Métricas y su Impacto de Negocio:
1. **`% PRO Users Who Breakeven`:** Procentaje de suscriptores Pro que recuperan el costo de su membresía con sus compras. Evalúa la retención y el valor percibido del programa de lealtad.
2. **`% Restaurants Sessions With Optimal Assortment`:** Sesiones de usuario con más de 40 restaurantes activos visibles en la app. Mide la competitividad y variedad del catálogo en la zona.
3. **`Gross Profit UE`:** Margen bruto de ganancia por orden (Unit Economics). Revela la rentabilidad financiera directa del delivery en la zona.
4. **`Lead Penetration`:** Tiendas habilitadas en la app / (Prospectos + Habilitadas + Tiendas que abandonaron Rappi). Indica el market share de adquisición de comercios.
5. **`MLTV Top Verticals Adoption`:** Porcentaje de usuarios multivertical (restaurantes, súper, farmacia, licores). Mide la diversificación del usuario y su Lifetime Value (LTV).
6. **`Non-Pro PTC > OP`:** Conversión de usuarios No-Pro que inician el checkout y concretan la orden. Mide la fricción transaccional por falta de beneficios de envío gratis.
7. **`Perfect Orders`:** Pedidos sin cancelaciones, demoras ni defectos. Refleja la calidad operativa y la satisfacción del usuario final.
8. **`Pro Adoption`:** Porcentaje de usuarios activos que son miembros Pro. Impulsa la frecuencia de compra recurrente.
9. **`Restaurants Markdowns / GMV`:** Descuentos aplicados por restaurantes sobre el valor total transaccionado. **(Menor es mejor)**, ya que altos markdowns erosionan el margen del partner y de Rappi.
10. **`Restaurants SS > ATC CVR`:** Conversión desde seleccionar un restaurante hasta añadir un ítem al carrito. Evalúa la competitividad del menú y los precios de los productos.
11. **`Restaurants SST > SS CVR`:** Conversión desde seleccionar la vertical de restaurantes hasta elegir un restaurante de la lista. Mide la relevancia de la lista presentada al usuario.
12. **`Retail SST > SS CVR`:** Conversión homóloga en la vertical de supermercados/retail desde la vertical hasta seleccionar una tienda de la lista.
13. **`Turbo Adoption`:** Usuarios que compran en la vertical ultra-rápida Turbo (10 minutos) sobre los que tienen cobertura disponible. Mide la penetración de la vertical de ultra-velocidad.

* **Herramientas de Visualización Recomendadas:**
  * **Rainbow CSV (VS Code extension):** Para inspeccionar visualmente los CSVs exportados coloreando cada columna automáticamente.
  * **Excel Viewer (VS Code extension):** Para renderizar las tablas crudas de forma interactiva y tabular directamente en el IDE.
  * **Plotly Charts (Frontend Streamlit):** Visualización interactiva integrada para el jurado en tiempo real (gráficos de líneas para series temporales de 9 semanas, barras para comparar zonas Wealthy vs. Non-Wealthy y gráficos de dispersión para correlaciones).

---

### PASO 4: PRESENTACIÓN DE LOS TOP 5 INSIGHTS (ESTADÍSTICAS Y NEGOCIO)

*(Basado en cálculos reales obtenidos al ejecutar el script analítico en el dataset)*

#### Insight 1: Deterioro Crítico de Unit Economics (Gross Profit UE) en Perú y Argentina
* **Qué mide el código:** `detect_anomalies` calcula el cambio porcentual WoW: `(L0W - L1W) / |L1W| * 100` sobre la métrica `Gross Profit UE`.
* **El Hallazgo Técnico (Finding):** El código detectó que zonas como **Valle Escondido** (AR, Wealthy), **Centro Ica** (PE, Non Wealthy) y **Nuevo Chimbote** (PE, Non Wealthy) sufrieron caídas drásticas semanales topadas en el límite técnico de `-5.0` (un desplome WoW de `-500%` en margen neto).
* **Impacto de Negocio (Business Impact):** Rappi está "perdiendo dinero" directamente por cada orden entregada en estas zonas operativas. La caída libre de Unit Economics suele responder a un aumento descontrolado en los subsidios de delivery fee o a la proliferación de devoluciones y cancelaciones costosas.
* **Estrategia Sugerida (Recommendation):** Congelar inmediatamente los subsidios automáticos de delivery en estas tres zonas, revisar el costo de desvío de los repartidores asignados a Valle Escondido, e implementar un valor mínimo de orden (POV) para pedidos en Ica y Chimbote para amortizar costos fijos de despacho.
* **💡 Consejo de Presentación:**
  > *"Jurado, detectamos anomalías financieras críticas en la última semana: las zonas de Valle Escondido en Argentina y Centro Ica en Perú reportaron pérdidas brutas por orden que destruyeron el margen en un 500%. Nuestra recomendación inmediata es suspender promociones agresivas y establecer tarifas de envío base para detener la fuga de capital por orden de inmediato."*

#### Insight 2: Caída Sostenida del Assortment Óptimo en Zonas Prime de Brasil (Recreio, Rio de Janeiro)
* **Qué mide el código:** `detect_deteriorating_trends` recorre la serie temporal y detecta zonas con rachas consecutivas negativas de WoW. Mide además la caída agregada de las últimas 4 semanas (`change_4w_pct`).
* **El Hallazgo Técnico (Finding):** En la zona premium de **Recreio** (Rio de Janeiro, Brasil), la métrica `% Restaurants Sessions With Optimal Assortment` acumula una racha de **8 semanas consecutivas de caída**, sufriendo una contracción del **-25.8%** en el último mes (cerrando en un crítico 18.9% en L0W).
* **Impacto de Negocio (Business Impact):** Los usuarios de alto valor adquisitivo en Recreio entran a la aplicación y encuentran menos de 40 restaurantes disponibles en 4 de cada 5 sesiones. Esto dispara el rebote de la aplicación (funnel drop-out) y migra la demanda hacia la competencia directa (iFood / Uber Eats).
* **Estrategia Sugerida (Recommendation):** Enviar un equipo de contingencia comercial (Hunter Squads) para reactivar restaurantes inactivos o que se salieron de la app (Left Rappi) en Recreio, y auditar si la causa del bajo assortment es la falta de repartidores que provoca el apagado temporal de cocinas en la app.
* **💡 Consejo de Presentación:**
  > *"Identificamos una tendencia preocupante de 8 semanas de caída en el catálogo óptimo de Recreio, Río de Janeiro. Con solo un 18.9% de sesiones con catálogo ideal, estamos cediendo terreno en una de nuestras zonas más rentables de Brasil. La solución no es meter cupones, sino reactivar de inmediato la oferta comercial local de restaurantes."*

#### Insight 3: Anomalía de Captura de Mercado Operacional en Tlaxcala (México)
* **Qué mide el código:** `detect_benchmarking` agrupa los datos por `[COUNTRY, ZONE_TYPE, METRIC]` y calcula el Z-Score de la zona en L0W: `(L0W - mean) / std`.
* **El Hallazgo Técnico (Finding):** La zona **TLX San Esteban** (México, Non Wealthy) registró un valor de `Lead Penetration` de **11.90**, representando un **Z-Score anómalo de 14.25** contra la media de su grupo de pares (0.22).
* **Impacto de Negocio (Business Impact):** Representa una desviación estadística masiva. Si el dato es correcto, la zona ha implementado una estrategia de afiliación hiper-efectiva que satura el mercado de comercios locales. Si es erróneo, denota un problema de duplicación de IDs en el registro del backend.
* **Estrategia Sugerida (Recommendation):** Levantar una auditoría rápida de datos sobre los comercios registrados en Tlaxcala para descartar duplicados en las tablas transaccionales. Si el dato es verídico, entrevistar al líder comercial de la zona para replicar su playbook de prospección en otras zonas de expansión de México.
* **💡 Consejo de Presentación:**
  > *"Encontramos un outlier masivo en Tlaxcala, México, con un desempeño comercial de Lead Penetration que supera por 14 desviaciones estándar a la media nacional. Proponemos auditar el registro transaccional para descartar errores de calidad de datos y, en caso de validarse, documentar la técnica de onboarding para escalarla a nivel nacional."*

#### Insight 4: Sinergia Estratégica entre el Canal Ultra-Rápido (Turbo) y la Venta Cruzada Multivertical (MLTV)
* **Qué mide el código:** `detect_correlations` pivota las zonas de la semana actual y calcula el coeficiente de correlación de Pearson (`r`) entre pares de métricas operacionales.
* **El Hallazgo Técnico (Finding):** Se identificó una correlación positiva muy fuerte de **r = 0.781** entre `MLTV Top Verticals Adoption` y `Turbo Adoption`.
* **Impacto de Negocio (Business Impact):** Los usuarios que adoptan el delivery ultrarrápido (Turbo) en su día a día son altamente propensos a interactuar y comprar en otras verticales como farmacias, licores y supermercados. Turbo actúa como un imán de retención que incrementa significativamente el Lifetime Value (LTV) del usuario.
* **Estrategia Sugerida (Recommendation):** Integrar banners promocionales cruzados y cupones de descuento exclusivos de supermercado/farmacia dentro del checkout de las órdenes de Turbo. Priorizar la expansión física de las Dark Stores de Turbo en zonas con baja adopción multivertical para catalizar la conversión global.
* **💡 Consejo de Presentación:**
  > *"Jurado, la correlación de 0.78 entre Turbo y multiverticalidad demuestra cuantitativamente que las entregas ultra-rápidas son la puerta de entrada a la diversificación de consumo del usuario. Proponemos empaquetar cupones de farmacia y retail directamente en las bolsas de entrega de Turbo para acelerar el cross-selling."*

#### Insight 5: Oportunidad de Expansión Operativa y de Catálogo en Bariloche (Argentina)
* **Qué mide el código:** `detect_opportunities` filtra zonas con un volumen mínimo de pedidos (`L3W >= 50`), crecimiento de órdenes superior al 5% en 3 semanas y analiza si existe brecha de calidad operativa (`Perfect Orders < 0.85`).
* **El Hallazgo Técnico (Finding):** La zona **BARILOCHE_CENTRO** (AR) muestra un crecimiento de órdenes del **59.7%** en las últimas tres semanas (alcanzando 511 órdenes semanales en L0W). Su nivel de `Perfect Orders` es alto (**86.7%**, sobre el baseline de 85%), pero su nivel de `Lead Penetration` es muy bajo (**24.9%**).
* **Impacto de Negocio (Business Impact):** Demanda en rápida expansión con una excelente entrega operativa de pedidos perfectos, pero con una oferta de restaurantes muy limitada (Lead Penetration de solo 25%). Estamos dejando dinero sobre la mesa porque el usuario de Bariloche quiere comprar pero tiene pocas opciones de comercios disponibles.
* **Estrategia Sugerida (Recommendation):** Desplegar de inmediato esfuerzos comerciales intensivos para afiliar nuevos restaurantes locales en Bariloche Centro. La zona cuenta con la infraestructura operativa lista y los repartidores para absorber el volumen, por lo que el onboarding directo de partners se traducirá inmediatamente en un incremento directo del GMV.
* **💡 Consejo de Presentación:**
  > *"Bariloche Centro es nuestra zona de mayor oportunidad comercial hoy. La demanda se disparó casi un 60% y nuestra operación responde de forma excelente con 86.7% de órdenes perfectas. Sin embargo, solo tenemos afiliado al 24.9% de los restaurantes locales. Aumentar el catálogo aquí capturará una demanda latente de inmediato."*

---

### PASO 5: ARQUITECTURA Y DECISIONES TÉCNICAS JUSTIFICADAS

* **Decisiones de Stack (El "Por Qué"):**
  * **Streamlit vs. Dashboards Tradicionales (PowerBI/Tableau/Dash):** Streamlit permite crear interfaces de datos dinámicas directamente en Python y conectar al agente de LLM en tiempo real sin requerir integraciones de Javascript pesadas, licenciamientos costosos de BI corporativos ni complejos despliegues de contenedores.
  * **LangGraph vs. Cadenas Lineales Simples (LangChain chains):** Las cadenas lineales de LLM no permiten ciclos lógicos. LangGraph introduce un grafo de estados (`AgentState`) con checkpointing interactivo, lo que permite al bot correr flujos recursivos (e.g. ejecutar un SQL, evaluar si la base de datos arrojó datos vacíos, corregir la query usando LIKE y volver a consultar de manera autónoma) antes de entregar la respuesta final al usuario.
  * **SQLite en memoria vs. Motores Externos (PostgreSQL/BigQuery):** Para la velocidad y portabilidad de la prueba técnica, SQLite en memoria elimina latencias de red y costos de bases de datos cloud, cargando y limpiando el archivo de Excel en 300ms. Al estar acoplado vía la interfaz estándar `read_sql_query` de pandas, en un entorno de producción solo se requiere reemplazar la conexión de base de datos por un conector de BigQuery o Snowflake.
  * **Claude 3.5 Sonnet vs. Modelos Open Source:** Claude 3.5 Sonnet ofrece el mejor desempeño de la industria en tareas de generación de SQL y análisis de esquemas relacionales complejos. Además, se configuró **Prompt Caching** para el System Prompt del esquema de base de datos (~2K tokens), reduciendo el costo operativo de las lecturas en un **85%** (de $3.00/M a $0.30/M de tokens de entrada) en sesiones de chat prolongadas.

* **Decisiones de Diseño y Patrones:**
  * **Patrón ReAct (Reasoning + Action) con Herramientas:** El agente tiene prohibido declarar números o clasificaciones sin invocar primero la herramienta `execute_sql`. Esto mitiga por completo las alucinaciones del LLM y garantiza que toda afirmación en la UI provenga estrictamente de los datos transaccionales reales.
  * **Compresión Inteligente del Historial Conversacional:** Para evitar el crecimiento de costo computacional O(n) con cada mensaje, se implementó la función `_compress_history()`. Esta reduce los payloads extensos devueltos por queries SQL previas a metadatos compactos (nombres de columnas y número de filas devueltas) una vez que el mensaje ha sido incorporado a la respuesta del bot, ahorrando tokens valiosos en sesiones largas de chat.
  * **Generador de Reportes Estadísticos Puros en Batch:** En lugar de forzar al LLM a procesar 13,000 filas de datos de métricas (lo cual consumiría cientos de miles de tokens de contexto y sería impreciso), la lógica estadística se ejecuta puramente en el backend con Pandas y Numpy. Claude solo entra en escena al final, recibiendo un JSON condensado con los 20 hallazgos estadísticos más significativos para transformarlos en una narrativa ejecutiva e incorporar sugerencias estratégicas.

---

### PASO 6: LIMITACIONES Y PRÓXIMOS PASOS (ESCALABILIDAD Y MASIFICACIÓN)

* **Debilidades del MVP:**
  1. **Base de Datos en Memoria:** Al estar cargada en memoria RAM desde un Excel estático, el sistema no escala para bases de datos operacionales de millones de filas históricas.
  2. **Interrupción de Hilos en Interfaz Streamlit:** El bot procesa mensajes mediante llamadas bloqueantes (`bot.chat()`), lo cual genera esperas de UI de hasta 10 segundos en lugar de retornar una respuesta fluida token-por-token en streaming.
  3. **Ausencia de Autenticación y Control de Costos:** No hay seguridad ni control de accesos a nivel de usuario; cualquier usuario con acceso al frontend consume recursos de la API Key de Anthropic compartida sin limitación de cuotas (Rate Limiting).

* **Roadmap para la Masificación (Escalabilidad Industrial):**

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    ARQUITECTURA PRODUCTIVA A GRAN ESCALA                   │
└────────────────────────────────────────────────────────────────────────────┘
  
   [ Scrapers Distribuidos ] ──► [ Proxies Residenciales (Bright Data) ]
             │
             ▼
   [ Captcha Solver APIs ]
             │
             ▼
   [ Raw Data CSVs / JSON ] ──► [ Apache Airflow (Orquestación) ]
                                          │
                                          ▼
                                [ GCP BigQuery / Snowflake ]
                                          │
                                          ▼
                               [ dbt (Data Quality Tests) ]
                                          │
                                          ▼
   [ Streamlit UI (Dockerized) ] ◄── [ DuckDB / SQL Wrapper ] ◄── [ Prompt Caching ]
```

  Para llevar este MVP a una escala industrial capaz de procesar datos en tiempo real de más de 1,000 zonas en toda Latinoamérica, estructuraremos la siguiente arquitectura:
  1. **Pipelines de Datos y Data Warehouse Cloud:** Migrar la carga de Excel a un pipeline automatizado en la nube utilizando **Apache Airflow** para orquestar la extracción de datos operacionales diarios. Toda la información consolidada se escribirá en **GCP BigQuery** o **Snowflake**, exponiendo vistas indexadas optimizadas para las queries del agente conversacional.
  2. **Calidad de Datos en Backend:** Implementar pruebas automáticas de datos mediante **dbt (data build tool)** para validar nulos, unicidad y formatos de KPIs operativos antes de alimentar el sistema, garantizando que el bot no realice análisis sobre datos de catálogo corruptos o rotos.
  3. **Rotación de IPs y Orquestación de Scrapers:** Si el pipeline requiriera enriquecerse con datos externos competitivos de Uber Eats o DiDi Food (conectando el scraper del Caso 1), se implementarán workers distribuidos en **Docker** desplegados en **GCP Cloud Run** o **AWS ECS**, orquestados por Airflow. Las peticiones a las plataformas competidoras utilizarán proxies residenciales rotativos profesionales (ej. Bright Data o Oxylabs) para eludir bloqueos de geolocalización.
  4. **Evitación de Captchas Automatizada:** Integrar APIs de resolución de captchas en tiempo real (ej. 2Captcha, Anti-Captcha, o resoluciones locales basadas en modelos YOLO entrenados) para asegurar que los scrapers operen de forma ininterrumpida ante barreras antibot dinámicas.

---

### PASO 7: PREGUNTAS Y RESPUESTAS (Q&A)

#### Preguntas Técnicas:

* **Q1: ¿Cómo evitarías bloqueos de captchas complejos durante el scraping de competidores?**
  * *Estrategia de respuesta:* Reconocer que el bloqueo en checkout es común y explicar el uso de técnicas de evasión multicapa.
  * *Puntos clave:* Uso de navegadores controlados por Playwright con la librería `playwright-stealth` para eliminar huellas del navegador automatizado (WebRTC, variables navigator.webdriver, etc.). Integración con proxies residenciales rotativos de alta reputación para cambiar la IP en cada llamada y servicios de resolución de captchas basados en API (como 2Captcha) que interceptan la llamada y resuelven el captcha en menos de 15 segundos mediante solvers automatizados o de crowdsourcing.

* **Q2: ¿Cómo manejarías la geolocalización dinámica de direcciones en competidores sin ser detectado?**
  * *Estrategia de respuesta:* Explicar que Rappi y sus competidores calculan la cobertura basándose en coordenadas geográficas precisas, no en textos planos de direcciones.
  * *Puntos clave:* Primero, convertir las direcciones de prueba a coordenadas de latitud/longitud utilizando la API de Google Maps o OpenStreetMap. Al iniciar el scraper en el navegador (ej. Playwright), configurar el contexto de geolocalización inyectando la latitud y longitud exacta con `context.set_geolocation()`. Adicionalmente, interceptar y modificar las llamadas a las APIs de geolocalización internas del competidor mediante interceptores de red (`page.route()`) para inyectar directamente las coordenadas en las cookies e historiales de sesión de la plataforma competidora.

* **Q3: ¿Cómo estructurarías la normalización del catálogo ante nombres de menús dinámicos y ambiguos en múltiples plataformas?**
  * *Estrategia de respuesta:* Proponer un pipeline de estandarización en dos fases: normalización de texto heurística y mapeo semántico mediante LLMs.
  * *Puntos clave:* Implementar un baseline matemático de limpieza (remoción de acentos, caracteres especiales, y términos comunes como "combo", "individual", "promoción"). Usar representaciones vectoriales (Embeddings con modelos pequeños como `text-embedding-3-small`) para mapear el ítem scrapeado contra el catálogo maestro de Rappi. Calcular la similitud de coseno entre los vectores y asignar el producto si la similitud supera un umbral estricto (ej. > 0.85); si está en zona gris, delegar a un modelo de lenguaje ligero en batch para resolver la ambigüedad basándose en el precio relativo y la descripción del ítem.

* **Q4: ¿Cuáles son los cuellos de botella de escalabilidad de tu base de datos y cómo los resolverías en producción?**
  * *Estrategia de respuesta:* Identificar que SQLite en memoria bloquea las lecturas/escrituras en paralelo para sesiones concurrentes grandes y su tamaño de almacenamiento es limitado.
  * *Puntos clave:* Migrar a un almacén de datos nativo para analítica local de alto desempeño como **DuckDB** para conservar portabilidad ligera sin servidores, o conectar el agente directamente a un cluster de **GCP BigQuery** en producción. Optimizar las llamadas SQL del bot aplicando políticas estrictas de indexación por clave geográfica `[COUNTRY, CITY, ZONE]`, restringir el uso de subqueries complejas inyectando plantillas de consultas parametrizadas en las herramientas del bot, y forzar la limitación de registros (`LIMIT 10`) a nivel del System Prompt del agente para prevenir el colapso del contexto conversacional por volumen de filas devueltas.

* **Q5: ¿De qué manera el uso de código asíncrono optimiza la ejecución de tu bot conversacional y el procesamiento de consultas?**
  * *Estrategia de respuesta:* Explicar cómo la asincronía en Python (`asyncio`) evita bloquear el hilo de ejecución principal de la aplicación cuando el bot realiza múltiples llamadas consecutivas a la API de Anthropic o a bases de datos remotas.
  * *Puntos clave:* Modificar el flujo del bot implementando `async/await` en las llamadas a herramientas y en el agente de LangGraph. Esto permite procesar paralelamente múltiples turnos de conversación de distintos usuarios concurrentes en el servidor. Adicionalmente, en la demo en vivo, la asincronía permite realizar streaming de tokens en tiempo real hacia el frontend de Streamlit usando colas asíncronas, mejorando significativamente la experiencia del usuario (UX) al evitar esperas vacías y bloqueantes en la pantalla.

* **Q6: ¿Cómo garantizas la calidad y el control de los datos operativos que consume el bot antes de que la query SQL del LLM sea ejecutada?**
  * *Estrategia de respuesta:* Detallar el pipeline de validación antes de inyectar los datos en el motor SQLite para evitar respuestas erróneas basadas en datos corruptos.
  * *Puntos clave:* Implementar un validador de esquemas en Python utilizando librerías como **Pydantic** o validaciones de tipo estrictas con Pandas al cargar el dataset. Ejecutar tests automatizados en la fase de carga para verificar: (1) que las métricas negativas prohibidas (como coberturas o conversiones) no tengan valores menores a 0; (2) que no existan duplicados para la llave compuesta `[COUNTRY, CITY, ZONE, METRIC]`; y (3) la consistencia de los tipos de datos. Toda anomalía de datos detectada en la carga se reporta inmediatamente en un log y se aísla, evitando que queries malformadas o datos basura degraden la precisión del bot.

---

#### Preguntas de Negocio:

* **Q1: ¿Cómo programarías tu scraper para identificar tarifas ocultas de los competidores durante el proceso de checkout?**
  * *Estrategia de respuesta:* Explicar que los costos reales de envío (delivery fees), las comisiones de servicio (service fees) y los recargos por demanda (surge fees) solo se calculan con exactitud en la pantalla de pago final del competidor.
  * *Puntos clave:* Programar un flujo automatizado en el scraper para simular el comportamiento completo del consumidor: seleccionar una dirección, añadir los ítems de referencia del menú al carrito de compras, y avanzar de forma programática hasta la pantalla de Checkout sin concretar la transacción física. Utilizar selectores CSS robustos para interceptar y extraer el desglose detallado de tarifas en la pasarela de pago, mapeando por separado la comisión por servicio, el costo de envío bruto, los cargos dinámicos por clima/demanda y los descuentos promocionales aplicados al total.

* **Q2: ¿Cómo balancearías la toma de decisiones comerciales cruzando precios competitivos frente a tiempos de entrega operativos?**
  * *Estrategia de respuesta:* Segmentar la toma de decisiones de precios según el perfil socioeconómico de la zona y la elasticidad de la demanda de los clientes.
  * *Puntos clave:* Cruzar la variable de conversión (`Restaurants SS > ATC CVR`) con la calidad operativa (`Perfect Orders`) y la tipología de zona (`ZONE_TYPE`). En zonas categorizadas como `Wealthy`, los usuarios priorizan los tiempos de entrega cortos y la calidad operativa; en ellas, Rappi debe priorizar el mantenimiento de un surtido robusto (`Optimal Assortment`) y garantizar tarifas competitivas para los repartidores (reducir demoras) aunque los precios sean ligeramente más altos. En zonas categorizadas como `Non Wealthy`, los usuarios presentan una alta elasticidad al precio; en ellas, la estrategia prioritaria debe ser el subsidio focalizado de delivery fees y la negociación de markdowns exclusivos con los restaurantes para capturar conversión.

* **Q3: ¿Cómo capturarías promociones y descuentos exclusivos de programas de lealtad restringidos a canales móviles en competidores?**
  * *Estrategia de respuesta:* Explicar que la captura de promociones en apps móviles requiere metodologías avanzadas de ingeniería inversa y emulación móvil en lugar de scraping web convencional.
  * *Puntos clave:* Utilizar herramientas de automatización de dispositivos móviles como **Appium** para simular la navegación en las aplicaciones nativas de los competidores (Android/iOS) instaladas en emuladores en la nube. Paralelamente, configurar proxies de interceptación de tráfico de red HTTPS (como **Charles Proxy** o **mitmproxy**) con certificados SSL instalados en el emulador. Esto permite interceptar los payloads JSON de respuesta de las APIs privadas de las aplicaciones de los competidores, extrayendo de manera directa e íntegra las reglas de negocio de los cupones de descuento, precios preferenciales para miembros VIP y promociones exclusivas para usuarios leales.
