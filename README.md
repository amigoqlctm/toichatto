# ARES-X · Rover autónomo de exploración planetaria 3D

Prototipo académico de **IA híbrida**. Una **red neuronal (RNA)** clasifica el terreno a partir de sensores ruidosos, la
**lógica difusa** fija la velocidad y el nivel de cautela, y un **algoritmo genético (AG)** planifica la ruta (vendedor
viajero + mochila + laberinto A\*). Un **supervisor de seguridad** veta las acciones peligrosas. Todo corre sobre un
terreno **3D** simulado. Incluye un **Centro de Control HTML en tiempo real** para la presentación.

> Simulación ficticia con parámetros astronómicos de referencia (NASA Science, NASA Planetary Fact Sheet). Los valores
> de daño, energía, ruido, radiación y velocidades son **supuestos de simulación** ajustables, no especificaciones NASA.

## Archivos

| Archivo | Para qué |
|---|---|
| [ARES_X_Evidencias.ipynb](ARES_X_Evidencias.ipynb) | Notebook principal con la simulación, las pruebas y los experimentos. |
| [evidencias/](evidencias/) | Figuras, tablas, trazas y configuración de la corrida de referencia. |
| [Índice de evidencias](evidencias/indice_evidencias.csv) | Descripción, resultado e interpretación de E-01 a E-22. |
| [Capturas del panel](evidencias/capturas_panel/) | Capturas completas E-23 a E-32. |
| [Experimentos por misión](evidencias/E21_experimentos_detalle.csv) | Resultados de las 240 misiones, por política, escenario y semilla. |

## Instalación y ejecución

### Ejecutar el proyecto en Google Colab

1. Abra [el notebook del repositorio en Colab](https://colab.research.google.com/github/amigoqlctm/toichatto/blob/main/ARES_X_Evidencias.ipynb).
2. Seleccione **Entorno de ejecución → Ejecutar todo** con CPU. La corrida de referencia usó dos núcleos y tardó **20 min 41 s** hasta el cierre de la sección de evidencias. El tiempo depende del entorno asignado. [Medición E-22](evidencias/E22_entorno_y_tiempos.csv)
3. La sección 20 abre el Centro de Control. La sección 21 ejecuta las 240 misiones y genera `experimentos_politicas.csv`. La sección 22 genera la carpeta `evidencias/` y descarga `evidencias.zip`. Si el navegador bloquea la descarga, el ZIP queda disponible en el panel de archivos de Colab.

Colab incluye NumPy, pandas, Matplotlib y scikit-learn. Para una demostración en Colab basta ejecutar las celdas hasta la sección 20.

### Abrir el panel en el navegador

Abra el [Centro de Control ARES-X](https://toichatto.vercel.app/) y espere a que cargue el motor de la simulación antes de iniciar la misión.

## Qué incluye el Centro de Control (v0.4)
- **Barra de planetas:** viaje animado a cualquiera de los 8 planetas. En los rocosos se usa el **rover**; en los
  gigantes (Júpiter, Saturno, Urano y Neptuno) se despliega la **sonda atmosférica**, con globo, torres de tormenta,
  corrientes descendentes, vientos permanentes y un RTG. Los eventos que no aplican se bloquean con su explicación
  científica (por ejemplo, no hay sismos ni derrumbes en un gigante, ni tornados en Mercurio).
- **Pestañas:** 🛰️ Misión · 🧠 Lab RNA · 〰️ Lab Difuso · 🧬 Lab Genético · 📊 Comparar (sección 8 del enunciado).
  - *Lab RNA (CA-06):* sliders para los 9 sensores con probabilidades al instante, un diagrama de la red con sus
    activaciones, muestras reales del conjunto de prueba (verdad vs. predicción), matriz de confusión, comparación con
    los baselines y curvas de aprendizaje.
  - *Lab Difuso (CA-05):* sliders de distancia, batería, pendiente y riesgo; curvas, reglas activas y centroide; botones
    "obstáculo a 10 m / 1 m".
  - *Lab Genético (CA-04):* curva de fitness, 3 candidatos, inspector de generaciones (cromosomas, cruce y mutación),
    pesos del fitness y "replanificar ahora".
  - *Comparar (CA-08):* elige políticas, número de semillas y escenario; corre misiones completas con las mismas
    semillas y muestra la media ± la desviación estándar, un gráfico y exporta CSV.
- **Cajas de instrumentación** (I1, I2): la misión pide recuperarlas; cada una suma +5 % de batería.

## Semilla de demostración
Marte · semilla **42** · batería 80 % · dificultad media · política `hibrido`. Es la configuración por defecto del panel.

## Guion sugerido para la demostración (6 a 8 minutos)

| Min | Acción en el panel | Qué explicar |
|---|---|---|
| 0:00 | Mostrar el terreno 3D. Rotar arrastrando. Activar "candidatos". | Mapa 3D con colinas, cráteres y barranco. Las rutas A, B y C del AG con su fitness desglosado. |
| 0:45 | **▶ Iniciar** (3 pasos/s) | Ciclo por paso: sensores → RNA → difuso → AG → supervisor. Leer la línea de explicación arriba a la izquierda. |
| 1:30 | Marcar **📍 ubicar con clic** → **🕳️ Barranco** → clic justo delante del rover | El mapa orbital no lo conoce. La RNA y el LIDAR lo detectan, el supervisor muestra `VETO_BORDE_LIDAR` y el AG replanifica (CA-02). |
| 2:30 | **🌫️ Tormenta de polvo** | Baja la visibilidad, la confianza de la RNA cae, la velocidad difusa baja (gráfico) y aparece el modo conservador. |
| 3:15 | **🌪️ Tornado** | Zona móvil prohibida. El AG replanifica para alejarse (`TORNADO_CERCANO_ALEJARSE`). |
| 4:00 | **☄️ Meteorito** (con clic cerca de la ruta) | Cráter nuevo, sacudida, zona caliente temporal y replanificación por evento grave. |
| 4:30 | **💨 Vientos fuertes** + **⛰️ Derrumbe** | El supervisor limita la velocidad por viento y puede haber deriva. El derrumbe cambia el relieve y deja rocas caídas. |
| 5:15 | Configuración → apagar **RNA** en caliente | Prueba causal en vivo: cambia el riesgo, la velocidad y las rutas. Volver a encenderla. |
| 5:45 | Panel AG: mover **inspeccionar generación** a 5 | Cromosomas (permutación + bits), fitness, cruce OX y mutación reales (CA-04). |
| 6:15 | Panel difuso | Reglas activas, membresías y centroide. Explicar una regla. |
| 6:45 | Configuración → **Júpiter** → Aplicar | Bloqueo científico: no hay suelo; se propone modo sonda (CA-07). En Mercurio el tornado aparece bloqueado por falta de atmósfera. |
| 7:15 | **⬇ CSV / JSON** | Traza por paso con códigos de motivo; reproducible con la misma semilla. |

**Atajos de teclado:** Espacio (iniciar/pausar), N (un paso), R (reiniciar), T (tornado), M (meteorito), V (viento),
D (derrumbe), S (sismo), P (tormenta de polvo).

## Arquitectura

```
World3D → SensorSuite (ruido, fallos) → validar → NeuralPerception (RNA 9→32→16→3)
       → mapa de creencias de riesgo ─┬→ GeneticPlanner (AG: orden + muestras + A*)  [solo si hay disparador]
                                      └→ FuzzyController (Mamdani: distancia, batería, pendiente, riesgo → velocidad)
       → SafetySupervisor (vetos con código de motivo) → física 3D → MissionLogger → Centro de Control HTML
```
Las clases están en el notebook: `PlanetProfile`, `World3D`, `SensorSuite`, `NeuralPerception`, `FuzzyController`,
`GeneticPlanner`, `HybridSimulation` (incluye el supervisor y la máquina de estados), `MissionLogger` y `CentroControl`.

## Límites del modelo y supuestos (registro)
- Celdas de 5 m. El terreno es un mapa de alturas: el rover no cruza cuevas ni puentes.
- Vuelco si la inclinación supera 30°. El supervisor veta pendientes mayores a 25°.
- El sensor de proximidad no detecta barrancos (solo objetos que sobresalen) y tiene un 6 % de ecos falsos y un 6 % de
  omisiones.
- El LIDAR se degrada con el polvo: su ruido crece con 1/visibilidad² y puede perder el retorno.
- Energía: el costo depende del desnivel y de la gravedad. La calefacción se activa bajo −30 °C. La carga solar depende
  del planeta y de la visibilidad.
- En los planetas gigantes se bloquea el rover con ruedas y se simula una sonda atmosférica. En CA-07, la sonda de Júpiter con semilla 7 terminó con éxito, con 3 muestras y 0 violaciones. [Registro de CA-07](evidencias/E19_casos_aceptacion.csv)
- El "detector de vida" solo produce una **señal anómala simulada**. Nunca confirma vida.
- Los eventos de objeto desconocido son **narrativa ficticia**.

## Uso de IA generativa
Este código se desarrolló con apoyo de un asistente de IA. El registro de prompts y las modificaciones propias deben
documentarse en el informe técnico, como pide la sección 17 del enunciado.

## Reproducibilidad y evidencias (sección 22)
- Escenario de referencia del informe: **Marte, rover, semilla 42, batería 80 %**; AG población 40 × 40 generaciones, semilla 0.
- RNA: semilla 0; mapas de entrenamiento 1000–1059, validación 1060–1079 y prueba 1080–1099 (partición por mapa, sin fuga).
- Experimentos: semillas 100–119 en los escenarios A y B. En la prueba de repetición con semilla 42 y escenario B coincidieron las 120 filas y las 37 columnas comparadas. El tiempo de CPU se excluyó de la comparación.
- Orden de ejecución: secciones 1 → 22 en orden (cada sección usa objetos de las anteriores). La sección 20 abre el panel y no es necesaria para la 21 y la 22.
- Salidas: `experimentos_politicas.csv`, `mision_hibrida_marte_s42_*` y la carpeta `evidencias/` (también `evidencias.zip`).

## Verificación complementaria de integración y seguridad

La corrida de referencia en Colab conserva sus tiempos en E-22. La revisión local usó Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 y scikit-learn 1.8.0.

- Recorridos completos con semilla 42: 103 pasos con pesos de referencia y 48 con pesos modificados. [CSV E-15](evidencias/E15_trayectorias_ejecutadas.csv)
- Verificación local en Marte: a 0,021 bar se detiene y a 0,006 bar reanuda el avance. [CSV E-16](evidencias/E16_prueba_presion.csv)
- La verificación local amplía la traza a 46 columnas en los mismos 120 pasos. [CSV E-18](evidencias/E18_traza_ampliada.csv)
- La repetición local coincidió en las métricas de misión de las 240 combinaciones de política, escenario y semilla. [CSV E-21](evidencias/E21_verificacion_local.csv)

El límite superior de presión es un supuesto de simulación. El supervisor utiliza el mayor valor entre 0,020 bar y la presión de referencia del planeta multiplicada por 1,5 en modo rover u 8 en modo sonda. Una sobrepresión o un barómetro inválido ordenan detener el vehículo.
