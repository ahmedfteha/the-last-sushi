# The Last Sushi

**¿Cuándo conviene rebajar el precio de una bandeja antes de cerrar?** Este proyecto compara Q-learning y Double Q-learning con cuatro reglas de precios y una referencia de programación dinámica empírica. Simula el turno de cena de 20:00 a 00:00 en ocho decisiones. Los datos son sintéticos y se inspiran en estimaciones personales. No son registros de una empresa.

![Vitrina durante el entrenamiento](figuras/vitrina.png)

## Windows · inicio rápido

Extrae todo el ZIP a una carpeta con permisos de escritura. Con Python 3.12 instalado, abre `Iniciar_Windows.bat`. La primera ejecución necesita conexión para instalar las dependencias en .venv. Conserva la terminal abierta. Si el navegador no se inicia, copia en él la dirección local que muestra la terminal. El servidor solo escucha en 127.0.0.1. Usa una única pestaña y pulsa Ctrl+C en la terminal para salir.

## Instalación manual

Abre una terminal en la carpeta que contiene proyecto.py. Se ha probado con Python 3.12.16 en CPU. En Windows PowerShell, ejecuta

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe proyecto.py
```

En Linux o macOS, usa

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python proyecto.py
```

Los comandos siguientes suponen que el entorno está activado. En Windows puedes sustituir `python` por `.\.venv\Scripts\python.exe`.

## Entrenamiento interactivo

Elige el método y mantén la velocidad lenta durante la primera cena. Pulsa **Pausa** y **+30 min** para examinar cada decisión. Las casillas se vacían al vender bandejas. Tras el cierre se repone el inventario y se conserva la tabla aprendida. Los precios pueden subir o bajar. Selecciona **100 noches / ciclo** o **Turbo** para ver la evolución completa. No se omiten decisiones de aprendizaje. Cambiar de algoritmo, reiniciar o recargar borra la sesión incompleta. La pestaña de resultados pausa la ejecución y muestra las medias del estudio completo.

La visualización emplea la semilla 41 y los valores elegidos en validación. Al acabar 10.000 noches evalúa la política sin exploración en 1.400 escenarios. Se crea una carpeta nueva en sesiones con entrenamiento.csv, prueba.csv, modelo.npz, curva.png y resumen.json. El resumen contiene las medias en el orden de las columnas del CSV. El índice medio de escenario no tiene significado económico. La curva interactiva se actualiza cada 50 noches. La figura del estudio usa bloques de 250.

## Replicar el estudio

1. `python proyecto.py --comprobar` prueba las fórmulas, comprueba los balances de inventario y recompensa y reproduce las 60.900 evaluaciones del barrido y la prueba principal desde las tablas guardadas.
2. `python proyecto.py --figuras` regenera los gráficos y las tablas principales, incluida la referencia de programación dinámica.
3. En una copia limpia, ejecuta `python proyecto.py --experimentos` para regenerar de principio a fin los escenarios, el barrido, la prueba, la sensibilidad, los intervalos y las verificaciones. Este comando **sobrescribe** los resultados de igual nombre. Utiliza hasta cuatro procesos y puede tardar varios minutos. Los tiempos dependen del equipo.
4. Si solo quieres regenerar el análisis adicional, ejecuta `python sensibilidad.py` y `python contrastes.py` después de crear los modelos. El HTML y el PDF documentan el diseño y los resultados originales. Al modificar la configuración hay que revisar sus textos, ejes y pruebas.

## Diseño y trazabilidad

- `demanda.py` llama a Pricing de [pricing-gym 0.2.0](https://pypi.org/project/pricing-gym/0.2.0/) mediante reset y step. Los archivos normal.yaml y alta.yaml especifican la respuesta al precio. La aplicación usa L_1 como demanda y sustituye la recompensa genérica de dos flujos por el cálculo del turno. Para cada noche y franja guarda seis posibles demandas. Las acciones no modifican la distribución de franjas futuras. Esta propiedad justifica el muestreo previo. La sensibilidad utiliza llamadas directas al entorno por decisión.
- `agentes.py` contiene las dos actualizaciones, las cuatro reglas y la contabilidad. `Servicio.paso` ejecuta la misma transición para el visor y los experimentos. Sin ventas posibles se conservan las ocho decisiones. El coste fijo se descuenta solo al cierre.
- `config.yaml` contiene las semillas y los hiperparámetros. Pricing utiliza NumPy global, inicializado una vez por banco en procesos separados. Random usa la semilla de la réplica para explorar, +10000 para elegir tabla, +20000 para seleccionar noches de entrenamiento y +30000 para la regla de azar en evaluación. No se emplean PyTorch ni Stable-Baselines3.
- `experimentos.py` entrena durante 10.000 episodios muestreados con reemplazo de un banco de 3.500 noches únicas. Se elige el mayor retorno medio sobre 350 noches distintas de validación, usando tres semillas por punto y el primer par en caso de empate. Las cinco réplicas finales se entrenan desde cero y comparten 1.400 escenarios de prueba. Los índices de noche comienzan en cero. Los restos 4 y 5 al dividir entre siete identifican los viernes y sábados.
- `analizar.py` genera curvas, barridos y mapas de política. La referencia PD recorre hacia atrás las ocho franjas y estima probabilidades con todas las columnas del banco de entrenamiento. Dispone de información adicional. No se usa para seleccionar hiperparámetros.
- `sensibilidad.py` mantiene las tablas congeladas y cambia la respuesta al precio en 350 noches nuevas para cada coeficiente. `contrastes.py` remuestrea semanas completas de forma emparejada. Los intervalos son descriptivos y condicionales al simulador.

## Archivos de resultados

En datos/, train.npy, val.npy y test.npy tienen ejes noche, franja y acción. Cada CSV de ejecución lleva fase, método, semilla, alpha y fracción de descenso en su nombre. Cada fila contiene escenario, ingresos, sobras, margen, retorno y número de franjas rebajadas. El orden de las filas indica el episodio. Las reglas usan 0 y 1 como parámetros de relleno. En resumen.csv el valor 0 en umbral indica que no se alcanzó. Para las reglas el umbral carece de interpretación de aprendizaje. elegidos.json contiene los pares seleccionados. metricas.csv agrupa la prueba, por_dia.csv separa los dos niveles de demanda y PD_eval.csv recoge la planificación. Los archivos NPZ de modelos/ contienen q y b. La segunda matriz está vacía salvo en Double Q. Las filas se indexan mediante (alta × 8 + franja) × 71 + stock.

## Entrega y autoría

La memoria de trabajo está en Memoria.pdf y su fuente editable en Memoria.html. Después de publicar el repositorio en GitHub y revisar personalmente el código, ejecuta `python finalizar.py`. Introduce la URL pública y las verificaciones que realmente hayas hecho. El script crea Memoria_final.html y lo abre en el navegador. Comprueba la portada y la página 9. Usa Ctrl+P, papel A4, escala 100 %, fondos activados, sin cabeceras ni pies del navegador, y guarda el PDF. El script no publica contenido.

Se usó ChatGPT para el diseño, la implementación de los algoritmos, la ejecución, las comprobaciones automatizadas y la redacción. Véase la declaración de la memoria. Referencias metodológicas principales: [Watkins y Dayan, 1992](https://doi.org/10.1007/BF00992698) y [Van Hasselt, 2010](https://papers.nips.cc/paper_files/paper/2010/file/091d584fced301b442654dd8c23b3fc9-Paper.pdf).
