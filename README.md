# LungVision · Demostración local

¿Ayudan los cortes vecinos a clasificar la sospecha radiológica de un nódulo ya localizado? Proyecto académico de Aprendizaje Profundo. Las puntuaciones no son probabilidades clínicas de cáncer.

## Inicio en el portátil de la presentación

Desde la carpeta LungVision en PowerShell, ejecutar

    .\Abrir_LungVision.cmd

Abrir http://127.0.0.1:8503 y mantener la terminal abierta. Para detener, pulsar Ctrl+C. El lanzador utiliza el entorno existente en ..\DrawMind\.venv y ejecuta src\lungvision_simple.py. No hace falta reinstalar ni entrenar.

## Archivos locales

- src contiene los scripts de preparación, entrenamiento, evaluación y visualización.
- data contiene los datos originales. La demo preparada utiliza resultados.
- resultados/cortes/test.npz contiene los ejemplos de test.
- resultados/experimentos/dd99367473b1 contiene los pesos de CNN_3_42, CNN_3_43 y CNN_3_44.
- resultados/evaluacion_final/dd99367473b1/predicciones.csv permite comprobar las predicciones.

requirements.txt recoge las versiones del entorno académico Windows con Python 3.12.15. Para otro equipo se necesitan también los archivos locales y ajustar la ruta del intérprete del lanzador. No publicar los datos ni las predicciones individuales. Esta guía describe la demo sencilla. Tras mover los scripts a src solo se ha confirmado el arranque de esa interfaz.

## Estudio

Fuente: Venkadesh y Jacobs, [LUNA22-ISMI v1.0](https://doi.org/10.5281/zenodo.6559584). Se seleccionaron 512 de 1.176 recortes con mediana de sospecha ≤ 2 o ≥ 4. Entrenamiento, validación y test contienen 358, 77 y 77 nódulos respectivamente. Separación por serie de TAC. Independencia por paciente sin comprobar.

CNN-3 recibe tres cortes de 64 × 64 como canales. Se eligió la época por mínima pérdida de validación y la configuración por F1 medio de validación. CNN-3 obtuvo 91,25 % en validación y 93,19 % en test, con desviación de 2,09 puntos en test entre semillas. El acierto medio de test fue 93,07 %.

La demo promedia las tres puntuaciones y clasifica como alta a partir del 50 %. El F1 anterior corresponde a la media de los F1 individuales. Grad-CAM muestra contribuciones relativas al objetivo y no acredita la causa del error.
