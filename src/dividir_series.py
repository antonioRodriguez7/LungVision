"""LungVision. Partición por SeriesInstanceUID, sin usar predicciones."""
# Objetivo del archivo: dividir los 512 nódulos con etiqueta binaria en
# entrenamiento (70 %), validación (15 %) y test (15 %).
# La división se hace por serie de TAC y no por nódulo: todos los nódulos de
# una misma serie van al mismo conjunto. Si dos nódulos de la misma exploración
# quedaran en train y en test, el modelo podría apoyarse en rasgos comunes de
# esa exploración y el test daría un resultado demasiado optimista (fuga de
# información). La división no usa ningún resultado del modelo.
# Limitación: una serie de TAC no equivale necesariamente a un paciente; no se
# ha comprobado que un mismo paciente no tenga series en conjuntos distintos.
import csv
import json
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent / "resultados"
NOMBRES = ("train", "val", "test")
# Semilla fija para que la partición sea reproducible.
SEMILLA = 42
PROPORCIONES = np.array([.70, .15, .15])
# Número de particiones aleatorias que se prueban para elegir la más equilibrada.
INTENTOS = 5000

# Comprueba que binaria.csv es exactamente el esperado: 512 nódulos
# (258 de baja y 254 de alta sospecha), sin duplicados, de 353 series distintas,
# y que cada etiqueta coincide con la mediana de sus votos.
def comprobar(filas):
    if len(filas)!=512 or Counter(f["etiqueta"] for f in filas)!={"0":258,"1":254}:
        raise ValueError("Se esperaba binaria.csv con 258 casos de baja y 254 de alta sospecha.")
    for clave in ["registro","ruta"]:
        if len({f[clave] for f in filas})!=len(filas):
            raise ValueError("Duplicados en "+clave)
    # Se recalcula la mediana y la etiqueta de cada fila para detectar incoherencias.
    for f in filas:
        votos=list(map(int,f["votos"].split()))
        m=float(np.median(votos)) if votos else -1
        if (not f["serie"].strip() or not Path(f["ruta"]).name.startswith(f["serie"]+"_")
            or f["estado"]!="habitual" or len(votos) not in (3,4)
            or not all(1<=x<=5 for x in votos) or m!=float(f["mediana"])
            or f["etiqueta"]!=("0" if m<=2 else "1" if m>=4 else "")):
            raise ValueError("Inconsistencia en el registro "+f["registro"])
    if len({f["serie"] for f in filas})!=353:
        raise ValueError("Se esperaban 353 series distintas.")

# Reparte las series entre train, val y test.
# Se prueban INTENTOS permutaciones aleatorias de las series, cortadas según las
# proporciones 70/15/15, y se elige la que deja el número de nódulos de cada
# clase más cerca del objetivo (menor error cuadrático). Así se mantiene un
# equilibrio parecido entre clases en los tres conjuntos.
# Devuelve un diccionario {conjunto: lista de filas}.
def repartir(filas):
    # Cada serie aporta un par de recuentos (baja, alta).
    series=sorted({f["serie"] for f in filas})
    indice={s:i for i,s in enumerate(series)}
    recuentos=np.zeros((len(series),2),dtype=int)
    for f in filas:
        recuentos[indice[f["serie"]],int(f["etiqueta"])]+=1
    # Número ideal de nódulos de cada clase en cada conjunto.
    objetivo=PROPORCIONES[:,None]*recuentos.sum(axis=0)
    # Posiciones donde se corta la lista de series (70 % y 85 %).
    cortes=np.rint(len(series)*np.cumsum(PROPORCIONES)[:-1]).astype(int)
    rng=np.random.default_rng(SEMILLA)
    mejor_error=float("inf")
    for _ in range(INTENTOS):
        grupos=np.split(rng.permutation(len(series)),cortes)
        cantidades=np.array([recuentos[g].sum(axis=0) for g in grupos])
        error=np.square(cantidades-objetivo).sum()
        if error<mejor_error:
            mejor_error=error
            mejores=grupos
    # Cada nódulo hereda el conjunto asignado a su serie.
    asignacion={series[i]:nombre for nombre,g in zip(NOMBRES,mejores) for i in g}
    return {n:[f for f in filas if asignacion[f["serie"]]==n] for n in NOMBRES}

# Ejecuta la partición completa: lectura, comprobaciones, reparto,
# verificación de que no hay solapamientos y guardado de resultados.
def ejecutar(base):
    with (base/"binaria.csv").open(encoding="utf-8-sig",newline="") as archivo:
        filas=sorted(csv.DictReader(archivo),key=lambda f:int(f["registro"]))
    comprobar(filas)
    partes=repartir(filas)
    resumen={"semilla":SEMILLA,"intentos":INTENTOS,"numpy":np.__version__,
             "unidad":"serie de TAC","objetivo":PROPORCIONES.tolist(),"conjuntos":{}}
    # No se pierde ni se repite ninguna imagen.
    if Counter(f["ruta"] for grupo in partes.values() for f in grupo)!=Counter(f["ruta"] for f in filas):
        raise ValueError("Se han perdido o repetido imágenes.")
    # Prevención de fugas: ninguna serie, imagen o registro aparece en dos conjuntos.
    for a,b in combinations(NOMBRES,2):
        for clave in ("serie","ruta","registro"):
            if {f[clave] for f in partes[a]} & {f[clave] for f in partes[b]}:
                raise ValueError(f"Hay coincidencias de {clave} entre {a} y {b}")
    # Cada conjunto debe contener ejemplos de las dos clases.
    for nombre,grupo in partes.items():
        c=Counter(f["etiqueta"] for f in grupo)
        if not min(c["0"],c["1"]):
            raise ValueError("Falta una clase en "+nombre)
        resumen["conjuntos"][nombre]=dict(series=len({f["serie"] for f in grupo}),
            nodulos=len(grupo),baja=c["0"],alta=c["1"],porcentaje=round(100*len(grupo)/len(filas),2))
    destino=base/"particiones"
    destino.mkdir(exist_ok=True)
    # Si ya existe una partición guardada y es diferente, no se sobrescribe.
    # Así el test no cambia entre ejecuciones.
    for nombre,grupo in partes.items():
        ruta=destino/(nombre+".csv")
        if ruta.exists():
            with ruta.open(encoding="utf-8-sig",newline="") as previo:
                if list(csv.DictReader(previo))!=[{k:f[k] for k in ("registro","ruta","serie","etiqueta")} for f in grupo]:
                    raise ValueError(f"Ya existe una división diferente en {ruta}. Se conserva sin modificar.")
    for nombre,grupo in partes.items():
        with (destino/(nombre+".csv")).open("w",encoding="utf-8-sig",newline="") as archivo:
            w=csv.DictWriter(archivo,fieldnames=["registro","ruta","serie","etiqueta"],extrasaction="ignore")
            w.writeheader()
            w.writerows(grupo)
    texto=json.dumps(resumen,indent=2,ensure_ascii=False)
    (destino/"resumen.json").write_text(texto,encoding="utf8")
    print(texto)
    print("512 imágenes conservadas. Sin coincidencias de serie, imagen ni registro.")
    print("No se ha comprobado independencia por paciente.")
    # Gráfico de barras con los nódulos de cada clase en cada conjunto.
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    x=np.arange(3)
    for k,color,desp in [("baja","#157974",-.19),("alta","#75439b",.19)]:
        valores=[resumen["conjuntos"][n][k] for n in NOMBRES]
        bars=ax.bar(x+desp,valores,.36,label=k.capitalize()+" sospecha",color=color)
        ax.bar_label(bars,padding=3)
    ax.set_xticks(x,["Entrenamiento","Validación","Test"])
    ax.set_ylabel("Nódulos")
    ax.set_title("LungVision  |  512 nódulos agrupados por serie de TAC",loc="left",pad=16)
    ax.margins(y=.16)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(destino/"distribucion_series.png",dpi=180)
    plt.close(fig)
    print("Resultados en",destino)

if __name__=="__main__":
    ejecutar(RAIZ)
