"""LungVision. Cruce uno a uno y distribución de sospecha radiológica."""
# Objetivo del archivo: construir las etiquetas del problema.
# Cada nódulo tiene varias valoraciones de malignidad (escala 1-5) hechas por
# radiólogos. Calculamos su mediana y la convertimos en una clase binaria:
#   mediana <= 2 -> baja sospecha (0)
#   mediana >= 4 -> alta sospecha (1)
#   resto (2,5 a 3,5) -> caso ambiguo, que se excluye del problema binario.
# La etiqueta representa sospecha radiológica, no un diagnóstico confirmado.
# Resultado: anotaciones.csv, binaria.csv, revision.csv, etiquetas.json y distribucion.png.
from pathlib import Path
from collections import Counter
import csv, hashlib, io, json, pickle, urllib.request, zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "resultados"
NAME = "LIDC-IDRI_1176.npy"
META = DATA / "metadatos" / NAME
ZIP = DATA / "LIDC-IDRI_1176.zip"

# Obtiene el archivo de anotaciones (.npy) desde Zenodo o desde la copia local
# y comprueba que su tamaño y su MD5 coinciden con los publicados.
# Devuelve los bytes del archivo.
def descargar():
    with urllib.request.urlopen("https://zenodo.org/api/records/6559584", timeout=40) as r:
        registro = json.load(r)
    ficha = next(f for f in registro["files"] if f["key"] == NAME)
    if not 0 < ficha["size"] < 32_000_000:
        raise ValueError("Tamaño del NPY inesperado")
    if META.exists():
        datos = META.read_bytes()
    else:
        with urllib.request.urlopen("https://zenodo.org/records/6559584/files/"+NAME+"?download=1",timeout=60) as r:
            datos = r.read(ficha["size"]+1)
    if len(datos)!=ficha["size"] or "md5:"+hashlib.md5(datos).hexdigest()!=ficha["checksum"]:
        raise ValueError("El NPY no coincide con Zenodo. Revisa "+str(META))
    META.parent.mkdir(parents=True,exist_ok=True)
    if not META.exists():
        META.write_bytes(datos)
    print("Etiquetas verificadas con Zenodo.")
    return datos

# El NPY de anotaciones guarda objetos de Python (pickle). Cargar un pickle sin
# control puede ejecutar código arbitrario, así que este lector solo permite
# reconstruir los tipos de NumPy necesarios y rechaza cualquier otro.
class Lector(pickle.Unpickler):
    # Limitar la reconstrucción a los tipos de datos del NPY.
    def find_class(self, modulo, nombre):
        if modulo in ("numpy.core.multiarray","numpy._core.multiarray") and nombre in ("_reconstruct","scalar"):
            return getattr(np._core.multiarray if hasattr(np,"_core") else np.core.multiarray,nombre)
        if modulo=="numpy" and nombre in ("ndarray","dtype"):
            return getattr(np,nombre)
        if modulo=="_codecs" and nombre=="encode":
            import codecs
            return codecs.encode
        raise ValueError(f"Tipo inesperado en el NPY: {modulo}.{nombre}")

# Lee el NPY de anotaciones de forma segura: comprueba la versión y la cabecera
# del formato y carga el contenido con el lector restringido.
# Devuelve un array plano con un registro (diccionario) por nódulo.
def leer(datos):
    f=io.BytesIO(datos)
    v=np.lib.format.read_magic(f)
    if v not in ((1,0),(2,0)):
        raise ValueError(f"Versión NPY inesperada {v}")
    cabecera=np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0
    forma,_,tipo=cabecera(f)
    if not tipo.hasobject:
        raise ValueError("Se esperaba un array de anotaciones")
    a=Lector(f,encoding="latin1").load()
    if a.shape!=forma:
        raise ValueError("Cabecera NPY inconsistente")
    return a.reshape(-1)

# Asigna el grupo de sospecha a partir de la mediana de las valoraciones.
# Los valores intermedios (2,5; 3; 3,5) se consideran ambiguos.
def grupo(m):
    if m<=2: return "baja"
    if m>=4: return "alta"
    return "ambigua"

# Cruza cada anotación con su imagen del ZIP (relación uno a uno) y calcula la
# etiqueta de cada nódulo.
# Recibe los registros del NPY y las rutas de las imágenes; devuelve una lista
# de filas con la serie, las valoraciones, la mediana, el grupo y la etiqueta.
def cruzar(registros, rutas):
    indice={Path(n).name:n for n in rutas}
    if len(indice)!=len(rutas):
        raise ValueError("Hay nombres de imagen repetidos en el ZIP")
    filas=[]
    for i,r in enumerate(registros):
        # Cada anotación debe corresponder a una única imagen del ZIP y el
        # nombre de la imagen debe empezar por el identificador de su serie de TAC.
        nombre=Path(str(r["Filename"])).name
        if nombre not in indice:
            raise ValueError(f"Registro {i}: imagen repetida o ausente del ZIP")
        uid=str(r["SeriesInstanceUID"]).strip()
        if uid in ("","None","nan") or not nombre.startswith(uid+"_"):
            raise ValueError(f"Registro {i}: serie incoherente")
        # Valoraciones de malignidad de los radiólogos: solo son válidas si
        # todas están en la escala 1-5.
        raw=r.get("Malignancy")
        try:
            valores=np.asarray(raw,dtype=float).reshape(-1)
            valido=bool(valores.size and np.isin(valores,[1,2,3,4,5]).all())
        except (ValueError,TypeError):
            valores=[]
            valido=False
        # La mediana resume las valoraciones y es menos sensible que la media
        # a una valoración aislada muy distinta del resto.
        m=float(np.median(valores)) if valido else None
        # Se consideran habituales los nódulos con 3 o 4 lecturas; el resto
        # queda marcado para revisión y no recibe etiqueta binaria.
        estado="invalida" if not valido else ("habitual" if len(valores) in (3,4) else "revisar_cantidad")
        clase=grupo(m) if valido else "sin_clasificar"
        # La etiqueta binaria (0 baja, 1 alta) solo se asigna a casos habituales
        # no ambiguos. También se marca si hubo votos bajos y altos a la vez.
        filas.append(dict(registro=i,ruta=indice.pop(nombre),serie=uid,lecturas=len(valores),
            votos=" ".join(str(int(x)) for x in valores) if valido else repr(raw),
            mediana=m,grupo=clase,estado=estado,
            etiqueta={"baja":0,"alta":1}.get(clase,"") if estado=="habitual" else "",
            desacuerdo_extremos=int(valido and min(valores)<=2 and max(valores)>=4)))
    # Si sobran imágenes, alguna no tiene anotación.
    if indice:
        raise ValueError(f"Faltan anotaciones para {len(indice)} imágenes")
    return filas

# Genera el informe de etiquetas: estadísticas en JSON, tres CSV
# (todas las anotaciones, solo los casos binarios y los casos a revisar)
# y un gráfico de barras con la distribución de medianas.
def informe(filas,out):
    out.mkdir(exist_ok=True,parents=True)
    con_clase=[f for f in filas if f["etiqueta"]!=""]
    revision=[f for f in filas if f["estado"]!="habitual"]
    series=Counter(f["serie"] for f in filas)
    clases=["baja","ambigua","alta"]
    cuenta=Counter(f["grupo"] for f in filas)
    medianas=Counter(f["mediana"] for f in filas if f["mediana"] is not None)
    resumen=dict(nodulos=len(filas),series=len(series),series_con_varios_nodulos=sum(n>1 for n in series.values()),
        lecturas_por_nodulo=dict(Counter(f["lecturas"] for f in filas)),
        pendientes_revision=len(revision),sin_clasificar=cuenta["sin_clasificar"],
        grupos_binaria=dict(Counter(f["grupo"] for f in con_clase)),
        grupos={c:cuenta[c] for c in clases},medianas=dict(sorted(medianas.items())),
        votos_bajos_y_altos=sum(f["desacuerdo_extremos"] for f in filas),
        aptos_binaria=len(con_clase),series_binaria=len(set(f["serie"] for f in con_clase)))
    # binaria.csv es la entrada de la siguiente etapa (dividir_series.py).
    for archivo,datos in [("anotaciones.csv",filas),("binaria.csv",con_clase),("revision.csv",revision)]:
        with (out/archivo).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(datos)
    texto=json.dumps(resumen,ensure_ascii=False,indent=2)
    (out/"etiquetas.json").write_text(texto,encoding="utf8")
    print(texto)
    print("Los números de valoraciones no identifican radiólogos. Una serie de TAC no equivale necesariamente a un paciente.")
    # Gráfico: número de nódulos por cada valor de mediana (1 a 5 en pasos de
    # 0,5), coloreado según el grupo (baja, ambigua o alta).
    fig,ax=plt.subplots(figsize=(10,5.4),layout="constrained")
    x=np.arange(1,5.1,.5)
    colores=dict(baja="#187b78",ambigua="#a06a14",alta="#79459a")
    barras=ax.bar(x,[medianas[k] for k in x],width=.39,color=[colores[grupo(k)] for k in x])
    ax.bar_label(barras,padding=4)
    ax.set_xticks(x,[f"{k:g}".replace(".",",") for k in x])
    ax.set_ylim(0,max(medianas.values(),default=1)*1.2+1)
    ax.set_ylabel("Número de nódulos")
    ax.set_xlabel("Mediana de las valoraciones de los radiólogos")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title("LungVision   /   Medianas válidas · incluye casos en revisión",loc="left",pad=38,weight="bold",fontsize=16)
    for i,c in enumerate(clases):
        ax.text(i*.34,1.035,f"{c.capitalize()} · {cuenta[c]} ({cuenta[c]/len(filas):.1%})",color=colores[c],transform=ax.transAxes,weight="bold")
    fig.savefig(out/"distribucion.png",dpi=180)
    plt.close(fig)

# Ejecución principal: se esperan exactamente 1176 anotaciones y 1176 imágenes.
if __name__=="__main__":
    registros=leer(descargar())
    with zipfile.ZipFile(ZIP) as z:
        rutas=[p for p in z.namelist() if p.endswith(".nii.gz") and "__MACOSX" not in p]
    if len(registros)!=1176 or len(rutas)!=1176:
        raise ValueError(f"Revisar recuentos: {len(registros)} anotaciones y {len(rutas)} imágenes")
    informe(cruzar(registros,rutas),OUT)
