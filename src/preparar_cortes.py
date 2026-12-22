"""LungVision. Cinco cortes consecutivos por muestra, orden N,C,H,W."""
# Objetivo del archivo: convertir cada nódulo en una entrada para la red.
# De cada volumen de TAC (128 x 128 x 64) se extraen los 5 cortes centrales
# y se recorta la zona central de 64 x 64 píxeles, donde está el nódulo ya
# localizado. Los 5 cortes se guardan como canales de una misma imagen,
# igual que los canales RGB de una foto, con el orden de PyTorch:
#   N (muestras), C (canales = cortes), H (alto), W (ancho).
# Después se normalizan las intensidades y se guardan train/val/test en .npz.
from pathlib import Path
import csv, gzip, json, zipfile
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ=Path(__file__).resolve().parent.parent
PARTES=RAIZ/"resultados"/"particiones"
SALIDA=RAIZ/"resultados"/"cortes"
ZIP=RAIZ/"data"/"LIDC-IDRI_1176.zip"
# Recuentos esperados por conjunto: (series, nódulos de baja, nódulos de alta).
ESPERADO={"train":(247,181,177),"val":(53,39,38),"test":(53,38,39)}

# Lee las particiones de dividir_series.py y vuelve a comprobar que los
# recuentos son los esperados y que no se comparte ninguna serie, imagen
# ni registro entre conjuntos. Devuelve {conjunto: filas}.
def particiones():
    datos={}
    vistas=set()
    rutas=set()
    ids=set()
    for nombre,esperado in ESPERADO.items():
        with (PARTES/(nombre+".csv")).open(encoding="utf-8-sig",newline="") as f:
            filas=list(csv.DictReader(f))
        series={r["serie"] for r in filas}
        etiquetas=[r["etiqueta"] for r in filas]
        if (len(series),etiquetas.count("0"),etiquetas.count("1"))!=esperado or len(filas)!=sum(esperado[1:]):
            raise ValueError("Revisar recuentos en "+nombre)
        if series & vistas:
            raise ValueError("Serie compartida entre particiones")
        vistas.update(series)
        for r in filas:
            if r["registro"] in ids or r["ruta"] in rutas or not Path(r["ruta"]).name.startswith(r["serie"]+"_"):
                raise ValueError("Revisar registro "+r["registro"])
            rutas.add(r["ruta"])
            ids.add(r["registro"])
        datos[nombre]=filas
    return datos

# Extrae de un volumen NIfTI del ZIP los 5 cortes centrales recortados a 64x64.
# Devuelve un array de forma (5, 64, 64): (cortes, alto, ancho).
def extraer(archivo,ruta):
    contenido=gzip.decompress(archivo.read(ruta))
    tipo=nib.Nifti2Image if contenido[4:8]==b"n+2\x00" else nib.Nifti1Image
    volumen=tipo.from_bytes(contenido).get_fdata(dtype=np.float32)
    if volumen.shape!=(128,128,64):
        raise ValueError(f"Dimensiones inesperadas: {volumen.shape}")
    # [32:96] toma los 64 píxeles centrales en cada eje del plano y [30:35]
    # los cortes 30 a 34 (el 32 es el central). transpose(2,1,0) deja los
    # cortes en el primer eje para usarlos como canales.
    # Misma orientación que explorar.py. Índices desde cero. Sin interpolación.
    cortes=volumen[32:96,32:96,30:35].transpose(2,1,0).copy()
    if not np.isfinite(cortes).all():
        raise ValueError("Cortes con valores no finitos")
    return cortes

# Figura de ejemplo con los 5 cortes de un nódulo de cada clase.
def figura(x,y):
    # Primer ejemplo de cada clase en entrenamiento, sin seleccionar por resultado.
    fig,axes=plt.subplots(2,5,figsize=(11,5),layout="constrained")
    lo,hi=np.percentile(x[:,2],[1,99.9])
    for clase,titulo in enumerate(["Baja sospecha","Alta sospecha"]):
        muestra=x[np.flatnonzero(y==clase)[0]]
        for k,ax in enumerate(axes[clase]):
            ax.imshow(muestra[k],cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if clase==0:
                ax.set_title(["−2","−1","Central","+1","+2"][k])
            if k==0:
                ax.set_ylabel(titulo)
    fig.suptitle("LungVision  |  Cortes consecutivos de dos nódulos de entrenamiento")
    fig.savefig(SALIDA/"ejemplos_train.png",dpi=160)
    plt.close(fig)

# Genera los tensores de entrada de los tres conjuntos y los guarda en .npz
# (x = imágenes, y = etiquetas, registro = identificador del nódulo).
def main():
    datos=particiones()
    SALIDA.mkdir(exist_ok=True,parents=True)
    info={"indices_z_base_cero":[30,31,32,33,34],"recorte_xy":"[32:96,32:96]",
          "orden":"N,C,H,W","clases":{"0":"baja","1":"alta"},
          "estadisticas":"Solo cortes centrales de train","numpy":np.__version__,"nibabel":nib.__version__}
    with zipfile.ZipFile(ZIP) as archivo:
        # El orden train -> val -> test es importante: la media y la desviación
        # se calculan en train y se reutilizan después en val y test.
        for nombre in ("train","val","test"):
            filas=datos[nombre]
            x=np.empty((len(filas),5,64,64),dtype=np.float32)
            y=np.array([int(r["etiqueta"]) for r in filas],dtype=np.int64)
            ids=np.array([int(r["registro"]) for r in filas],dtype=np.int64)
            for i,r in enumerate(filas):
                x[i]=extraer(archivo,r["ruta"])
                if (i+1)%50==0:
                    print(nombre,i+1,"/",len(filas),flush=True)
            # Estadísticas de normalización calculadas solo con los cortes
            # centrales de entrenamiento. Usar datos de val o test aquí sería
            # una fuga de información.
            if nombre=="train":
                media=float(x[:,2].mean(dtype=np.float64))
                desv=float(x[:,2].std(dtype=np.float64))
                if not np.isfinite(desv) or desv<=0:
                    raise ValueError("Desviación de entrenamiento inválida")
                info.update(media=media,desviacion=desv)
                print(f"Media {media:.4f} | Desviación {desv:.4f}")
                figura(x,y)
            # Normalización (estandarización): restamos la media y dividimos por
            # la desviación. Así los valores quedan en torno a 0 con escala
            # similar, lo que facilita y estabiliza el entrenamiento por gradiente.
            x-=media
            x/=desv
            if not np.isfinite(x).all():
                raise ValueError("Revisar normalización")
            # Guardado y verificación: se vuelve a leer el archivo y se compara.
            destino=SALIDA/(nombre+".npz")
            np.savez(destino,x=x,y=y,registro=ids)
            with np.load(destino,allow_pickle=False) as d:
                for k,v in (("x",x),("y",y),("registro",ids)):
                    if not np.array_equal(d[k],v):
                        raise ValueError("Error al verificar "+nombre)
            info[nombre]=list(x.shape)
            print(nombre,x.shape,"verificado")
    (SALIDA/"preprocesamiento.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
    print("Preparación completada en",SALIDA)

if __name__=="__main__":
    main()
