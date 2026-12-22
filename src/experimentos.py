"""LungVision. Sensibilidad a la semilla y dos cambios aislados en CNN-1.

Entrenamos la CNN de entrenar_cnn.py en 5 configuraciones con 3 semillas cada
una (15 entrenamientos): CNN con 1, 3 y 5 cortes, CNN-1 sin Dropout y CNN-1 con
volteo horizontal. Repetir con varias semillas indica si una diferencia entre
modelos es estable o depende del azar, por eso resumimos con media y desviación.
El conjunto de test no se toca en este script.
"""
import csv
import json
import hashlib
from pathlib import Path
import src.entrenar_cnn as cnn
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

SALIDA = cnn.RAIZ / "resultados" / "experimentos"
SEMILLAS = (42, 43, 44)
# Cada caso cambia un único factor respecto a CNN_1: (nombre, canales, dropout, volteo).
CASOS = [("CNN_1",1,.30,False), ("CNN_3",3,.30,False), ("CNN_5",5,.30,False),
         ("CNN_1_sin_dropout",1,0.,False), ("CNN_1_volteo",1,.30,True)]

def guardar_csv(ruta, filas):
    with ruta.open("w", newline="", encoding="utf-8-sig") as f:
        w=csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

def ejecutar(caso, semilla, carpeta):
    # Entrena un caso con una semilla y devuelve las métricas de validación
    # de la mejor época. Si ya está en disco, se reutiliza.
    nombre, canales, dropout, volteo=caso
    destino=carpeta/f"{nombre}_{semilla}"
    destino.mkdir(parents=True,exist_ok=True)
    ficha=destino/"resumen.json"
    if ficha.exists() and (destino/"pesos.pt").exists():
        return json.loads(ficha.read_text(encoding="utf-8"))
    torch.manual_seed(semilla)
    x,y,ids=cnn.cargar("train",358,177,canales)
    xv,yv,idv=cnn.cargar("val",77,38,canales)
    if set(ids)&set(idv):
        raise ValueError("Hay registros compartidos entre train y validación")
    # Misma arquitectura que entrenar_cnn.py; solo cambia la probabilidad del Dropout.
    red=cnn.crear_modelo(canales)
    for capa in red:
        if isinstance(capa,nn.Dropout):
            capa.p=dropout
    lotes=DataLoader(TensorDataset(x,y),batch_size=cnn.BATCH,shuffle=True,
                     generator=torch.Generator().manual_seed(semilla))
    # Generador independiente para que los volteos no cambien el orden de los lotes.
    azar=torch.Generator().manual_seed(semilla+1000)
    criterio=nn.BCEWithLogitsLoss()
    optim=torch.optim.Adam(red.parameters(),lr=cnn.LR)
    curva=[]
    minimo=float("inf")
    mejor=0
    for epoca in range(1,cnn.EPOCAS+1):
        red.train()
        for xb,yb in lotes:
            # Aumento de datos: volteo horizontal con probabilidad 0,5 (solo en train).
            if volteo:
                mascara=torch.rand(len(xb),generator=azar)<.5
                xb[mascara]=xb[mascara].flip(-1)
            optim.zero_grad()
            perdida=criterio(red(xb).squeeze(1),yb)
            perdida.backward()
            optim.step()
        ent,_=cnn.medir(red,x,y,criterio)
        val,p=cnn.medir(red,xv,yv,criterio)
        if not np.isfinite([ent["perdida"],val["perdida"]]).all():
            raise ValueError("Pérdida no finita")
        curva.append(dict(epoca=epoca,train=ent["perdida"],val=val["perdida"],f1_val=val["f1"]))
        # Guardamos la época con menor pérdida de validación y aplicamos parada temprana.
        if val["perdida"]<minimo:
            minimo=val["perdida"]
            mejor=epoca
            metricas=val
            pred=p.tolist()
            torch.save(red.state_dict(),destino/"pesos.pt")
        elif epoca-mejor>=cnn.PACIENCIA:
            break
    guardar_csv(destino/"curva.csv",curva)
    guardar_csv(destino/"predicciones_val.csv",
                [dict(registro=int(i),referencia=int(t),puntuacion=s) for i,t,s in zip(idv,yv,pred)])
    fila=dict(modelo=nombre,semilla=semilla,canales=canales,dropout=dropout,volteo=volteo,
              epoca=mejor,epocas=len(curva),**metricas)
    # Escritura atómica para no dejar un resumen a medias si se interrumpe.
    tmp=ficha.with_suffix(".tmp")
    tmp.write_text(json.dumps(fila,indent=2),encoding="utf-8")
    tmp.replace(ficha)
    return fila

# Ejecutamos los 15 entrenamientos y comparamos las configuraciones.
def main():
    torch.set_num_threads(min(6,torch.get_num_threads()))
    # La carpeta de resultados lleva una huella del código, los datos y la
    # configuración, para no mezclar resultados de versiones distintas.
    huella=hashlib.sha256()
    for ruta in (Path(__file__),Path(cnn.__file__),cnn.DATOS/"train.npz",cnn.DATOS/"val.npz"):
        huella.update(ruta.read_bytes())
    huella.update(str((torch.__version__,torch.get_num_threads(),cnn.EPOCAS,SEMILLAS)).encode())
    carpeta=SALIDA/huella.hexdigest()[:12]
    carpeta.mkdir(parents=True,exist_ok=True)
    print("Solo entrenamiento y validación. Carpeta:",carpeta,flush=True)
    filas=[]
    for semilla in SEMILLAS:
        for caso in CASOS:
            print(f"[{len(filas)+1}/{len(CASOS)*len(SEMILLAS)}] {caso[0]} | semilla {semilla}",flush=True)
            fila=ejecutar(caso,semilla,carpeta)
            filas.append(fila)
            print(f" Época {fila['epoca']} | pérdida {fila['perdida']:.4f} | F1 {fila['f1']:.2%}",flush=True)
    guardar_csv(carpeta/"ejecuciones.csv",filas)
    print("\nRESUMEN DE VALIDACIÓN | media y desviación entre semillas | umbral 0,50")
    # Media y desviación entre semillas de cada caso. delta_f1_pp es la diferencia
    # media de F1 frente a CNN_1 con la misma semilla. Con esta tabla se elige el
    # modelo que evalúa evaluar_final.py.
    resumen=[]
    base=[f for f in filas if f["modelo"]=="CNN_1"]
    for nombre,*_ in CASOS:
        grupo=[f for f in filas if f["modelo"]==nombre]
        datos={"modelo":nombre}
        for clave in ["perdida","accuracy","f1","sensibilidad","especificidad","FP","FN"]:
            valores=[f[clave] for f in grupo]
            datos[clave]=float(np.mean(valores))
            datos[clave+"_desv"]=float(np.std(valores,ddof=1))
        datos["delta_f1_pp"]=100*float(np.mean([f["f1"]-b["f1"] for f,b in zip(grupo,base)]))
        resumen.append(datos)
        print(f"{nombre:18} pérdida {datos['perdida']:.4f} | F1 {datos['f1']:.2%} ± {100*datos['f1_desv']:.2f} pp | sensibilidad {datos['sensibilidad']:.2%} | diferencia F1 {datos['delta_f1_pp']:+.2f} pp")
    guardar_csv(carpeta/"comparacion.csv",resumen)
    # F1 de validación por semilla (puntos) y su media (línea negra).
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for j,s in enumerate(SEMILLAS):
        ax.scatter(np.arange(len(CASOS))+(j-1)*.08,[100*f["f1"] for f in filas if f["semilla"]==s],label=f"Semilla {s}",s=55)
    ax.scatter(range(len(CASOS)),[100*r["f1"] for r in resumen],marker="_",s=620,c="black",label="Media")
    ax.set_xticks(range(len(CASOS)),["1 corte","3 cortes","5 cortes","1 corte\nsin Dropout","1 corte\ncon volteo"])
    ax.set_ylabel("F1 de validación (%)")
    ax.grid(axis="y",alpha=.22)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=4)
    fig.suptitle("LungVision · Mismos 77 nódulos de validación en las tres repeticiones")
    fig.savefig(carpeta/"semillas.png",dpi=180)
    plt.close(fig)
    print("Resultados en",carpeta)

if __name__=="__main__":
    main()
