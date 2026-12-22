"""LungVision. CNN 2D con 1, 3 y 5 cortes. Solo entrenamiento y validación.

Cada nódulo viene como un bloque de 5 cortes de 64x64. Entrenamos tres CNN que
usan como canales de entrada el corte central (1), el central y sus vecinos (3)
o los cinco cortes (5), y comparamos los resultados en validación junto al MLP.
El conjunto de test no se toca en este script.
"""
from pathlib import Path
import copy
import csv
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "resultados" / "cortes"
BASE = RAIZ / "resultados" / "cnn"
# Hiperparámetros comunes a las tres CNN (misma semilla para que sean comparables).
SEMILLA, BATCH, EPOCAS, PACIENCIA = 42, 32, 50, 7
LR, DROP = 0.001, 0.30

def cargar(parte, n, altas, canales):
    # Carga un split y comprueba que tiene el tamaño, el número de casos de
    # sospecha alta y los registros únicos esperados antes de usarlo.
    with np.load(DATOS / (parte + ".npz"), allow_pickle=False) as d:
        x, y, ids = d["x"], d["y"], d["registro"]
    if x.shape != (n,5,64,64) or y.shape != (n,) or ids.shape != (n,):
        raise ValueError("Dimensiones inesperadas en "+parte)
    if not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or y.sum()!=altas or len(set(ids))!=n:
        raise ValueError("Revisar datos o etiquetas de "+parte)
    # Usamos el corte central (índice 2) y, según el modelo, sus vecinos:
    # 1 canal -> [2], 3 canales -> [1,2,3], 5 canales -> [0..4].
    radio=canales//2
    return torch.tensor(x[:,2-radio:3+radio],dtype=torch.float32), torch.tensor(y,dtype=torch.float32), ids

def crear_modelo(canales):
    red=nn.Sequential(
        # Cada bloque extrae patrones y reduce a la mitad el ancho y el alto.
        # Tamaño espacial: 64 -> 32 -> 16 -> 8, de ahí el 32*8*8 del Flatten.
        nn.Conv2d(canales,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        # Clasificador: una capa oculta con dropout y una única salida (logit),
        # sin sigmoide porque ya la aplica BCEWithLogitsLoss.
        nn.Flatten(),nn.Linear(32*8*8,32),nn.ReLU(),nn.Dropout(DROP),
        nn.Linear(32,1))
    # Inicialización: Kaiming para las capas seguidas de ReLU y Xavier para la salida.
    for capa in red:
        if isinstance(capa,(nn.Conv2d,nn.Linear)):
            if capa is red[-1]:
                nn.init.xavier_uniform_(capa.weight)
            else:
                nn.init.kaiming_uniform_(capa.weight,nonlinearity="relu")
            nn.init.zeros_(capa.bias)
    return red

@torch.no_grad()
def medir(red,x,y,criterio):
    # Evalúa sobre todo el conjunto de una vez (son pocos datos) y devuelve la
    # pérdida, la matriz de confusión con sus métricas y las probabilidades.
    # eval() desactiva el dropout.
    red.eval()
    logits=red(x).squeeze(1)
    # A partir de 0,5 clasificamos el nódulo como sospecha alta.
    p=logits.sigmoid()
    pred=p>=0.5
    alta=y==1
    vp=int((pred & alta).sum())
    fp=int((pred & ~alta).sum())
    fn=int((~pred & alta).sum())
    vn=len(y)-vp-fp-fn
    # max(1,...) evita dividir entre cero si el modelo no predice ninguna clase positiva.
    return dict(perdida=criterio(logits,y).item(),accuracy=(vp+vn)/len(y),
                precision=vp/max(1,vp+fp),sensibilidad=vp/max(1,vp+fn),
                especificidad=vn/max(1,vn+fp),f1=2*vp/max(1,2*vp+fp+fn),
                VP=vp,FP=fp,FN=fn,VN=vn),p

def graficas(historial,mejor,SALIDA,canales):
    # Curvas de pérdida y acierto por época en train y validación, marcando la época elegida.
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,clave,titulo in zip(axes,["perdida","accuracy"],["Pérdida binaria","Proporción de aciertos"]):
        for parte,color,nombre in [("train","#087d77","Entrenamiento"),("val","#86429e","Validación")]:
            ax.plot([h["epoca"] for h in historial],[h[parte+"_"+clave] for h in historial],label=nombre,color=color)
        ax.axvline(mejor,ls="--",color="grey",label=f"Época elegida ({mejor})")
        ax.set(title=titulo,xlabel="Época")
        ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"LungVision  |  CNN con {canales} canal(es)")
    fig.savefig(SALIDA/"curvas.png",dpi=180)
    plt.close(fig)

def entrenar(canales):
    print(f"\nCNN con {canales} canal(es)")
    SALIDA=BASE/f"cnn_{canales}"
    SALIDA.mkdir(exist_ok=True,parents=True)
    # Semilla e hilos fijos para que el entrenamiento sea reproducible.
    torch.manual_seed(SEMILLA)
    torch.set_num_threads(min(6,torch.get_num_threads()))
    x,y,ids=cargar("train",358,177,canales)
    xv,yv,idv=cargar("val",77,38,canales)
    # Controles de calidad: que no haya fuga de registros entre train y validación
    # y que el corte central de train esté estandarizado (media 0, desviación 1).
    if set(ids)&set(idv):
        raise ValueError("Registro compartido entre entrenamiento y validación")
    if abs(x[:,canales//2].mean().item())>0.001 or abs(x[:,canales//2].std(unbiased=False).item()-1)>0.001:
        raise ValueError("Revisar la normalización del corte central de train")
    print("Train:",len(y),"| Validación:",len(yv),"| Test reservado")
    red=crear_modelo(canales)
    parametros=sum(p.numel() for p in red.parameters())
    print("Parámetros:",parametros)
    lotes=DataLoader(TensorDataset(x,y),batch_size=BATCH,shuffle=True,
                     generator=torch.Generator().manual_seed(SEMILLA))
    # La pérdida mide el error de clasificación y Adam ajusta los pesos.
    criterio=nn.BCEWithLogitsLoss()
    optimizador=torch.optim.Adam(red.parameters(),lr=LR)
    historial=[]
    minimo=float("inf")
    mejor=0
    # Bucle de entrenamiento: una pasada por los lotes y después medimos en train y validación.
    for epoca in range(1,EPOCAS+1):
        red.train()
        for xb,yb in lotes:
            optimizador.zero_grad()
            perdida=criterio(red(xb).squeeze(1),yb)
            # Calculamos los gradientes antes de actualizar los pesos.
            perdida.backward()
            optimizador.step()
        ent,_=medir(red,x,y,criterio)
        val,_=medir(red,xv,yv,criterio)
        if not np.isfinite([ent["perdida"],val["perdida"]]).all():
            raise ValueError("Pérdida no finita")
        fila={"epoca":epoca}
        for parte,m in [("train",ent),("val",val)]:
            fila.update({parte+"_"+k:v for k,v in m.items()})
        historial.append(fila)
        print(f"Época {epoca:2} | pérdida train {ent['perdida']:.4f} | val {val['perdida']:.4f} | acierto val {val['accuracy']:.2%} | F1 val {val['f1']:.2%}")
        # Guardamos los pesos con menor pérdida de validación y paramos tras 7 épocas sin mejora.
        if val["perdida"]<minimo:
            minimo=val["perdida"]
            mejor=epoca
            pesos=copy.deepcopy(red.state_dict())
        elif epoca-mejor>=PACIENCIA:
            print("Parada temprana")
            break
    # Recuperamos la mejor época para medir el rendimiento en validación.
    torch.save(pesos,SALIDA/"cnn.pt")
    red.load_state_dict(torch.load(SALIDA/"cnn.pt",map_location="cpu",weights_only=True))
    metricas,probs=medir(red,xv,yv,criterio)
    # Guardamos todo lo necesario para reproducir y comparar el modelo:
    # configuración y métricas (json), historial por época, predicciones de validación y curvas.
    config=dict(arquitectura=str(red),parametros=parametros,indices=list(range(2-canales//2,3+canales//2)),semilla=SEMILLA,
                inicializacion="Kaiming ReLU, Xavier salida, sesgos cero",batch=BATCH,lr=LR,
                optimizador="Adam",perdida="BCEWithLogitsLoss",umbral=0.5,dropout=DROP,
                paciencia=PACIENCIA,max_epocas=EPOCAS,epocas=len(historial),mejor_epoca=mejor,
                seleccion="mínima pérdida de validación",validacion=metricas,torch=str(torch.__version__),
                numpy=np.__version__,python=sys.version,hilos=torch.get_num_threads())
    (SALIDA/"resumen.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf-8")
    with (SALIDA/"historial.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(historial[0]))
        writer.writeheader()
        writer.writerows(historial)
    with (SALIDA/"validacion.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["registro","referencia","puntuacion_alta","prediccion"])
        for i,t,p in zip(idv,yv.tolist(),probs.tolist()):
            w.writerow([i,int(t),p,int(p>=0.5)])
    graficas(historial,mejor,SALIDA,canales)
    print("VALIDACIÓN | Mejor época por pérdida:",mejor)
    for k,v in metricas.items():
        print(k,round(v,5) if k=="perdida" else (f"{v:.2%}" if isinstance(v,float) else v))
    print("Resultados en",SALIDA)

    return config

# Comparamos las tres CNN y el MLP, si está disponible, en validación.
def main():
    modelos={}
    previo=RAIZ/"resultados"/"mlp"/"resumen.json"
    if previo.exists():
        modelos["MLP"]=json.loads(previo.read_text(encoding="utf-8"))
    for canales in (1,3,5):
        modelos[f"CNN_{canales}"]=entrenar(canales)
    filas=[]
    print("\nVALIDACIÓN | Umbral 0,50 | Test reservado")
    for nombre,c in modelos.items():
        m=c["validacion"]
        filas.append(dict(modelo=nombre,epoca=c["mejor_epoca"],parametros=c["parametros"],**m))
        print(f"{nombre:6} | época {c['mejor_epoca']:2} | pérdida {m['perdida']:.4f} | acierto {m['accuracy']:.2%} | F1 {m['f1']:.2%} | sensibilidad {m['sensibilidad']:.2%} | FP {m['FP']} | FN {m['FN']}")
    # Tabla y gráfico de barras con F1, sensibilidad y especificidad de cada modelo.
    with (BASE/"comparacion.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    for i,(k,titulo) in enumerate([("f1","F1"),("sensibilidad","Sensibilidad"),("especificidad","Especificidad")]):
        ax.bar(np.arange(len(filas))+(i-1)*.25,[100*f[k] for f in filas],.24,label=titulo)
    ax.set_xticks(np.arange(len(filas)),list(modelos))
    ax.set(ylim=(0,100),ylabel="Porcentaje")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=3)
    fig.suptitle("LungVision · Validación en 77 nódulos")
    fig.savefig(BASE/"comparacion.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
