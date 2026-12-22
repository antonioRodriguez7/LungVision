"""LungVision · referencia binaria con un único corte central por nódulo."""
# Objetivo del archivo: entrenar un modelo de referencia (baseline) sencillo,
# un perceptrón multicapa (MLP), usando solo el corte central de cada nódulo.
# Sirve para comparar después si las CNN aportan algo frente a una red que no
# aprovecha la estructura espacial de la imagen.
# Solo se usan train y validación; el test queda reservado.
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
SALIDA = RAIZ / "resultados" / "mlp"
# Hiperparámetros: semilla, tamaño de lote, máximo de épocas y paciencia del
# early stopping; learning rate de Adam y probabilidad de Dropout.
SEMILLA, BATCH, EPOCAS, PACIENCIA = 42, 32, 50, 7
LR, DROP = 0.001, 0.30

# Carga un conjunto (.npz), comprueba dimensiones y etiquetas, y devuelve:
#   x: tensor (N, 64, 64) solo con el corte central (índice 2 de los 5),
#   y: etiquetas 0/1 en float (lo que espera BCEWithLogitsLoss),
#   ids: identificadores de los nódulos.
def cargar(parte, n, altas):
    with np.load(DATOS / (parte + ".npz"), allow_pickle=False) as d:
        x, y, ids = d["x"], d["y"], d["registro"]
    if x.shape != (n,5,64,64) or y.shape != (n,) or ids.shape != (n,):
        raise ValueError("Dimensiones inesperadas en "+parte)
    if not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or y.sum()!=altas or len(set(ids))!=n:
        raise ValueError("Revisar datos o etiquetas de "+parte)
    return torch.tensor(x[:,2],dtype=torch.float32), torch.tensor(y,dtype=torch.float32), ids

# Arquitectura del MLP:
#   Flatten: convierte la imagen 64x64 en un vector de 4096 valores. Se pierde
#            la noción de vecindad entre píxeles.
#   Linear(4096, 64): capa completamente conectada; cada neurona combina todos
#            los píxeles con sus propios pesos.
#   ReLU: función de activación no lineal (deja los positivos y anula los
#            negativos). Sin ella, varias capas lineales equivaldrían a una sola.
#   Dropout: apaga al azar un 30 % de las neuronas durante el entrenamiento
#            para reducir el sobreajuste.
#   Linear(64, 1): una única salida (logit) para la clase "alta sospecha".
def crear_modelo():
    red = nn.Sequential(nn.Flatten(), nn.Linear(4096,64), nn.ReLU(),
                        nn.Dropout(DROP), nn.Linear(64,1))
    # Inicialización de pesos: Kaiming para la capa seguida de ReLU (mantiene
    # una escala adecuada de las activaciones) y Xavier para la capa de salida.
    # Los sesgos empiezan en cero.
    nn.init.kaiming_uniform_(red[1].weight, nonlinearity="relu")
    nn.init.xavier_uniform_(red[4].weight)
    nn.init.zeros_(red[1].bias)
    nn.init.zeros_(red[4].bias)
    return red

# Evalúa la red sobre un conjunto completo y calcula la pérdida y las métricas.
# eval() desactiva el Dropout y no_grad() evita calcular gradientes, porque
# aquí solo se mide, no se aprende. Devuelve (métricas, puntuaciones).
@torch.no_grad()
def medir(red,x,y,criterio):
    red.eval()
    logits=red(x).squeeze(1)
    # La sigmoide pasa el logit a una puntuación entre 0 y 1; con umbral 0,5
    # se decide la clase (alta si la puntuación es >= 0,5).
    p=logits.sigmoid()
    pred=p>=0.5
    alta=y==1
    # Matriz de confusión: verdaderos/falsos positivos y negativos.
    vp=int((pred & alta).sum())
    fp=int((pred & ~alta).sum())
    fn=int((~pred & alta).sum())
    vn=len(y)-vp-fp-fn
    # max(1, ...) evita dividir entre cero si un denominador vale 0.
    return dict(perdida=criterio(logits,y).item(),accuracy=(vp+vn)/len(y),
                precision=vp/max(1,vp+fp),sensibilidad=vp/max(1,vp+fn),
                especificidad=vn/max(1,vn+fp),f1=2*vp/max(1,2*vp+fp+fn),
                VP=vp,FP=fp,FN=fn,VN=vn),p

# Curvas de aprendizaje: pérdida y accuracy por época en train y validación,
# marcando la época cuyos pesos se conservan.
def graficas(historial,mejor):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,clave,titulo in zip(axes,["perdida","accuracy"],["Pérdida binaria","Proporción de aciertos"]):
        for parte,color,nombre in [("train","#087d77","Entrenamiento"),("val","#86429e","Validación")]:
            ax.plot([h["epoca"] for h in historial],[h[parte+"_"+clave] for h in historial],label=nombre,color=color)
        ax.axvline(mejor,ls="--",color="grey",label=f"Época elegida ({mejor})")
        ax.set(title=titulo,xlabel="Época")
        ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("LungVision  |  MLP de un corte")
    fig.savefig(SALIDA/"curvas.png",dpi=180)
    plt.close(fig)

# Entrenamiento completo del MLP con early stopping y guardado de resultados.
def main():
    SALIDA.mkdir(exist_ok=True,parents=True)
    # Semilla fija para que la inicialización y el orden de los lotes sean reproducibles.
    torch.manual_seed(SEMILLA)
    torch.set_num_threads(min(6,torch.get_num_threads()))
    x,y,ids=cargar("train",358,177)
    xv,yv,idv=cargar("val",77,38)
    # Comprobaciones: sin nódulos compartidos y corte central de train normalizado
    # (media 0 y desviación 1).
    if set(ids)&set(idv):
        raise ValueError("Registro compartido entre entrenamiento y validación")
    if abs(x.mean().item())>0.001 or abs(x.std(unbiased=False).item()-1)>0.001:
        raise ValueError("Revisar la normalización del corte central de train")
    print("Train:",len(y),"| Validación:",len(yv),"| Test reservado")
    red=crear_modelo()
    parametros=sum(p.numel() for p in red.parameters())
    print("Parámetros:",parametros)
    # DataLoader: reparte train en lotes de 32 ejemplos, barajados en cada época.
    lotes=DataLoader(TensorDataset(x,y),batch_size=BATCH,shuffle=True,
                     generator=torch.Generator().manual_seed(SEMILLA))
    # BCEWithLogitsLoss: pérdida de clasificación binaria que aplica la
    # sigmoide internamente sobre el logit (más estable numéricamente).
    criterio=nn.BCEWithLogitsLoss()
    # Adam ajusta los pesos para reducir la pérdida; LR controla el tamaño del paso.
    optimizador=torch.optim.Adam(red.parameters(),lr=LR)
    historial=[]
    minimo=float("inf")
    mejor=0
    for epoca in range(1,EPOCAS+1):
        # Modo entrenamiento: el Dropout está activo.
        red.train()
        for xb,yb in lotes:
            # Ciclo de aprendizaje de cada lote: borrar gradientes anteriores,
            # propagación hacia delante y cálculo de la pérdida,
            # retropropagación (gradientes) y actualización de los pesos.
            optimizador.zero_grad()
            perdida=criterio(red(xb).squeeze(1),yb)
            perdida.backward()
            optimizador.step()
        # Ambos conjuntos se miden al final de la época con Dropout desactivado.
        ent,_=medir(red,x,y,criterio)
        val,_=medir(red,xv,yv,criterio)
        if not np.isfinite([ent["perdida"],val["perdida"]]).all():
            raise ValueError("Pérdida no finita")
        fila={"epoca":epoca}
        for parte,m in [("train",ent),("val",val)]:
            fila.update({parte+"_"+k:v for k,v in m.items()})
        historial.append(fila)
        print(f"Época {epoca:2} | pérdida train {ent['perdida']:.4f} | val {val['perdida']:.4f} | acierto val {val['accuracy']:.2%} | F1 val {val['f1']:.2%}")
        # Early stopping: guardamos una copia de los pesos cuando mejora la
        # pérdida de validación. Si pasan PACIENCIA épocas sin mejorar, se para.
        if val["perdida"]<minimo:
            minimo=val["perdida"]
            mejor=epoca
            pesos=copy.deepcopy(red.state_dict())
        elif epoca-mejor>=PACIENCIA:
            print("Parada temprana")
            break
    # Se guardan y recuperan los pesos de la mejor época, no los de la última.
    torch.save(pesos,SALIDA/"mlp.pt")
    red.load_state_dict(torch.load(SALIDA/"mlp.pt",map_location="cpu",weights_only=True))
    metricas,probs=medir(red,xv,yv,criterio)
    # Registro de la configuración y métricas de validación para reproducibilidad.
    config=dict(arquitectura=str(red),parametros=parametros,indice_corte=2,semilla=SEMILLA,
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
    # Puntuación y predicción de cada nódulo de validación.
    with (SALIDA/"validacion.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["registro","referencia","puntuacion_alta","prediccion"])
        for i,t,p in zip(idv,yv.tolist(),probs.tolist()):
            w.writerow([i,int(t),p,int(p>=0.5)])
    graficas(historial,mejor)
    print("VALIDACIÓN | Mejor época por pérdida:",mejor)
    for k,v in metricas.items():
        print(k,round(v,5) if k=="perdida" else (f"{v:.2%}" if isinstance(v,float) else v))
    print("Resultados en",SALIDA)

if __name__=="__main__":
    main()
