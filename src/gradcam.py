"""LungVision. Grad-CAM binario de CNN_3 sobre el test ya evaluado."""
# Objetivo del archivo: generar mapas Grad-CAM para el modelo CNN_3 en test.
# Grad-CAM es una técnica de interpretabilidad: indica qué zonas de la imagen
# han aportado más a la decisión de la red. Se basa en dos ingredientes:
#   1. Los mapas de características (activaciones) de la última capa
#      convolucional, que conservan información espacial.
#   2. Los gradientes de la salida respecto a esos mapas, que indican cuánto
#      influye cada mapa en la puntuación.
# Cada mapa se pondera por la media de sus gradientes, se suman y se aplica
# ReLU para quedarse solo con las zonas que apoyan la clase objetivo.
# Limitaciones: el mapa tiene baja resolución (16x16), combina los tres cortes
# en uno solo, no delimita el nódulo y no demuestra por qué la red acierta o
# falla; solo muestra dónde se concentra la evidencia según el modelo.
# También verifica que las puntuaciones recalculadas coinciden con las
# guardadas por evaluar_final.py. Sus funciones se usan en las aplicaciones.
from pathlib import Path
import csv
import numpy as np
import torch
from torch.nn.functional import interpolate
import src.entrenar_cnn as cnn
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent / "resultados"
RUN = "dd99367473b1"
EV = ROOT / "evaluacion_final" / RUN
SEEDS = (42,43,44)
LABEL = ("Baja","Alta")

# Lee de predicciones.csv las puntuaciones de CNN_3 en test.
# Devuelve una matriz (nódulos x 3 semillas) con la puntuación de alta sospecha,
# comprobando que no hay duplicados ni valores incoherentes.
def leer(ids,y):
    idx = {int(r):i for i,r in enumerate(ids)}
    p = np.full((len(ids),3),np.nan)
    with (EV/"predicciones.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["modelo"]!="CNN_3":
                continue
            i,j = idx[int(row["registro"])], SEEDS.index(int(row["semilla"]))
            s = float(row["puntuacion"])
            if (not np.isnan(p[i,j]) or not 0<=s<=1 or int(row["caso"])!=i+1
                or int(row["referencia"])!=y[i] or int(row["prediccion"])!=int(s>=.5)):
                raise ValueError(f"CSV incoherente o duplicado en caso {i+1}")
            p[i,j]=s
    if np.isnan(p).any():
        raise ValueError("Faltan predicciones de CNN_3")
    return p

# Calcula las puntuaciones y los mapas Grad-CAM de una red para todo el lote x.
# Devuelve:
#   puntuaciones (sigmoide del logit),
#   mapas normalizados entre 0 y 1 y ampliados a 64x64, uno para "baja" y
#   otro para "alta" en cada nódulo,
#   mapas sin normalizar de 16x16.
def calcular(net,x):
    # Extracción de los mapas de características: se ejecutan las 8 primeras
    # capas (los tres bloques convolucionales sin el último MaxPool). El
    # resultado son 32 mapas de 16x16 por nódulo.
    # ReLU del último bloque convolucional, antes del tercer pooling.
    a=net[:8](x)
    if a.shape[1:]!=(32,16,16):
        raise ValueError("Arquitectura distinta de la CNN_3 esperada")
    # El resto de la red (pooling, flatten y capas densas) produce el logit z.
    z=net[8:](a).flatten()
    # Cálculo de gradientes: derivada del logit respecto a cada activación.
    # Se usa la suma de los logits para obtener los gradientes de todos los
    # nódulos de una vez (cada logit solo depende de su propia imagen).
    g=torch.autograd.grad(z.sum(),a)[0]
    # Ponderación de características: el peso de cada mapa es la media de sus
    # gradientes en el espacio (16x16). Se multiplica cada mapa por su peso y
    # se suman los 32 mapas.
    signed=(a.detach()*g.mean((2,3),keepdim=True)).sum(1)
    # Mapa para "alta" (+z) y para "baja" (-z). ReLU conserva solo el aporte
    # positivo hacia cada clase.
    # El logit de evidencia para baja es -z. Se aplica ReLU por separado.
    raw=torch.stack((-signed,signed),dim=1).relu()
    if not torch.isfinite(raw).all():
        raise ValueError("Activaciones no finitas")
    # Normalización: cada mapa se divide por su máximo para quedar entre 0 y 1.
    # Si el máximo es 0 (sin aporte positivo) se divide por 1 para evitar
    # dividir entre cero. Por eso las intensidades no son comparables entre mapas.
    peak=raw.amax((2,3),keepdim=True)
    norm=raw/torch.where(peak>0,peak,torch.ones_like(peak))
    # Se amplía el mapa de 16x16 a 64x64 (interpolación bilineal) para poder
    # superponerlo sobre la imagen de entrada.
    maps=interpolate(norm,size=(64,64),mode="bilinear",align_corners=False)
    return z.detach().sigmoid().numpy(), maps.numpy(), raw.numpy()

# Dibuja el panel de un caso: fila superior con los tres cortes de entrada y
# dos filas con los mapas Grad-CAM (objetivo baja y objetivo alta) de cada
# semilla, superpuestos sobre el corte central.
def panel(path,i,x,y,p,maps,n):
    fig,axes=plt.subplots(3,4,figsize=(12,9.7),layout="constrained")
    fig.suptitle(f"CNN-3   /   Test   ·   Caso {i+1}   ·   Referencia {LABEL[y]}   ·   {n}/3 fallos",
                 fontsize=17,weight="bold",color="#14334b")
    axes[0,0].axis("off")
    axes[0,0].text(.02,.55,"Tres cortes de entrada\n\nMapa conjunto sobre el\ncorte central como guía.\n\nAmarillo = mayor aporte\npositivo relativo al objetivo.\nEscala propia por mapa.",
                   va="center",fontsize=11)
    def base(ax,img):
        ax.imshow(img,cmap="gray",vmin=-1.5,vmax=2.5,interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    for k,title in enumerate(("Anterior","Central","Posterior")):
        base(axes[0,k+1],x[k])
        axes[0,k+1].set_title(title)
    for c in (0,1):
        a=axes[c+1,0]
        a.axis("off")
        a.text(.02,.83,"Objetivo "+LABEL[c],fontsize=15,weight="bold",color="#14334b")
        a.text(.02,.65,"Semilla    Puntuación alta",fontsize=11)
        for j,seed in enumerate(SEEDS):
            pred=int(p[j]>=.5)
            a.text(.02,.48-.16*j,f"{seed}           {p[j]:.5f}",fontsize=12)
            ax=axes[c+1,j+1]
            base(ax,x[1])
            h=maps[j,c]
            # Superposición sobre la imagen: la transparencia depende de la
            # intensidad del mapa, de modo que las zonas sin aporte dejan ver el corte.
            if h.max()>0:
                ax.imshow(h,cmap="inferno",vmin=0,vmax=1,alpha=.82*np.sqrt(h))
            else:
                ax.text(.5,.06,"Sin aporte positivo",transform=ax.transAxes,ha="center",
                        color="white",bbox=dict(facecolor="black",alpha=.7))
            ax.set_title(f"{seed} · {LABEL[pred]} · "+("Acierto" if pred==y else "Error"),
                         color="#00786c" if pred==y else "#ad3028",fontsize=11)
    fig.savefig(path,dpi=150)
    plt.close(fig)

# Genera los mapas de las tres semillas, verifica las puntuaciones y guarda
# los paneles de los casos con error y de algunos casos acertados como control.
def main():
    torch.set_num_threads(1)
    x,t,ids=cnn.cargar("test",77,39,3)
    y=t.numpy().astype(int)
    p=leer(ids,y)
    # Casos a dibujar: todos los que tienen algún fallo (ordenados por número
    # de fallos) y, como control, los dos primeros aciertos de cada clase.
    errors=((p>=.5)!=y[:,None]).sum(1)
    cases=sorted(np.flatnonzero(errors),key=lambda i:(-errors[i],-y[i],i))
    for c in (0,1):
        cases.extend(np.flatnonzero((errors==0)&(y==c))[:2])
    maps,raw=[],[]
    for j,s in enumerate(SEEDS):
        # Recuperación del modelo de cada semilla en modo evaluación.
        net=cnn.crear_modelo(3)
        file=ROOT/"experimentos"/RUN/f"CNN_3_{s}"/"pesos.pt"
        net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        net.eval()
        score,h,r=calcular(net,x)
        # Las puntuaciones recalculadas deben coincidir con las de la evaluación
        # (diferencia máxima 1e-5); así se asegura que los mapas corresponden
        # exactamente a los modelos evaluados.
        delta=np.max(np.abs(score-p[:,j]))
        if not np.isfinite(delta) or delta>1e-5 or np.any((score>=.5)!=(p[:,j]>=.5)):
            raise ValueError(f"Semilla {s}: predicciones distintas del CSV. Revisar pesos y datos.")
        print(f"Semilla {s}: 77 puntuaciones verificadas, diferencia máxima {delta:.2g}")
        maps.append(h)
        raw.append(r)
    out=EV/"gradcam"
    out.mkdir(exist_ok=True)
    # maps queda con forma (nódulos, semillas, clase, 64, 64).
    maps=np.stack(maps,axis=1)
    np.savez_compressed(out/"mapas.npz",gradcam=np.stack(raw,axis=1),registro=ids,
                        semillas=SEEDS,referencia=y,puntuacion=p)
    with (out/"indice.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["archivo","caso","registro","referencia","fallos","p42","p43","p44"])
        for i in cases:
            name=f"caso_{i+1:02}.png"
            panel(out/name,i,x[i].numpy(),y[i],p[i],maps[i],errors[i])
            w.writerow([name,i+1,ids[i],LABEL[y[i]],errors[i],*p[i]])
    print(f"{len(cases)} paneles | {sum(errors>0)} con errores | {sum(errors[cases]==0)} controles")
    print(out)

if __name__=="__main__":
    main()
