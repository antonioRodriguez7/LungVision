"""LungVision | Análisis descriptivo de CNN_3, sin modificar la evaluación."""
# Objetivo del archivo: analizar los errores del modelo principal (CNN_3) en
# test a partir de las predicciones ya guardadas por evaluar_final.py.
# No se vuelve a ejecutar ningún modelo. Para cada nódulo se cuenta en cuántas
# de las tres semillas se equivoca:
#   3/3: error repetido, el caso es difícil para la red con independencia del
#        azar del entrenamiento.
#   1/3: error puntual, depende de la semilla concreta.
# Resultado: casos.csv, resumen.txt y paneles de imágenes de los casos con fallo.
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent.parent / "resultados"
ev = base / "evaluacion_final" / "dd99367473b1"
out = ev / "analisis_errores"
seeds = (42,43,44)
# Carga y comprobación de los datos de test (77 nódulos, 39 de alta sospecha).
with np.load(base/"cortes"/"test.npz",allow_pickle=False) as d:
    x,y,ids = d["x"],d["y"],d["registro"]
if (x.shape!=(77,5,64,64) or y.shape!=(77,) or ids.shape!=(77,) or
    len(set(ids))!=77 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or y.sum()!=39):
    raise ValueError("Revisar test.npz")
# Matriz de puntuaciones p: una fila por nódulo y una columna por semilla.
# Se rellena desde predicciones.csv comprobando que cada valor es coherente
# (sin duplicados, entre 0 y 1 y con la predicción igual a puntuación >= 0,5).
pos = {int(r):i for i,r in enumerate(ids)}
p = np.full((77,3), np.nan)
with (ev/"predicciones.csv").open(encoding="utf-8-sig",newline="") as file:
    for row in csv.DictReader(file):
        if row["modelo"]!="CNN_3":
            continue
        i,j = pos[int(row["registro"])],seeds.index(int(row["semilla"]))
        s = float(row["puntuacion"])
        if (not np.isnan(p[i,j]) or not 0<=s<=1 or int(row["caso"])!=i+1
            or int(row["referencia"])!=y[i] or int(row["prediccion"])!=int(s>=.5)):
            raise ValueError(f"Predicción incoherente o duplicada en caso {i+1}")
        p[i,j]=s
if np.isnan(p).any():
    raise ValueError("Faltan predicciones")
# Identificación de predicciones incorrectas: err[i, j] es True si el modelo de
# la semilla j falla en el nódulo i. n cuenta los fallos de cada nódulo (0 a 3).
err = (p>=.5)!=y[:,None]
n = err.sum(axis=1)
# Falsos positivos (referencia baja) y falsos negativos (referencia alta) de
# cada semilla. Se comprueba que coinciden con la evaluación registrada.
fp,fn = (err[y==k].sum(axis=0).tolist() for k in (0,1))
if fp!=[3,3,3] or fn!=[4,2,1]:
    raise ValueError(f"Resultados distintos de la ejecución esperada: FP {fp}, FN {fn}")
# Casos con al menos un fallo, ordenados de más a menos fallos.
idx = sorted(np.flatnonzero(n),key=lambda i:(-n[i],-int(y[i]),i))
out.mkdir(exist_ok=True,parents=True)
with (out/"casos.csv").open("w",encoding="utf-8-sig",newline="") as file:
    w=csv.writer(file)
    w.writerow(["caso","registro","referencia","tipo_error","fallos","semillas_con_error","p42","p43","p44"])
    for i in idx:
        w.writerow([i+1,ids[i],y[i],"FN" if y[i] else "FP",n[i]," ".join(str(s) for s,b in zip(seeds,err[i]) if b),*p[i]])
# Resumen de errores repetidos y puntuales.
lines=[f"CNN-3 | Test | {len(idx)} de 77 nódulos con algún fallo | 16 errores acumulados"]
for k in (3,2,1):
    lines.append(f"Fallos en {k}/3 semillas: {sum(n==k)} casos (FN {sum((n==k)&(y==1))}, FP {sum((n==k)&(y==0))})")
lines.append(f"Aciertos en las tres: {sum(n==0)}")
# Paneles de 4 casos por imagen: puntuación de cada semilla y los tres cortes
# de entrada (índices 1, 2 y 3, los que usa CNN_3).
for start in range(0,len(idx),4):
    block=idx[start:start+4]
    fig,axes=plt.subplots(len(block),4,figsize=(12,1.1+2.35*len(block)),squeeze=False,
                          gridspec_kw={"width_ratios":[1.85,1,1,1]},layout="constrained")
    fig.suptitle("CNN-3   /   Test   ·   Puntuación de alta sospecha ≥ 0,5 → alta",fontsize=16)
    for r,i in enumerate(block):
        a=axes[r,0]
        a.axis("off")
        tipo="FN · Alta → Baja" if y[i] else "FP · Baja → Alta"
        a.text(.03,.84,f"Caso {i+1}   |   {n[i]}/3 fallos",weight="bold",fontsize=14)
        a.text(.03,.67,tipo,fontsize=13)
        for j,s in enumerate(seeds):
            a.text(.03,.47-.17*j,f"{s}     {p[i,j]:.5f}     "+("Error" if err[i,j] else "Acierto"),
                   color="#ad3028" if err[i,j] else "#006a62",fontsize=12)
        for col,name in enumerate(["Anterior","Central","Posterior"],1):
            a=axes[r,col]
            a.imshow(x[i,col],cmap="gray",vmin=-1.5,vmax=2.5,interpolation="nearest")
            a.axis("off")
            if r==0: a.set_title(name)
    fig.savefig(out/f"panel_{start//4+1:02}.png",dpi=160)
    plt.close(fig)
print(*lines,sep="\n")
(out/"resumen.txt").write_text("\n".join(lines),encoding="utf-8")
print(out)
