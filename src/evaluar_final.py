"""LungVision. Evaluación cerrada sin entrenamiento ni ajuste sobre test."""
# Objetivo del archivo: evaluación final sobre el conjunto de test.
# Se cargan los modelos ya entrenados en experimentos.py (5 configuraciones x
# 3 semillas) y el MLP, y se miden sobre los 77 nódulos de test.
# Diferencia con el entrenamiento: aquí no se actualiza ningún peso ni se
# elige nada mirando el test. El modelo principal (CNN_3) y el umbral (0,5)
# se fijaron antes, a partir de validación, y quedan registrados en protocolo.json.
# Las métricas se calculan por separado para cada entrenamiento (cada semilla)
# y después se resumen con media y desviación estándar.
import csv
import json
import sys
import re
import src.entrenar_cnn as cnn
import src.entrenar_mlp as mlp
import numpy as np
import torch
import matplotlib.pyplot as plt

RESULTADOS=cnn.RAIZ/"resultados"
# Modelo principal, elegido por mayor F1 medio de validación.
PRINCIPAL="CNN_3"
# Semilla cuyos resultados se usan para las figuras.
SEMILLA_DEMO=42
# Configuraciones a evaluar y número de canales de entrada de cada una.
MODELOS={"CNN_1":1,"CNN_3":3,"CNN_5":5,"CNN_1_sin_dropout":1,"CNN_1_volteo":1}
SEMILLAS=(42,43,44)

# Guarda una lista de diccionarios como CSV.
def guardar(ruta,filas):
    with ruta.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

# Comprobación previa: las particiones tienen los recuentos esperados, no se
# solapan (serie, registro ni imagen) y coinciden con los .npz que usa la red.
def verificar_particiones():
    series=set()
    ids=set()
    rutas=set()
    for parte,n,altas,ns in [("train",358,177,247),("val",77,38,53),("test",77,39,53)]:
        with (RESULTADOS/"particiones"/(parte+".csv")).open(encoding="utf-8-sig",newline="") as f:
            filas=list(csv.DictReader(f))
        grupo={r["serie"] for r in filas}
        registros=[int(r["registro"]) for r in filas]
        imagenes={r["ruta"] for r in filas}
        etiquetas=[int(r["etiqueta"]) for r in filas]
        if len(filas)!=n or len(grupo)!=ns or len(set(registros))!=n or len(imagenes)!=n or sum(etiquetas)!=altas:
            raise ValueError("Revisar recuentos en "+parte)
        if series & grupo or ids.intersection(registros) or rutas & imagenes:
            raise ValueError("Solapamiento en "+parte)
        series.update(grupo)
        ids.update(registros)
        rutas.update(imagenes)
        with np.load(cnn.DATOS/(parte+".npz"),allow_pickle=False) as d:
            if d["registro"].tolist()!=registros or d["y"].tolist()!=etiquetas:
                raise ValueError("El CSV y los datos no coinciden en "+parte)

# Recupera los modelos entrenados: crea la arquitectura vacía con
# crear_modelo() y carga en ella los pesos guardados (state_dict).
# Comprueba que la configuración guardada corresponde a la esperada.
# Devuelve una lista de tuplas (nombre, semilla, canales, red en modo eval).
def cargar_modelos(origen):
    lista=[]
    for nombre,k in MODELOS.items():
        for semilla in SEMILLAS:
            carpeta=origen/f"{nombre}_{semilla}"
            info=json.loads((carpeta/"resumen.json").read_text(encoding="utf-8"))
            if (info["modelo"],info["semilla"],info["canales"])!=(nombre,semilla,k):
                raise ValueError("Configuración incorrecta en "+str(carpeta))
            red=cnn.crear_modelo(k)
            red.load_state_dict(torch.load(carpeta/"pesos.pt",map_location="cpu",weights_only=True))
            # eval(): modo evaluación, con el Dropout desactivado.
            lista.append((nombre,semilla,k,red.eval()))
    # El MLP de referencia solo se entrenó con la semilla 42.
    red=mlp.crear_modelo()
    red.load_state_dict(torch.load(RESULTADOS/"mlp"/"mlp.pt",map_location="cpu",weights_only=True))
    lista.append(("MLP",42,1,red.eval()))
    return lista

# Figuras del modelo principal (CNN_3, semilla 42) en test.
def figuras(destino,x,y,p,m):
    # Matriz de confusión: filas = referencia, columnas = predicción.
    #   [[VN, FP],
    #    [FN, VP]]
    # Los porcentajes son por fila: en la fila "Alta" el acierto equivale a la
    # sensibilidad y en la fila "Baja" a la especificidad.
    matriz=np.array([[m["VN"],m["FP"]],[m["FN"],m["VP"]]])
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    ax.imshow(matriz,cmap="Blues",vmin=0,vmax=39)
    for (i,j),v in np.ndenumerate(matriz):
        ax.text(j,i,f"{v}\n{v/matriz[i].sum():.1%}",ha="center",va="center",fontsize=16,
                color="white" if v>22 else "#13243a")
    ax.set_xticks([0,1],["Baja","Alta"])
    ax.set_yticks([0,1],["Baja","Alta"])
    ax.set(xlabel="Sospecha predicha",ylabel="Sospecha de referencia",
           title="CNN de tres cortes · Test · Semilla 42\nPorcentajes por fila")
    fig.savefig(destino/"matriz.png",dpi=180)
    plt.close(fig)
    # Paneles de los casos mal clasificados (6 por imagen), mostrando los tres
    # cortes de entrada, el tipo de error (FP o FN) y la puntuación del modelo.
    errores=np.flatnonzero((p>=.5)!=y)
    for inicio in range(0,len(errores),6):
        bloque=errores[inicio:inicio+6]
        fig,ax=plt.subplots(len(bloque),3,figsize=(8,2.4*len(bloque)+1),squeeze=False,layout="constrained")
        for i,j in enumerate(bloque):
            for col in range(3):
                a=ax[i,col]
                a.imshow(x[j,col+1],cmap="gray",vmin=-1.5,vmax=2.5)
                a.set_xticks([])
                a.set_yticks([])
                if i==0:
                    a.set_title(["Anterior","Central","Posterior"][col])
                if col==0:
                    # Referencia alta predicha baja = FN; referencia baja predicha alta = FP.
                    tipo="FN" if y[j] else "FP"
                    a.set_ylabel(f"Caso {j+1} · {tipo}\nPuntuación {p[j]:.3f}",rotation=0,ha="right",va="center")
        fig.suptitle("Errores en test · CNN de tres cortes · Semilla 42")
        fig.savefig(destino/f"errores_{1+inicio//6:02}.png",dpi=150)
        plt.close(fig)

# Evaluación completa. Recibe el identificador (huella) del experimento.
def main(codigo):
    if not re.fullmatch("[a-f0-9]{12}",codigo):
        raise ValueError("Identificador de experimento no válido")
    origen=RESULTADOS/"experimentos"/codigo
    destino=RESULTADOS/"evaluacion_final"/codigo
    modelos=cargar_modelos(origen)
    verificar_particiones()
    destino.mkdir(parents=True,exist_ok=True)
    # Protocolo de evaluación: se deja por escrito qué modelo es el principal,
    # el umbral y el criterio de selección, todos decididos sin usar test.
    protocolo=dict(principal=PRINCIPAL,umbral=0.5,semillas=SEMILLAS,semilla_figuras=SEMILLA_DEMO,
        criterio="Mayor F1 medio de validación. Comparación exploratoria en la misma partición.",
        unidad="Nódulo. Separación por serie, independencia por paciente sin comprobar.",
        referencia="Mediana de sospecha radiológica <=2 o >=4. MLP solo semilla 42.")
    (destino/"protocolo.json").write_text(json.dumps(protocolo,ensure_ascii=False,indent=2),encoding="utf-8")
    # Se cargan los 5 cortes de test y cada modelo toma los que necesita.
    x,y,ids=cnn.cargar("test",77,39,5)
    filas=[]
    casos=[]
    for nombre,semilla,k,red in modelos:
        # MLP: solo el corte central. CNN: 1, 3 o 5 cortes centrados en el central.
        entrada=x[:,2] if nombre=="MLP" else x[:,2-k//2:3+k//2]
        # medir() calcula la matriz de confusión (VP, FP, FN, VN) y las métricas:
        # accuracy, precisión, sensibilidad, especificidad y F1, con umbral 0,5.
        m,p=cnn.medir(red,entrada,y,torch.nn.BCEWithLogitsLoss())
        # Test tiene 39 nódulos de alta (VP+FN) y 38 de baja (VN+FP).
        if not torch.isfinite(p).all() or m["VP"]+m["FN"]!=39 or m["VN"]+m["FP"]!=38:
            raise ValueError("Revisar predicciones")
        filas.append(dict(modelo=nombre,semilla=semilla,**m))
        # Se guarda la puntuación y la predicción de cada caso (predicciones.csv),
        # que después usan analizar_errores.py, gradcam.py y las aplicaciones.
        for i,s in enumerate(p.tolist()):
            casos.append(dict(modelo=nombre,semilla=semilla,caso=i+1,registro=int(ids[i]),
                              referencia=int(y[i]),puntuacion=s,prediccion=int(s>=.5)))
        if nombre==PRINCIPAL:
            print(f"CNN_3 | semilla {semilla} | F1 {m['f1']:.2%} | VP {m['VP']} FP {m['FP']} FN {m['FN']} VN {m['VN']}")
            if semilla==SEMILLA_DEMO:
                figuras(destino,x.numpy(),y.numpy(),p.numpy(),m)
    guardar(destino/"metricas.csv",filas)
    guardar(destino/"predicciones.csv",casos)
    # Resumen por configuración: media y desviación estándar de cada métrica
    # entre las tres semillas. Es la media de tres evaluaciones individuales,
    # no el resultado de combinar las predicciones de los tres modelos.
    resumen=[]
    print("TEST | 77 nódulos de 53 series | F1 medio y desviación entre semillas")
    for nombre in [*MODELOS,"MLP"]:
        grupo=[f for f in filas if f["modelo"]==nombre]
        r=dict(modelo=nombre,repeticiones=len(grupo))
        for clave in ["accuracy","precision","sensibilidad","especificidad","f1","perdida"]:
            v=[f[clave] for f in grupo]
            r[clave]=float(np.mean(v))
            r[clave+"_desv"]=float(np.std(v,ddof=1)) if len(v)>1 else None
        resumen.append(r)
        extra=f"± {100*r['f1_desv']:.2f} pp" if len(grupo)>1 else "(solo semilla 42)"
        print(f"{nombre} | acierto {r['accuracy']:.2%} | precisión {r['precision']:.2%} | sensibilidad {r['sensibilidad']:.2%} | especificidad {r['especificidad']:.2%} | F1 {r['f1']:.2%} {extra}")
    guardar(destino/"resumen.csv",resumen)
    print("Resultados en",destino)

# Por defecto se evalúa el experimento dd99367473b1.
if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "dd99367473b1")
