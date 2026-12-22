"""Visor local del experimento LungVision. Sin entrenamiento ni subida de datos."""
# Objetivo del archivo: aplicación web sencilla (Streamlit) para mostrar el
# modelo CNN_3 sobre los 77 nódulos de test, caso a caso.
# Streamlit vuelve a ejecutar este script de arriba abajo cada vez que el
# usuario pulsa un botón o cambia un control. Por eso se usa:
#   - una caché para no repetir la inferencia en cada interacción,
#   - st.session_state para recordar el caso y la fase en la que está el usuario.
# La aplicación no entrena ni modifica nada: carga los pesos guardados,
# recalcula las puntuaciones y comprueba que coinciden con la evaluación.
import streamlit as st
import pandas as pd
import numpy as np
import torch
import src.gradcam as g
import matplotlib.pyplot as plt

st.set_page_config(page_title="LungVision",page_icon="🫁",layout="wide")
# Carpeta del experimento evaluado y semillas de los tres modelos CNN_3.
exp=g.ROOT/"experimentos"/g.RUN
seeds=g.SEEDS
sea="#42dfc5"
blue="#78adff"
# Estilos visuales de la página (CSS).
st.markdown("""<style>
.block-container{max-width:960px;padding-top:2rem}
[data-testid="stMetric"]{background:#102638;padding:16px;border:1px solid #224359;border-radius:14px}
[data-testid="stMetricValue"]{color:#65e8d0}
h1,h2,h3{letter-spacing:-.03em}
</style>""",unsafe_allow_html=True)

# Inferencia sobre todo el test con los tres modelos CNN_3 (semillas 42, 43, 44).
# Para cada semilla se crea la arquitectura, se cargan sus pesos, se pone en
# modo eval y se calculan las puntuaciones y los mapas Grad-CAM con gradcam.py.
# Las puntuaciones deben coincidir con las de predicciones.csv.
# Devuelve las imágenes, las etiquetas, las puntuaciones (77 x 3) y los mapas.
# @st.cache_resource guarda el resultado y lo reutiliza en las siguientes
# ejecuciones del script. El argumento "firma" (fechas de modificación de los
# archivos) hace que la caché se renueve si cambian los datos o los pesos.
@st.cache_resource
def inferencia(firma):
    x,t,ids=g.cnn.cargar("test",77,39,3)
    y=t.numpy().astype(int)
    p=g.leer(ids,y)
    mapas=[]
    for j,s in enumerate(seeds):
        net=g.cnn.crear_modelo(3)
        net.load_state_dict(torch.load(exp/f"CNN_3_{s}"/"pesos.pt",map_location="cpu",weights_only=True))
        score,h,_=g.calcular(net.eval(),x)
        if not np.allclose(score,p[:,j],atol=1e-5,rtol=0) or np.any((score>=.5)!=(p[:,j]>=.5)):
            raise ValueError(f"Las predicciones de la semilla {s} no coinciden con la evaluación.")
        mapas.append(h)
    return x.numpy(),y,p,np.stack(mapas,axis=1)

st.markdown("""<style>
header[data-testid="stHeader"]{visibility:hidden}
[data-testid="stImage"] img{border-radius:16px}
.stButton button{min-height:46px;border-radius:12px}
</style>""",unsafe_allow_html=True)
st.title("LungVision")
st.caption("Demostración académica · Clasificación de sospecha radiológica")
# Carga de modelos y datos. Si falta algún archivo, se muestra un aviso y se
# detiene la aplicación en lugar de fallar.
try:
    files=[g.EV/"predicciones.csv",g.ROOT/"cortes"/"test.npz"]+[exp/f"CNN_3_{s}"/"pesos.pt" for s in seeds]
    with st.spinner("Preparando los 77 casos…"):
        x,y,p,maps=inferencia(tuple(f.stat().st_mtime_ns for f in files))
except (OSError,ValueError,RuntimeError,KeyError) as err:
    st.error("Abre esta versión desde la carpeta original de LungVision con sus datos y modelos.")
    st.caption(str(err))
    st.stop()

# Estado de la sesión: caso seleccionado y fase de la demostración
# (0 = sin predicción, 1 = predicción mostrada, 2 = comprobación de acierto).
state=st.session_state
def reset():
    state.fase=0
    state.mapa=False
    state.corte="Central"
# Avanza o retrocede de caso de forma circular (del 77 se vuelve al 1).
def move(step):
    state.caso=(state.caso-1+step)%len(y)+1
    reset()
def advance():
    state.fase+=1
if "caso" not in state:
    state.caso=1
    reset()
# Selección de casos: botones anterior/siguiente y desplegable.
a,b,c=st.columns([1,2,1])
a.button("← Anterior",on_click=move,args=(-1,),width="stretch")
b.selectbox("Elegir caso",range(1,len(y)+1),format_func=lambda k:f"Caso {k} de {len(y)}",key="caso",on_change=reset,label_visibility="collapsed")
c.button("Siguiente →",on_click=move,args=(1,),width="stretch")
i=state.caso-1
# Combinación de las tres semillas: media aritmética de las tres puntuaciones
# de alta sospecha (no es una votación por mayoría).
# Umbral de clasificación: si la media es >= 0,5 se muestra "alta".
# Esta predicción conjunta es propia de la aplicación; las métricas del estudio
# (F1 medio) se calcularon por separado para cada entrenamiento.
score=float(p[i].mean())
high=int(score>=.5)
# Formatea una puntuación como porcentaje con coma decimal.
def pct(q):
    return f"{q:.2%}".replace(".",",")
left,right=st.columns([1,1.12],gap="large")
# Columna derecha: predicción en varias fases.
with right:
    if state.fase==0:
        st.subheader("¿Qué dirá la IA?")
        st.write("La IA combina tres cortes del mismo nódulo y lo clasifica como de baja o alta sospecha.")
        st.button("Ver predicción",type="primary",width="stretch",on_click=advance)
    else:
        st.caption("PREDICCIÓN CONJUNTA")
        st.subheader("Sospecha "+g.LABEL[high].lower())
        # Cálculo de los porcentajes: la barra "Alta" es la puntuación media y
        # la barra "Baja" su complemento (1 - puntuación). Son puntuaciones del
        # modelo, no probabilidades clínicas.
        for label,q,color in [("Baja",1-score,sea),("Alta",score,"#8db6ff")]:
            st.markdown(f'<div style="font-size:18px;margin-top:8px">{label}<b style="float:right">{pct(q)}</b></div><div style="height:12px;background:#23384a;border-radius:10px;margin:6px 0 16px"><div style="height:100%;width:{q:.4%};background:{color};border-radius:10px"></div></div>',unsafe_allow_html=True)
        st.caption("Son puntuaciones de la IA. No indican la probabilidad de tener cáncer.")
        if state.fase==1:
            st.button("¿Ha acertado?",type="primary",width="stretch",on_click=advance)
        else:
            # Comprobación de acierto o error frente a la referencia de los radiólogos.
            ok=high==y[i]
            (st.success if ok else st.error)(("Ha acertado. " if ok else "Se ha equivocado. ")+"Los radiólogos indicaron sospecha "+g.LABEL[y[i]].lower()+".")
            st.button("Probar otro caso →",type="primary",width="stretch",on_click=move,args=(1,))
# Columna izquierda: imagen del nódulo y, opcionalmente, el mapa Grad-CAM.
with left:
    if "corte" not in state: state.corte="Central"
    slot=st.empty()
    # El mapa de calor solo se puede activar después de ver la predicción.
    show=state.fase>0 and st.toggle("Mostrar mapa de calor",key="mapa")
    if show:
        # Con el mapa activo se elige la semilla y se usa el corte central (k=1).
        seed=st.selectbox("Entrenamiento",seeds,format_func=lambda s:f"Modelo {seeds.index(s)+1} · semilla {s}")
        k=1
    else:
        opts=["Anterior","Central","Posterior"]
        k=opts.index(st.radio("Corte visible",opts,key="corte",horizontal=True,label_visibility="collapsed"))
        seed=42
    # Convierte el corte normalizado a escala de grises entre 0 y 1 (en RGB).
    img=np.repeat(np.clip((x[i,k]+1.5)/4,0,1)[...,None],3,axis=-1)
    # Visualización de Grad-CAM: se muestra el mapa de la clase predicha por la
    # combinación, para el modelo de la semilla elegida. Se mezcla con la imagen
    # con una transparencia que crece con la intensidad del mapa.
    if show:
        h=maps[i,seeds.index(seed),high]
        alpha=.8*np.sqrt(h)[...,None]
        img=img*(1-alpha)+plt.get_cmap("inferno")(h)[...,:3]*alpha
        st.caption("El amarillo destaca zonas que apoyan la clase mostrada en este modelo. El mapa combina los tres cortes y no delimita el nódulo." if h.any() else "Sin aporte positivo visible para esta clase.")
    slot.image(np.clip(img,0,1),width="stretch")
# Explicación del cálculo con la puntuación individual de cada semilla.
if state.fase:
    with st.expander("Cómo se obtiene el resultado"):
        st.write("Usamos la media de las tres puntuaciones de alta sospecha. A partir del 50 % se muestra alta. La puntuación de baja es el complemento.")
        for s,q in zip(seeds,p[i]):
            st.write(f"Semilla {s} · Alta {pct(q)} · Baja {pct(1-q)}")
        st.caption("Esta combinación es una ayuda para la demo. El F1 del estudio se calculó por separado para cada entrenamiento.")
