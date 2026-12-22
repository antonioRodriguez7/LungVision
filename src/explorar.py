"""LungVision. Auditoría local de imágenes y metadatos de LUNA22-ISMI."""
# Objetivo del archivo: análisis exploratorio del dataset. Descarga los
# metadatos publicados en Zenodo (documentación y tablas), revisa todos los
# volúmenes de TAC del ZIP (formato, dimensiones, valores válidos y duplicados)
# y genera una figura de control con varios cortes de un volumen.
# Resultado: resultados/exploracion.json y resultados/cortes.png.
from src.preparar import BASE, DATOS, SALIDA, NOMBRE, tabla, verificar
from pathlib import Path
from collections import Counter
import gzip, hashlib, json, zipfile, urllib.request, re
import numpy as np
import matplotlib
# Backend sin ventana: las figuras se guardan directamente en archivo.
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REGISTRO = 'https://zenodo.org/api/records/6559584'
URL = 'https://zenodo.org/records/6559584/files/'
MD = 'instructions.md'

# Descarga una URL con un tamaño máximo. Rechaza la respuesta si es demasiado
# grande o si parece una página HTML en lugar del archivo esperado.
def descargar(url, limite):
    with urllib.request.urlopen(url, timeout=30) as f:
        b = f.read(limite+1)
    if len(b)>limite or b.lstrip().startswith(b'<'):
        raise ValueError('Respuesta inesperada')
    return b

# Descarga los documentos y tablas pequeñas del registro de Zenodo,
# comprobando el MD5 de cada uno. Muestra las instrucciones del dataset
# y devuelve un resumen de cada tabla CSV/TSV (usando tabla() de preparar.py).
def documentos():
    carpeta = DATOS/'metadatos'
    carpeta.mkdir(exist_ok=True,parents=True)
    archivos = {MD:'db674e5feb5c41f20b6c4c53f1c59d5d'}
    # Consultamos el índice de Zenodo y añadimos solo archivos de texto/tablas
    # de tamaño razonable que tengan un MD5 publicado.
    try:
        fichas = json.loads(descargar(REGISTRO, 2000000))['files']
        print('Registro de Zenodo:', [f['key'] for f in fichas])
        for f in fichas:
            n = f['key']
            if re.fullmatch(r'[\w .-]+\.(?:csv|tsv|json|txt|md|xlsx)',n,re.I) and f['size']<=16000000 and f['checksum'].startswith('md5:'):
                archivos[n] = f['checksum'][4:]
    except Exception as e:
        print('No se pudo consultar el índice de Zenodo:',e)
    # Descarga y verificación de integridad de cada documento.
    for nombre, md5 in archivos.items():
        p = carpeta/nombre
        try:
            if not p.exists():
                b = descargar(URL+urllib.parse.quote(nombre)+'?download=1',16000000)
                if hashlib.md5(b).hexdigest()!=md5:
                    raise ValueError('No coincide la suma de verificación')
                p.write_bytes(b)
            verificar(p,md5)
        except Exception as e:
            print('Revisar manualmente',nombre,e)
    if (carpeta/MD).exists():
        print((carpeta/MD).read_text(encoding='utf-8-sig',errors='replace')[:3500])
    else:
        print('Consulta instructions.md en https://zenodo.org/records/6559584')
    # Resumen de las tablas descargadas.
    tablas={}
    for p in carpeta.iterdir():
        if p.suffix.lower() in ('.csv','.tsv') and p.stat().st_size<=16000000:
            t=tabla(p.read_bytes())
            tablas[p.name]=t
            print(p.name,t['filas'],'filas. Columnas:',[c['nombre'] for c in t['columnas']][:30])
    return tablas

# Convierte los bytes de un archivo interno en un array de NumPy.
# Reconoce el formato por su cabecera: .npy o NIfTI (formato habitual de
# imagen médica). Los volúmenes NIfTI se reordenan con transpose(2,1,0) para
# dejar el eje de los cortes en primer lugar.
def leer(b):
    if b.startswith(b'\x93NUMPY'):
        import io
        return np.load(io.BytesIO(b),allow_pickle=False)
    if b[344:348]==b'n+1\x00' or b[4:8]==b'n+2\x00':
        import nibabel as nib
        clase=nib.Nifti1Image if b[344:348]==b'n+1\x00' else nib.Nifti2Image
        return clase.from_bytes(b).get_fdata(dtype=np.float32).transpose(2,1,0)
    raise ValueError('Formato interno no reconocido')

# Auditoría de todos los volúmenes comprimidos (.gz) del ZIP.
# Para cada uno comprueba que tenga 3 dimensiones (64 x 128 x 128), que sus
# valores sean finitos y que no sea una imagen constante. También detecta
# duplicados exactos comparando una huella SHA-256 de cada volumen.
# Devuelve un diccionario con las distribuciones de formatos, formas e incidencias.
def auditar(ruta, salida):
    formas=Counter()
    vistos=set()
    fallos=Counter()
    formatos=Counter()
    ejemplo=None
    validos=0
    with zipfile.ZipFile(ruta) as z:
        lista=[a for a in z.infolist() if a.filename.lower().endswith('.gz') and '__MACOSX' not in a.filename]
        for i,a in enumerate(lista,1):
            formatos[''.join(Path(a.filename).suffixes[-2:])]+=1
            try:
                b=gzip.decompress(z.read(a))
                x=leer(b)
                formas[str(x.shape)]+=1
                if x.ndim!=3 or sorted(x.shape)!=[64,128,128]:
                    raise ValueError('Dimensiones inesperadas')
                if not np.isfinite(x).all() or x.max()==x.min():
                    raise ValueError('Volumen constante o no finito')
                # Colocamos el eje de 64 cortes en primer lugar.
                x=np.moveaxis(x,x.shape.index(64),0)
                # La huella del contenido permite contar volúmenes repetidos.
                vistos.add(hashlib.sha256(np.ascontiguousarray(x,dtype='<f4')).digest())
                validos+=1
                if ejemplo is None:
                    ejemplo=x.copy()
            except ModuleNotFoundError:
                raise
            except Exception as e:
                fallos[str(e)[:90]]+=1
                if i==1:
                    print('Primer archivo:',e)
            if i%200==0:
                print(i,'/',len(lista),flush=True)
    # Figura de control visual: cinco cortes centrales del primer volumen válido.
    # El contraste se ajusta con los percentiles 1 y 99,9 para evitar que los
    # valores extremos oscurezcan la imagen.
    if ejemplo is not None:
        fig,axs=plt.subplots(1,5,figsize=(12,3),layout='constrained')
        lo,hi=np.percentile(ejemplo,[1,99.9])
        for ax,k in zip(axs,[28,30,32,34,36]):
            ax.imshow(ejemplo[k],cmap='gray',vmin=lo,vmax=hi)
            ax.set_title(f'Corte {k+1} de 64')
            ax.axis('off')
        fig.suptitle('LungVision  |  Control visual de un volumen sin clasificar')
        fig.savefig(salida/'cortes.png',dpi=160)
        plt.close(fig)
    return dict(archivos=len(lista),formatos=dict(formatos),formas=dict(formas),validos=validos,
                duplicados_exactos=validos-len(vistos),incidencias=dict(fallos),vista_generada=ejemplo is not None)

# Ejecución principal: metadatos, auditoría de imágenes y guardado del informe.
if __name__=='__main__':
    SALIDA.mkdir(exist_ok=True)
    t=documentos()
    resumen=auditar(DATOS/NOMBRE,SALIDA)
    print(json.dumps(resumen,ensure_ascii=False,indent=2)[:1200])
    resumen['tablas']=t
    (SALIDA/'exploracion.json').write_text(json.dumps(resumen,ensure_ascii=False,indent=2),encoding='utf8')
    print('Informe en resultados/exploracion.json. Etiquetas pendientes de confirmar.')
