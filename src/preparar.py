"""Primera inspección de LUNA22-ISMI. No modifica los datos originales."""
# Objetivo del archivo: descargar el conjunto de datos LUNA22-ISMI (LIDC-IDRI)
# desde Zenodo, comprobar que el archivo descargado está completo y hacer una
# primera inspección de su contenido sin descomprimirlo ni modificarlo.
# Las funciones verificar() y tabla() se reutilizan después en explorar.py.
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import urllib.request
from zipfile import ZipFile, BadZipFile

# Rutas y constantes de la descarga. El MD5 es la huella publicada en Zenodo
# para el ZIP y sirve para comprobar que el archivo no está incompleto ni alterado.
BASE = Path(__file__).resolve().parent.parent
NOMBRE = "LIDC-IDRI_1176.zip"
URL = "https://zenodo.org/records/6559584/files/" + NOMBRE + "?download=1"
MD5 = "4b247b69de74a8df58912a7395944cc1"
DATOS = BASE / "data"
SALIDA = BASE / "resultados"
# Tamaño de cada bloque de lectura/escritura (1 MiB).
BLOQUE = 1024 * 1024


# Comprobación de integridad: calcula el MD5 del archivo y lo compara con el
# esperado. Si no coinciden, la descarga está corrupta o es otro archivo.
def verificar(ruta, esperado):
    with ruta.open("rb") as f:
        calculado = hashlib.file_digest(f, "md5").hexdigest()
    if calculado != esperado:
        raise ValueError(f"Archivo incompleto o distinto del publicado. Revisa {ruta} antes de repetir.")


# Obtiene el ZIP del dataset y devuelve su ruta local.
# Si ya existe, solo lo verifica; si hay una descarga parcial (.part) completa,
# la renombra; en otro caso descarga el archivo desde cero.
def obtener():
    DATOS.mkdir(exist_ok=True)
    destino = DATOS / NOMBRE
    if destino.exists():
        print("Verificando el archivo existente...")
        verificar(destino, MD5)
        return destino
    parcial = destino.with_suffix(".zip.part")
    if parcial.exists():
        try:
            verificar(parcial, MD5)
            parcial.rename(destino)
            return destino
        except ValueError:
            print("Descarga anterior incompleta. Se reinicia desde cero.")
    # Comprobamos que hay espacio suficiente antes de empezar.
    if shutil.disk_usage(DATOS).free < 2 * 1024**3:
        raise OSError("Se necesitan al menos 2 GiB libres para la descarga.")
    print("Descargando LUNA22-ISMI desde Zenodo...", flush=True)
    with urllib.request.urlopen(URL, timeout=120) as entrada:
        # Si el servidor responde con una página web (por ejemplo, un error),
        # se detiene la descarga en lugar de guardar un ZIP falso.
        if 'html' in entrada.headers.get('Content-Type', '').lower():
            raise ValueError("El servidor ha devuelto una página en lugar del ZIP.")
        # Descarga por bloques en un archivo temporal .part, mostrando el
        # progreso cada 50 MiB. Así no se carga el ZIP entero en memoria.
        with parcial.open("wb") as salida:
            total = 0
            aviso = 50
            while bloque := entrada.read(BLOQUE):
                salida.write(bloque)
                total += len(bloque)
                if total >= aviso * BLOQUE:
                    print(f"{total // BLOQUE} MiB", flush=True)
                    aviso += 50
    # Solo se da por buena la descarga si el MD5 coincide.
    verificar(parcial, MD5)
    parcial.rename(destino)
    return destino


# Resume una tabla CSV/TSV recibida como bytes.
# Devuelve el número de filas, las filas con un número de columnas distinto
# a la cabecera y, por columna, los valores distintos y vacíos. Para columnas
# con pocos valores (posibles categorías) guarda también sus frecuencias.
def tabla(datos):
    # Intentamos UTF-8 y, si falla, latin1 para no depender de la codificación.
    try:
        contenido = datos.decode("utf-8-sig")
    except UnicodeDecodeError:
        contenido = datos.decode("latin1")
    # Detectamos automáticamente el separador (coma, punto y coma, tabulador o barra).
    try:
        sep = csv.Sniffer().sniff(contenido[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = max(",;\t|", key=contenido.splitlines()[0].count) if contenido.strip() else ","
    filas = csv.reader(io.StringIO(contenido), delimiter=sep)
    cab = next(filas, [])
    contadores = [Counter() for _ in cab]
    n = irregulares = 0
    # Recorremos las filas contando los valores de cada columna.
    for fila in filas:
        if not fila:
            continue
        n += 1
        if len(fila) != len(cab):
            irregulares += 1
        for i, contador in enumerate(contadores):
            contador[fila[i].strip() if i < len(fila) else ""] += 1
    columnas = []
    for nombre, c in zip(cab, contadores):
        col = dict(nombre=nombre, distintos=len(c)-int("" in c), vacios=c[""])
        # Las frecuencias solo se guardan en columnas categóricas pequeñas y que
        # no sean identificadores, para no volcar datos innecesarios.
        if 0 < len(c) <= 12 and not any(k in nombre.lower() for k in ("id","patient","name","path")):
            col["frecuencias"] = dict(c)
        columnas.append(col)
    return dict(filas=n, filas_irregulares=irregulares, columnas=columnas)


# Inspección inicial del ZIP sin extraerlo: cuenta los archivos por extensión,
# guarda un inventario (ruta y tamaño) y resume las tablas pequeñas que contenga.
# Escribe inventario.csv y resumen.json en la carpeta de salida.
def inspeccionar(ruta, salida):
    salida.mkdir(exist_ok=True, parents=True)
    with ZipFile(ruta) as z:
        # Ignoramos carpetas y metadatos de macOS (__MACOSX).
        archivos = [a for a in z.infolist() if not a.is_dir() and "__MACOSX" not in a.filename]
        tipos = Counter(Path(a.filename).suffix.lower() or "sin extensión" for a in archivos)
        resumen = dict(archivo=ruta.name, extensiones=dict(tipos), tablas={})
        print("Archivos por extensión:", dict(tipos))
        with (salida / "inventario.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ruta", "bytes"])
            for a in archivos:
                w.writerow([a.filename, a.file_size])
                # Solo se analizan tablas de hasta 16 MiB.
                if a.filename.lower().endswith((".csv",".tsv")) and a.file_size <= 16*BLOQUE:
                    t = tabla(z.read(a))
                    resumen["tablas"][a.filename] = t
                    if len(resumen["tablas"]) <= 5:
                        print(Path(a.filename).name, "| filas:", t["filas"], "| irregulares:", t["filas_irregulares"])
                        for col in t["columnas"][:35]:
                            print(col["nombre"], "| distintos:", col["distintos"], "| vacíos:", col["vacios"])
        if not resumen["tablas"]:
            print("No se encontraron tablas CSV/TSV pequeñas. Revisar inventario.")
    (salida / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Informe guardado en", salida)


# Ejecución principal: descarga/verificación y después inspección.
# Ante cualquier error se explica cómo descargar el ZIP manualmente.
if __name__ == "__main__":
    try:
        archivo = obtener()
        print("Integridad verificada. Inspeccionando contenido...")
        inspeccionar(archivo, SALIDA)
    except (OSError, ValueError, BadZipFile, csv.Error, EOFError) as error:
        print("ERROR:", error)
        print("Si falla la descarga, abre https://zenodo.org/records/6559584")
        print("Guarda el ZIP sin extraer en", DATOS / NOMBRE, "y repite el comando.")
        sys.exit(1)
