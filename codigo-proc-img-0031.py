
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# PROYECTO: PROCESAMIENTO DE IMAGENES
# ALUMNO: AREVALO RAFAEL NC:0031
# PRACTICA: UIII ACT 9
# ==========================================

# Rutas
BASE = Path(__file__).resolve().parent

CARPETA_IMAGENES = BASE / "imagenes-originales"
CARPETA_RESULTADOS = BASE / "resultados-img-0031"

RUTA_ORIGINAL = CARPETA_IMAGENES / "imagen-original-0031.jpg"
RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0031.jpg"

CARPETA_RESULTADOS.mkdir(exist_ok=True)

# ==========================================
# 1. CARGAR IMAGENES
# ==========================================

imagen = cv2.imread(str(RUTA_ORIGINAL))
imagen_b = cv2.imread(str(RUTA_SECUNDARIA))

if imagen is None:
    raise FileNotFoundError(
        f"No se encontro: {RUTA_ORIGINAL}"
    )

if imagen_b is None:
    raise FileNotFoundError(
        f"No se encontro: {RUTA_SECUNDARIA}"
    )

# Ajustar la imagen secundaria al tamaño principal
# para permitir las operaciones entre ambas.
alto, ancho = imagen.shape[:2]

imagen_b = cv2.resize(
    imagen_b,
    (ancho, alto),
    interpolation=cv2.INTER_AREA
)

print("PROCESAMIENTO DE IMAGENES")
print("Imagen principal: Leonardo da Vinci")
print("Dimensiones:", ancho, "x", alto)

# ==========================================
# 2. FUNCION PARA GUARDAR RESULTADOS
# ==========================================

def guardar(nombre, resultado):

    ruta = CARPETA_RESULTADOS / nombre

    if not cv2.imwrite(str(ruta), resultado):
        raise OSError(f"No se pudo guardar: {nombre}")

    print("Guardado:", nombre)


# ==========================================
# 3. IMAGEN ORIGINAL
# ==========================================

guardar("00-imagen-original.jpg", imagen)


# ==========================================
# 4. TRASLACION
# ==========================================

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

traslacion = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar("01-traslacion.jpg", traslacion)


# ==========================================
# 5. ROTACIONES
# ==========================================

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    rotacion = cv2.warpAffine(
        imagen,
        matriz,
        (ancho, alto)
    )

    guardar(
        f"02-rotacion-{angulo}-grados.jpg",
        rotacion
    )


# ==========================================
# 6. VOLTEO HORIZONTAL Y VERTICAL
# ==========================================

horizontal = cv2.flip(imagen, 1)
guardar("03-volteo-horizontal.jpg", horizontal)

vertical = cv2.flip(imagen, 0)
guardar("04-volteo-vertical.jpg", vertical)


# ==========================================
# 7. CIZALLAMIENTO HORIZONTAL
# ==========================================

matriz_h = np.float32([
    [1, 0.3, 0],
    [0, 1, 0]
])

cizallamiento_h = cv2.warpAffine(
    imagen,
    matriz_h,
    (ancho, alto)
)

guardar(
    "05-cizallamiento-horizontal.jpg",
    cizallamiento_h
)


# ==========================================
# 8. CIZALLAMIENTO VERTICAL
# ==========================================

matriz_v = np.float32([
    [1, 0, 0],
    [0.3, 1, 0]
])

cizallamiento_v = cv2.warpAffine(
    imagen,
    matriz_v,
    (ancho, alto)
)

guardar(
    "06-cizallamiento-vertical.jpg",
    cizallamiento_v
)


# ==========================================
# 9. ESCALADO
# ==========================================

acercar = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar("07-escalado-acercar.jpg", acercar)


alejar = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar("08-escalado-alejar.jpg", alejar)


# ==========================================
# 10. SUMA DE IMAGENES
# ==========================================

suma = cv2.add(imagen, imagen_b)

guardar("09-suma.jpg", suma)


# ==========================================
# 11. RESTA DE IMAGENES
# ==========================================

resta = cv2.subtract(imagen, imagen_b)

guardar("10-resta.jpg", resta)


# ==========================================
# 12. MULTIPLICACION
# ==========================================

multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)

guardar("11-multiplicacion.jpg", multiplicacion)


# ==========================================
# 13. DIVISION
# ==========================================

divisor = np.where(
    imagen_b == 0,
    1,
    imagen_b
).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar("12-division.jpg", division)


# ==========================================
# 14. ENMASCARAMIENTO
# ==========================================

mascara = np.zeros(
    (alto, ancho),
    dtype=np.uint8
)

centro_mascara = (ancho // 2, alto // 2)

radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

enmascaramiento = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar("13-enmascaramiento.jpg", enmascaramiento)


# ==========================================
# 15. FUSION DE IMAGENES
# ==========================================

fusion = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar("14-fusion.jpg", fusion)


# ==========================================
# 16. FINALIZAR
# ==========================================

print("\n================================")
print("PRACTICA TERMINADA CORRECTAMENTE")
print("================================")
print("Total de resultados: 17")
print("Carpeta:", CARPETA_RESULTADOS)

# Mostrar imagen original
cv2.imshow("Leonardo da Vinci - Original", imagen)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("Arevalo Rafael NC:0031")