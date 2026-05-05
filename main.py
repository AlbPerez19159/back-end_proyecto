# backend/main.py
# Backend FastAPI — Generador de modelos STL de arboles

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import trimesh
import numpy as np
import os
import uuid

app = FastAPI(title="Árbol 3D API", version="1.0.0")

# CORS — permite que el frontend en localhost llame al backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carpeta donde se guardan los STL generados
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Sirve los archivos STL como archivos estaticos
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


# --------------------------------------------------
# Modelo de entrada
# --------------------------------------------------
class ArbolParams(BaseModel):
    tipo:     str   = "roble"
    altura:   float = 80.0    # mm en escala real
    tronco:   float = 5.0     # radio del tronco en mm
    ramas:    int   = 4       # iteraciones recursivas
    densidad: int   = 7       # 0-10
    escala:   int   = 87      # 1:escala (ej: 87 = 1:87)
    correo:   str   = ""


# --------------------------------------------------
# Funciones de generacion de geometria
# --------------------------------------------------

def crear_cilindro(inicio: np.ndarray, fin: np.ndarray, radio: float, segmentos: int = 6) -> trimesh.Trimesh:
    """Crea un cilindro orientado entre dos puntos 3D."""
    vec = fin - inicio
    longitud = np.linalg.norm(vec)
    if longitud < 0.01:
        return None

    cilindro = trimesh.creation.cylinder(
        radius=max(radio, 0.1),
        height=longitud,
        sections=segmentos
    )

    # Orienta el cilindro hacia la direccion correcta
    eje_z = np.array([0, 0, 1], dtype=float)
    dir_norm = vec / longitud

    if np.allclose(dir_norm, eje_z):
        rot = np.eye(4)
    elif np.allclose(dir_norm, -eje_z):
        rot = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    else:
        eje_rot = np.cross(eje_z, dir_norm)
        angulo = np.arccos(np.clip(np.dot(eje_z, dir_norm), -1, 1))
        rot = trimesh.transformations.rotation_matrix(angulo, eje_rot)

    # Traslada al punto medio
    centro = (inicio + fin) / 2
    traslacion = trimesh.transformations.translation_matrix(centro)

    cilindro.apply_transform(traslacion @ rot)
    return cilindro


def generar_rama(meshes: list, inicio: np.ndarray, direccion: np.ndarray,
                 longitud: float, radio: float, profundidad: int, max_prof: int,
                 params: ArbolParams):
    """Genera ramas recursivamente usando L-system simplificado."""
    if profundidad > max_prof or longitud < 0.5:
        return

    fin = inicio + direccion * longitud

    # Crea el cilindro de esta rama
    cil = crear_cilindro(inicio, fin, radio)
    if cil is not None:
        meshes.append(cil)

    # Follaje en las puntas (esfera)
    if profundidad == max_prof and params.tipo != 'muerto' and params.densidad > 0:
        radio_hoja = (params.densidad / 10) * params.altura * 0.06 + 1.5
        esfera = trimesh.creation.icosphere(subdivisions=1, radius=radio_hoja)
        esfera.apply_translation(fin)
        meshes.append(esfera)
        return

    # Sub-ramas
    num_ramas = 2 if profundidad < 2 else 3
    nueva_long = longitud * 0.68
    nuevo_radio = radio * 0.65
    angulo_base = np.radians(30 if params.tipo != 'sauce' else 40)

    for i in range(num_ramas):
        theta = (2 * np.pi / num_ramas) * i

        # Vector perpendicular al eje Y para rotar
        perp = np.array([np.sin(theta), 0, np.cos(theta)])
        # Rotar la direccion actual
        rot_mat = trimesh.transformations.rotation_matrix(angulo_base, perp)
        nueva_dir = rot_mat[:3, :3] @ direccion

        # Sauce: ramas caen hacia abajo en profundidad
        if params.tipo == 'sauce' and profundidad >= 2:
            nueva_dir[1] -= 0.5

        nueva_dir = nueva_dir / np.linalg.norm(nueva_dir)

        generar_rama(meshes, fin.copy(), nueva_dir, nueva_long,
                     nuevo_radio, profundidad + 1, max_prof, params)


def generar_pino(params: ArbolParams) -> list:
    """Genera un pino con capas de conos."""
    meshes = []
    h = params.altura

    # Tronco
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.5,
        height=h * 0.35,
        sections=7
    )
    tronco.apply_translation([0, h * 0.175, 0])
    meshes.append(tronco)

    # Capas de follaje
    for i in range(params.ramas):
        t = i / params.ramas
        y = h * 0.2 + t * h * 0.75
        radio_cono = (params.densidad / 10) * h * 0.25 * (1 - t * 0.65) + 4
        alt_cono = (h / params.ramas) * 0.65

        cono = trimesh.creation.cone(radius=radio_cono, height=alt_cono, sections=8)
        cono.apply_translation([0, y + alt_cono / 2, 0])
        meshes.append(cono)

    return meshes


def generar_arbol(params: ArbolParams) -> trimesh.Trimesh:
    """Genera el arbol completo y retorna un solo mesh."""
    meshes = []

    if params.tipo == 'pino':
        meshes = generar_pino(params)
    else:
        # Tronco principal
        inicio = np.array([0, 0, 0], dtype=float)
        direccion = np.array([0, 1, 0], dtype=float)

        generar_rama(
            meshes, inicio, direccion,
            longitud=params.altura * 0.4,
            radio=params.tronco * 0.5,
            profundidad=0,
            max_prof=params.ramas,
            params=params
        )

    if not meshes:
        raise ValueError("No se pudo generar geometria")

    # Une todos los meshes en uno solo
    modelo = trimesh.util.concatenate(meshes)

    # Aplica la escala del diorama (altura real en mm / escala)
    # El modelo ya esta en mm de miniatura, no necesita escalar
    # pero centramos en el origen
    bounds = modelo.bounds
    modelo.apply_translation([-bounds[0][0] / 2 - bounds[1][0] / 2, -bounds[0][1], 0])

    return modelo


# --------------------------------------------------
# Endpoints
# --------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok", "mensaje": "API Generador de Arboles 3D"}


@app.post("/generar")
def generar(params: ArbolParams):
    """
    Genera un modelo STL del arbol con los parametros dados.
    Retorna la URL de descarga del archivo.
    """
    try:
        # Genera el modelo 3D
        modelo = generar_arbol(params)

        # Nombre unico para el archivo
        nombre = f"arbol_{params.tipo}_{params.altura}mm_{uuid.uuid4().hex[:6]}.stl"
        ruta = os.path.join(OUTPUT_DIR, nombre)

        # Exporta a STL binario
        modelo.export(ruta, file_type='stl')

        return {
            "ok":       True,
            "filename": nombre,
            "url":      f"/outputs/{nombre}",
            "vertices": len(modelo.vertices),
            "caras":    len(modelo.faces),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "healthy"}
