# backend/main.py
# Backend FastAPI — Generador de modelos STL de arboles
# Mejorado con morfologia botanica documentada (Resumen Ejecutivo)
# Especies: roble, pino, sauce, muerto, palmera, araucaria

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import trimesh
import numpy as np
import os
import uuid

app = FastAPI(title="Árbol 3D API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


# --------------------------------------------------
# Modelo de entrada
# --------------------------------------------------
class ArbolParams(BaseModel):
    tipo:     str   = "roble"
    altura:   float = 80.0
    tronco:   float = 5.0
    ramas:    int   = 4
    densidad: int   = 7
    escala:   int   = 87
    correo:   str   = ""


# --------------------------------------------------
# Utilidad: cilindro entre dos puntos 3D
# --------------------------------------------------
def crear_cilindro(inicio: np.ndarray, fin: np.ndarray, radio: float, segmentos: int = 6) -> trimesh.Trimesh:
    vec = fin - inicio
    longitud = np.linalg.norm(vec)
    if longitud < 0.01:
        return None

    cilindro = trimesh.creation.cylinder(
        radius=max(radio, 0.1),
        height=longitud,
        sections=segmentos
    )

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

    centro = (inicio + fin) / 2
    traslacion = trimesh.transformations.translation_matrix(centro)
    cilindro.apply_transform(traslacion @ rot)
    return cilindro


# --------------------------------------------------
# PINO (Pinus radiata)
# Morfologia: tronco alto y recto, verticilos de ramas
# en intervalos regulares, forma conica
# Angulo 30-45 deg, 5-10 niveles, 4-8 ramas por nivel
# --------------------------------------------------
def generar_pino(params: ArbolParams) -> list:
    meshes = []
    h = params.altura
    niveles = max(params.ramas, 4)
    ang_rama = np.radians(35)  # 35 deg segun documentacion

    # Tronco alto y recto
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.5,
        height=h,
        sections=8
    )
    tronco.apply_translation([0, h / 2, 0])
    meshes.append(tronco)

    # Verticilos de ramas: grupos circulares a intervalos regulares
    ramas_por_nivel = 5
    for i in range(niveles):
        t = i / max(niveles - 1, 1)
        y = h * 0.2 + t * h * 0.72
        # Ramas mas cortas hacia arriba → forma conica
        long_rama = h * 0.3 * (1 - t * 0.65) * (params.densidad / 10 + 0.4)
        radio_rama = max(params.tronco * 0.06, 0.2)

        for j in range(ramas_por_nivel):
            theta = (2 * np.pi / ramas_por_nivel) * j
            dx = np.cos(theta)
            dz = np.sin(theta)

            inicio = np.array([0.0, y, 0.0])
            fin = np.array([
                dx * long_rama * np.cos(ang_rama),
                y + long_rama * np.sin(ang_rama),
                dz * long_rama * np.cos(ang_rama)
            ])

            cil = crear_cilindro(inicio, fin, radio_rama)
            if cil:
                meshes.append(cil)

            # Sub-ramas con aciculas agrupadas
            if params.densidad > 3 and long_rama > 4:
                for k in range(3):
                    t_sub = 0.35 + k * 0.22
                    sub_inicio = inicio + (fin - inicio) * t_sub
                    sub_theta = theta + (k - 1) * np.pi / 2.5
                    sub_len = long_rama * 0.38
                    sub_fin = np.array([
                        sub_inicio[0] + np.cos(sub_theta) * sub_len * 0.85,
                        sub_inicio[1] + sub_len * 0.15,
                        sub_inicio[2] + np.sin(sub_theta) * sub_len * 0.85
                    ])
                    sub_cil = crear_cilindro(sub_inicio, sub_fin, radio_rama * 0.4)
                    if sub_cil:
                        meshes.append(sub_cil)

    # Apice conico puntiagudo
    apex_h = h * 0.14
    apex = trimesh.creation.cone(radius=h * 0.035, height=apex_h, sections=6)
    apex.apply_translation([0, h + apex_h / 2, 0])
    meshes.append(apex)

    return meshes


# --------------------------------------------------
# PALMERA (Cocos nucifera)
# Morfologia: tronco unico sin ramas laterales,
# corona de hojas pinnadas colgantes solo en el apice
# 10-20 hojas, longitud 2-4m (escalada), angulo 50-70 deg
# --------------------------------------------------
def generar_palmera(params: ArbolParams) -> list:
    meshes = []
    h = params.altura

    # Tronco unico, ligeramente conico
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.4,
        height=h * 0.88,
        sections=9
    )
    tronco.apply_translation([0, h * 0.44, 0])
    meshes.append(tronco)

    # Corona de hojas pinnadas colgantes (solo en el apice)
    num_hojas = max(10, params.densidad + 8)
    corona_y = h * 0.88
    long_hoja = h * 0.42

    for i in range(num_hojas):
        theta = (2 * np.pi / num_hojas) * i
        dx = np.cos(theta)
        dz = np.sin(theta)

        # Puntos de la curva colgante: sube un poco y luego cae
        p0 = np.array([0.0,              corona_y,                  0.0])
        p1 = np.array([dx * long_hoja * 0.35, corona_y + long_hoja * 0.22, dz * long_hoja * 0.35])
        p2 = np.array([dx * long_hoja * 0.88, corona_y - long_hoja * 0.35, dz * long_hoja * 0.88])

        # Dividir la curva en segmentos de cilindros
        puntos = []
        for s in range(8):
            t = s / 7
            if t <= 0.5:
                t2 = t * 2
                p = p0 + (p1 - p0) * t2
            else:
                t2 = (t - 0.5) * 2
                p = p1 + (p2 - p1) * t2
            puntos.append(p)

        for k in range(len(puntos) - 1):
            radio = max(params.tronco * 0.045 * (1 - k * 0.08), 0.12)
            cil = crear_cilindro(puntos[k], puntos[k + 1], radio)
            if cil:
                meshes.append(cil)

    return meshes


# --------------------------------------------------
# ARAUCARIA (Araucaria araucana)
# Morfologia: tronco muy grueso, verticilos de ramas
# casi horizontales (0-5 deg), copa en paraguas/penacho
# 5-10 niveles, 3-7 ramas por nivel
# --------------------------------------------------
def generar_araucaria(params: ArbolParams) -> list:
    meshes = []
    h = params.altura
    niveles = max(params.ramas, 4)

    # Tronco muy grueso y recto (caracteristica distintiva)
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.7,
        height=h,
        sections=9
    )
    tronco.apply_translation([0, h / 2, 0])
    meshes.append(tronco)

    # Verticilos de ramas casi horizontales
    ramas_por_nivel = 5
    for i in range(niveles):
        t = i / max(niveles - 1, 1)
        y = h * 0.12 + t * h * 0.78
        # Ramas mas cortas hacia arriba → perfil de paraguas
        long_rama = h * 0.28 * (1 - t * 0.5) * (params.densidad / 10 + 0.45)
        radio_rama = max(params.tronco * 0.09, 0.3)

        for j in range(ramas_por_nivel):
            # Rotacion alternada entre niveles (patron espiral)
            theta = (2 * np.pi / ramas_por_nivel) * j + (np.pi / ramas_por_nivel) * (i % 2)
            dx = np.cos(theta)
            dz = np.sin(theta)

            inicio = np.array([0.0, y, 0.0])
            # Casi horizontales (0-5 deg segun documentacion)
            fin = np.array([
                dx * long_rama,
                y + long_rama * 0.06,
                dz * long_rama
            ])

            cil = crear_cilindro(inicio, fin, radio_rama)
            if cil:
                meshes.append(cil)

            # Sub-ramas en 90 deg de la rama principal
            if params.densidad > 3:
                for t_sub in [0.35, 0.60, 0.82]:
                    sub_inicio = inicio + (fin - inicio) * t_sub
                    sub_len = long_rama * (0.4 - t_sub * 0.22)
                    for dirk in [-1, 1]:
                        sub_theta = theta + dirk * np.pi / 2
                        sub_fin = np.array([
                            sub_inicio[0] + np.cos(sub_theta) * sub_len,
                            sub_inicio[1] + sub_len * 0.04,
                            sub_inicio[2] + np.sin(sub_theta) * sub_len
                        ])
                        sub_cil = crear_cilindro(sub_inicio, sub_fin, radio_rama * 0.45)
                        if sub_cil:
                            meshes.append(sub_cil)

    # Copa en penacho estrecho (forma paraguas del adulto)
    apex_h = h * 0.12
    apex = trimesh.creation.cone(radius=h * 0.06, height=apex_h, sections=7)
    apex.apply_translation([0, h + apex_h / 2, 0])
    meshes.append(apex)

    return meshes


# --------------------------------------------------
# FRONDOSOS: Roble, Sauce, Muerto (L-system recursivo)
# Angulos corregidos segun documentacion botanica:
#   Roble  → 60-70 deg (copa ancha y redondeada)
#   Sauce  → 8 deg inicial, cae pendularmente
#   Muerto → 35 deg
# --------------------------------------------------
def generar_rama(meshes: list, inicio: np.ndarray, direccion: np.ndarray,
                 longitud: float, radio: float, profundidad: int, max_prof: int,
                 params: ArbolParams, angulo_base: float):
    if profundidad > max_prof or longitud < 0.5:
        return

    fin = inicio + direccion * longitud

    cil = crear_cilindro(inicio, fin, radio)
    if cil is not None:
        meshes.append(cil)

    # Follaje en las puntas
    if profundidad == max_prof and params.tipo != 'muerto' and params.densidad > 0:
        radio_hoja = (params.densidad / 10) * params.altura * 0.06 + 1.5
        esfera = trimesh.creation.icosphere(subdivisions=1, radius=radio_hoja)
        esfera.apply_translation(fin)
        meshes.append(esfera)
        return

    num_ramas = 2 if profundidad < 2 else 3
    nueva_long = longitud * 0.68
    nuevo_radio = radio * 0.65

    for i in range(num_ramas):
        theta = (2 * np.pi / num_ramas) * i

        perp = np.array([np.sin(theta), 0, np.cos(theta)])
        rot_mat = trimesh.transformations.rotation_matrix(angulo_base, perp)
        nueva_dir = rot_mat[:3, :3] @ direccion

        # Sauce: ramas cuelgan con fuerza creciente
        if params.tipo == 'sauce' and profundidad >= 1:
            nueva_dir[1] -= (0.4 + profundidad * 0.2)

        nueva_dir = nueva_dir / np.linalg.norm(nueva_dir)

        generar_rama(meshes, fin.copy(), nueva_dir, nueva_long,
                     nuevo_radio, profundidad + 1, max_prof, params, angulo_base)


# --------------------------------------------------
# Generador principal — enruta por especie
# --------------------------------------------------
def generar_arbol(params: ArbolParams) -> trimesh.Trimesh:
    meshes = []

    if params.tipo == 'pino':
        meshes = generar_pino(params)

    elif params.tipo == 'palmera':
        meshes = generar_palmera(params)

    elif params.tipo == 'araucaria':
        meshes = generar_araucaria(params)

    else:
        # Roble, sauce, muerto — angulos segun documentacion botanica
        angulos_especie = {'roble': 62, 'sauce': 8, 'muerto': 35}
        angulo_base = np.radians(angulos_especie.get(params.tipo, 30))

        inicio = np.array([0, 0, 0], dtype=float)
        direccion = np.array([0, 1, 0], dtype=float)

        generar_rama(
            meshes, inicio, direccion,
            longitud=params.altura * 0.4,
            radio=params.tronco * 0.5,
            profundidad=0,
            max_prof=params.ramas,
            params=params,
            angulo_base=angulo_base
        )

    if not meshes:
        raise ValueError("No se pudo generar geometria")

    modelo = trimesh.util.concatenate(meshes)
    bounds = modelo.bounds
    modelo.apply_translation([-bounds[0][0] / 2 - bounds[1][0] / 2, -bounds[0][1], 0])
    return modelo


# --------------------------------------------------
# Endpoints
# --------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "mensaje": "API Generador de Arboles 3D v2.0"}


@app.post("/generar")
def generar(params: ArbolParams):
    try:
        modelo = generar_arbol(params)

        nombre = f"arbol_{params.tipo}_{params.altura}mm_{uuid.uuid4().hex[:6]}.stl"
        ruta = os.path.join(OUTPUT_DIR, nombre)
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
