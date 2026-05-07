# backend/main.py
# v2.1 — Cambios:
#   - sauce reemplazado por eucalipto (Eucalyptus globulus)
#   - tipo de tronco: "recto" | "natural" (curvado) para roble y eucalipto
#   - acículas de pino, foliolos de palmera y follaje de araucaria con
#     volumen real (geometría 3D, no tubos planos)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import trimesh
import numpy as np
import os
import uuid

app = FastAPI(title="Árbol 3D API", version="2.1.0")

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
    tipo:        str   = "roble"
    trunco_tipo: str   = "recto"   # recto | natural (solo roble/eucalipto)
    altura:      float = 80.0
    tronco:      float = 5.0
    ramas:       int   = 5
    densidad:    int   = 7
    escala:      int   = 87
    correo:      str   = ""


# --------------------------------------------------
# Cilindro entre dos puntos 3D
# --------------------------------------------------
def crear_cilindro(inicio: np.ndarray, fin: np.ndarray,
                   radio: float, segmentos: int = 6):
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


# Esfera elipsoidal en una posicion
def crear_elipsoide(centro: np.ndarray, radio: float,
                    escala: tuple = (1.0, 1.0, 1.0),
                    rotacion_y: float = 0.0):
    esfera = trimesh.creation.icosphere(subdivisions=1, radius=max(radio, 0.1))
    # Escalar
    S = np.diag([escala[0], escala[1], escala[2], 1.0])
    esfera.apply_transform(S)
    # Rotar Y
    if abs(rotacion_y) > 0.001:
        Ry = trimesh.transformations.rotation_matrix(rotacion_y, [0, 1, 0])
        esfera.apply_transform(Ry)
    # Trasladar
    esfera.apply_translation(centro)
    return esfera


# --------------------------------------------------
# PINO — acículas con volumen
# --------------------------------------------------
def generar_pino(params: ArbolParams) -> list:
    meshes = []
    h = params.altura
    niveles = max(params.ramas, 4)
    ang_rama = np.radians(35)

    # Tronco
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.5,
        height=h,
        sections=8
    )
    tronco.apply_translation([0, h / 2, 0])
    meshes.append(tronco)

    # Verticilos
    ramas_por_nivel = 5
    for i in range(niveles):
        t = i / max(niveles - 1, 1)
        y = h * 0.2 + t * h * 0.72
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

            # === ACÍCULAS CON VOLUMEN ===
            if params.densidad > 0 and long_rama > 4:
                # Cluster grande en la punta (ovoide alargado)
                tip_r = max(long_rama * 0.16, 1.2) * (params.densidad / 10 + 0.5)
                cluster_tip = crear_elipsoide(fin, tip_r,
                                              escala=(0.85, 1.3, 0.85))
                meshes.append(cluster_tip)

                # Sub-clusters intermedios
                if params.densidad > 2:
                    num_sub = min(3, params.densidad // 2)
                    for k in range(num_sub):
                        t_c = 0.45 + k * 0.20
                        cpos = inicio + (fin - inicio) * t_c
                        lateral = theta + (k - 1) * 0.7
                        cpos = cpos + np.array([
                            np.cos(lateral) * tip_r * 0.5,
                            tip_r * 0.2,
                            np.sin(lateral) * tip_r * 0.5,
                        ])
                        c_r = tip_r * 0.65
                        cluster = crear_elipsoide(cpos, c_r,
                                                  escala=(0.9, 1.15, 0.9))
                        meshes.append(cluster)

    # Apice
    apex_h = h * 0.14
    apex = trimesh.creation.cone(radius=h * 0.05, height=apex_h, sections=6)
    apex.apply_translation([0, h + apex_h / 2, 0])
    meshes.append(apex)

    return meshes


# --------------------------------------------------
# PALMERA — hojas pinnadas con foliolos perpendiculares
# --------------------------------------------------
def generar_palmera(params: ArbolParams) -> list:
    meshes = []
    h = params.altura

    # Tronco
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.4,
        height=h * 0.88,
        sections=9
    )
    tronco.apply_translation([0, h * 0.44, 0])
    meshes.append(tronco)

    # Corona de hojas
    num_hojas = max(10, params.densidad + 8)
    corona_y = h * 0.88
    long_hoja = h * 0.42

    for i in range(num_hojas):
        theta = (2 * np.pi / num_hojas) * i
        dx = np.cos(theta)
        dz = np.sin(theta)

        # Curva del raquis (3 puntos de control)
        p0 = np.array([0.0, corona_y, 0.0])
        p1 = np.array([dx * long_hoja * 0.35, corona_y + long_hoja * 0.22, dz * long_hoja * 0.35])
        p2 = np.array([dx * long_hoja * 0.88, corona_y - long_hoja * 0.35, dz * long_hoja * 0.88])

        # Sampling del raquis
        num_pts = 10
        puntos = []
        for s in range(num_pts):
            t = s / (num_pts - 1)
            # Bezier cuadratico: B(t) = (1-t)^2*p0 + 2(1-t)t*p1 + t^2*p2
            it = 1 - t
            p = it * it * p0 + 2 * it * t * p1 + t * t * p2
            puntos.append(p)

        # Raquis (cilindros segmentados)
        for k in range(len(puntos) - 1):
            radio = max(params.tronco * 0.045 * (1 - k * 0.06), 0.12)
            cil = crear_cilindro(puntos[k], puntos[k + 1], radio)
            if cil:
                meshes.append(cil)

        # === FOLIOLOS perpendiculares al raquis ===
        num_foliolos = 12
        for s in range(1, num_foliolos):
            t = s / num_foliolos
            # Bezier
            it = 1 - t
            center = it * it * p0 + 2 * it * t * p1 + t * t * p2
            t2 = min(t + 0.04, 1.0)
            it2 = 1 - t2
            p_next = it2 * it2 * p0 + 2 * it2 * t2 * p1 + t2 * t2 * p2

            tangent = p_next - center
            n = np.linalg.norm(tangent)
            if n < 0.001:
                continue
            tangent = tangent / n

            # Perpendicular horizontal
            perp = np.array([-tangent[2], 0.0, tangent[0]])
            np_norm = np.linalg.norm(perp)
            if np_norm < 0.001:
                perp = np.array([1.0, 0.0, 0.0])
            else:
                perp = perp / np_norm

            # Tamano: campana
            t_bell = np.sin(t * np.pi)
            fol_len = long_hoja * 0.20 * t_bell
            if fol_len < 1.0:
                continue

            # Dos foliolos por lado del raquis
            for direction in (perp, -perp):
                pos = center + direction * (fol_len * 0.5)
                # Elipsoide largo y plano (foliolo)
                # Calcular rotacion Y para alinear
                rot_y = -np.arctan2(direction[2], direction[0])
                fol = crear_elipsoide(
                    pos,
                    fol_len * 0.5,
                    escala=(1.0, 0.18, 0.30),
                    rotacion_y=rot_y,
                )
                meshes.append(fol)

    return meshes


# --------------------------------------------------
# ARAUCARIA — follaje volumetrico en sub-ramas
# --------------------------------------------------
def generar_araucaria(params: ArbolParams) -> list:
    meshes = []
    h = params.altura
    niveles = max(params.ramas, 5)

    # Tronco
    tronco = trimesh.creation.cylinder(
        radius=params.tronco * 0.7,
        height=h,
        sections=9
    )
    tronco.apply_translation([0, h / 2, 0])
    meshes.append(tronco)

    # Copa solo en tercio superior — paraguas
    corona_base = h * 0.60
    corona_alt = h * 0.40
    ramas_por_nivel = 6

    for i in range(niveles):
        t = i / max(niveles - 1, 1)
        y = corona_base + t * corona_alt
        t_camp = np.sin(t * np.pi)
        long_rama = h * 0.38 * t_camp * (params.densidad / 10 + 0.5)
        if long_rama < 2:
            continue

        radio_rama = max(params.tronco * 0.09, 0.4)

        for j in range(ramas_por_nivel):
            theta = (2 * np.pi / ramas_por_nivel) * j + (np.pi / ramas_por_nivel) * (i % 2)
            dx = np.cos(theta)
            dz = np.sin(theta)

            inicio = np.array([0.0, y, 0.0])
            fin = np.array([
                dx * long_rama,
                y + long_rama * 0.12,
                dz * long_rama
            ])

            cil = crear_cilindro(inicio, fin, radio_rama)
            if cil:
                meshes.append(cil)

            # === FOLLAJE: clusters ovoidales a lo largo de la rama ===
            if params.densidad > 1 and long_rama > 6:
                num_clusters = 3 + params.densidad // 3
                tangent = (fin - inicio) / np.linalg.norm(fin - inicio)
                for k in range(1, num_clusters + 1):
                    t_c = k / (num_clusters + 1)
                    center = inicio + (fin - inicio) * t_c
                    cl_rad = long_rama * (0.14 - t_c * 0.04)

                    rot_y = -np.arctan2(tangent[2], tangent[0]) - np.pi / 2
                    cluster = crear_elipsoide(
                        center, cl_rad,
                        escala=(0.85, 0.7, 1.4),
                        rotacion_y=rot_y,
                    )
                    meshes.append(cluster)

                    # Puffs adicionales para mas volumen
                    if params.densidad > 4:
                        for m in range(2):
                            off = np.array([
                                (np.random.random() - 0.5) * cl_rad,
                                (np.random.random() - 0.3) * cl_rad,
                                (np.random.random() - 0.5) * cl_rad,
                            ])
                            puff = crear_elipsoide(center + off, cl_rad * 0.55)
                            meshes.append(puff)

    # Apice
    apex_h = h * 0.12
    apex = trimesh.creation.cone(radius=h * 0.06, height=apex_h, sections=7)
    apex.apply_translation([0, h + apex_h / 2, 0])
    meshes.append(apex)

    return meshes


# --------------------------------------------------
# TRONCO CURVADO (roble / eucalipto en modo "natural")
# Devuelve la lista de meshes y el punto-direccion del apice
# --------------------------------------------------
def generar_tronco_curvado(longitud: float, radio: float,
                           num_segs: int = 10):
    meshes = []
    cur_pos = np.array([0.0, 0.0, 0.0])
    cur_dir = np.array([0.0, 1.0, 0.0])

    seg_len = longitud / num_segs
    puntos = [cur_pos.copy()]

    for i in range(1, num_segs + 1):
        # Deflexion mayor al medio
        t_factor = np.sin((i / num_segs) * np.pi)
        deflection = 0.07 * t_factor

        axis = np.array([
            np.random.random() - 0.5,
            0.0,
            np.random.random() - 0.5,
        ])
        if np.linalg.norm(axis) > 0.001:
            axis = axis / np.linalg.norm(axis)
            R = trimesh.transformations.rotation_matrix(deflection, axis)
            cur_dir = R[:3, :3] @ cur_dir
            cur_dir = cur_dir / np.linalg.norm(cur_dir)

        cur_pos = cur_pos + cur_dir * seg_len
        puntos.append(cur_pos.copy())

    # Cilindros segmentados con radio decreciente leve
    for k in range(len(puntos) - 1):
        t = k / (len(puntos) - 2)
        r = radio * (1.0 - t * 0.25)
        cil = crear_cilindro(puntos[k], puntos[k + 1], max(r, 0.2))
        if cil:
            meshes.append(cil)

    return meshes, puntos[-1], cur_dir


# --------------------------------------------------
# FRONDOSOS: Roble, Eucalipto, Muerto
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
        if params.tipo == 'roble':
            # Canopy plana
            base_r = (params.densidad / 10) * params.altura * 0.09 + 4
            main = crear_elipsoide(fin, base_r, escala=(1.5, 0.5, 1.5))
            meshes.append(main)
            num_bumps = 3 + params.densidad // 3
            for b in range(num_bumps):
                bump_r = base_r * (0.3 + np.random.random() * 0.4)
                ang = (2 * np.pi / num_bumps) * b + np.random.random()
                dist = base_r * (0.25 + np.random.random() * 0.5)
                pos = fin + np.array([
                    np.cos(ang) * dist,
                    base_r * 0.18 + np.random.random() * bump_r * 0.6,
                    np.sin(ang) * dist,
                ])
                bump = crear_elipsoide(pos, bump_r, escala=(1.1, 0.75, 1.1))
                meshes.append(bump)

        elif params.tipo == 'eucalipto':
            # Clusters elongados verticalmente (gris-verdosos)
            base_r = (params.densidad / 10) * params.altura * 0.07 + 3
            num_blobs = 3 + params.densidad // 2
            for b in range(num_blobs):
                r = base_r * (0.6 + np.random.random() * 0.5)
                off = np.array([
                    (np.random.random() - 0.5) * base_r * 1.6,
                    np.random.random() * base_r * 0.6 - base_r * 0.1,
                    (np.random.random() - 0.5) * base_r * 1.6,
                ])
                leaf = crear_elipsoide(fin + off, r, escala=(0.85, 1.4, 0.85))
                meshes.append(leaf)
        return

    # Sub-ramas
    num_ramas = 3 if profundidad < 2 else (3 if np.random.random() > 0.3 else 2)
    factor = 0.72 if params.tipo == 'eucalipto' else 0.68
    nueva_long = longitud * factor
    nuevo_radio = radio * 0.65

    rot_offset = np.random.random() * 2 * np.pi

    for i in range(num_ramas):
        theta = (2 * np.pi / num_ramas) * i + rot_offset

        perp = np.array([np.sin(theta), 0, np.cos(theta)])
        rot_mat = trimesh.transformations.rotation_matrix(angulo_base, perp)
        nueva_dir = rot_mat[:3, :3] @ direccion

        # Pequeno giro en Y para naturalidad
        rot_y = trimesh.transformations.rotation_matrix(
            (np.random.random() - 0.5) * 0.5, [0, 1, 0])
        nueva_dir = rot_y[:3, :3] @ nueva_dir
        nueva_dir = nueva_dir / np.linalg.norm(nueva_dir)

        generar_rama(meshes, fin.copy(), nueva_dir, nueva_long,
                     nuevo_radio, profundidad + 1, max_prof, params, angulo_base)


def generar_frondoso(params: ArbolParams) -> list:
    meshes = []
    angulos = {'roble': 62, 'eucalipto': 48, 'muerto': 35}
    angulo_base = np.radians(angulos.get(params.tipo, 30))

    trunk_len = params.altura * 0.42
    trunk_rad = params.tronco * 0.5

    usar_curvo = (params.trunco_tipo == 'natural'
                  and params.tipo in ('roble', 'eucalipto'))

    if usar_curvo:
        trunk_meshes, apex_pos, apex_dir = generar_tronco_curvado(trunk_len, trunk_rad)
        meshes.extend(trunk_meshes)
    else:
        # Tronco recto
        apex_pos = np.array([0.0, trunk_len, 0.0])
        apex_dir = np.array([0.0, 1.0, 0.0])
        cil = crear_cilindro(np.array([0.0, 0.0, 0.0]), apex_pos, trunk_rad)
        if cil:
            meshes.append(cil)

    # Sub-ramas desde el apice
    num_branches = 3
    factor = 0.72 if params.tipo == 'eucalipto' else 0.67
    new_len = trunk_len * factor
    new_rad = trunk_rad * 0.62
    rot_offset = np.random.random() * 2 * np.pi

    for i in range(num_branches):
        theta = (2 * np.pi / num_branches) * i + rot_offset
        perp = np.array([np.sin(theta), 0, np.cos(theta)])
        R = trimesh.transformations.rotation_matrix(angulo_base, perp)
        new_dir = R[:3, :3] @ apex_dir
        Ry = trimesh.transformations.rotation_matrix(
            (np.random.random() - 0.5) * 0.5, [0, 1, 0])
        new_dir = Ry[:3, :3] @ new_dir
        new_dir = new_dir / np.linalg.norm(new_dir)

        generar_rama(meshes, apex_pos.copy(), new_dir, new_len, new_rad,
                     1, params.ramas, params, angulo_base)

    return meshes


# --------------------------------------------------
# Generador principal
# --------------------------------------------------
def generar_arbol(params: ArbolParams) -> trimesh.Trimesh:
    if params.tipo == 'pino':
        meshes = generar_pino(params)
    elif params.tipo == 'palmera':
        meshes = generar_palmera(params)
    elif params.tipo == 'araucaria':
        meshes = generar_araucaria(params)
    else:
        meshes = generar_frondoso(params)

    # Filtrar nones
    meshes = [m for m in meshes if m is not None]

    if not meshes:
        raise ValueError("No se pudo generar geometria")

    modelo = trimesh.util.concatenate(meshes)
    bounds = modelo.bounds
    modelo.apply_translation([
        -bounds[0][0] / 2 - bounds[1][0] / 2,
        -bounds[0][1],
        0,
    ])
    return modelo


# --------------------------------------------------
# Endpoints
# --------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "mensaje": "API Generador de Arboles 3D v2.1"}


@app.post("/generar")
def generar(params: ArbolParams):
    try:
        modelo = generar_arbol(params)

        nombre = f"arbol_{params.tipo}_{int(params.altura)}mm_{uuid.uuid4().hex[:6]}.stl"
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
