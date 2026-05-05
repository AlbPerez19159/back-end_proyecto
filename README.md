# Árbol3D — Backend

API REST en Python/FastAPI para generar modelos 3D de árboles y exportarlos en formato STL.

> 🔗 **Repositorio frontend:** [github.com/AlbPerez19159/front_proyecto](https://github.com/AlbPerez19159/front_proyecto)

## Tecnologías

- Python 3.11
- [FastAPI](https://fastapi.tiangolo.com/)
- [trimesh](https://trimesh.org/) — generación y exportación de geometría 3D
- [NumPy](https://numpy.org/)
- Uvicorn — servidor ASGI

## Instalación

```bash
# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Instalar dependencias
pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn main:app --reload --port 8000
```

El servidor quedará disponible en `http://localhost:8000`.

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` | Estado de la API |
| GET | `/health` | Health check |
| POST | `/generar` | Genera un modelo STL |
| GET | `/outputs/{archivo}` | Descarga un STL generado |

### POST `/generar`

**Body (JSON):**

```json
{
  "tipo":     "roble",
  "altura":   80.0,
  "tronco":   5.0,
  "ramas":    4,
  "densidad": 7,
  "escala":   87,
  "correo":   "usuario@ejemplo.com"
}
```

**Respuesta:**

```json
{
  "ok":       true,
  "filename": "arbol_roble_80.0mm_a1b2c3.stl",
  "url":      "/outputs/arbol_roble_80.0mm_a1b2c3.stl",
  "vertices": 1234,
  "caras":    2468
}
```

## Estructura

```
backend/
├── main.py           # API FastAPI + lógica de generación 3D
├── requirements.txt  # Dependencias Python
└── outputs/          # STL generados (ignorados por git)
```

## Documentación automática

FastAPI genera docs interactivas en:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
