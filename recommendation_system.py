"""Ejemplo sencillo de recomendación de productos con K vecinos cercanos."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Cada fila representa un producto. Los valores son sintéticos para esta
# demostración; las características permiten comparar y la categoría es la etiqueta.
productos = pd.DataFrame(
    [
        ("Laptop para estudiantes", 600, 4.5, 80, "tecnología"),
        ("Teléfono avanzado", 700, 4.7, 95, "tecnología"),
        ("Tableta profesional", 800, 4.6, 85, "tecnología"),
        ("Cámara digital", 900, 4.9, 90, "tecnología"),
        ("Sofá compacto", 220, 3.8, 50, "hogar"),
        ("Silla ergonómica", 250, 4.0, 60, "hogar"),
        ("Mesa de comedor", 280, 4.1, 70, "hogar"),
        ("Colchón de espuma", 300, 4.2, 65, "hogar"),
        ("Reloj deportivo", 150, 4.7, 80, "deportes"),
        ("Raqueta profesional", 180, 4.8, 95, "deportes"),
        ("Mancuernas ajustables", 200, 4.9, 85, "deportes"),
        ("Bicicleta urbana", 230, 4.7, 90, "deportes"),
        ("Cafetera italiana", 30, 4.1, 60, "cocina"),
        ("Licuadora personal", 50, 4.2, 70, "cocina"),
        ("Sartén antiadherente", 70, 4.3, 80, "cocina"),
        ("Tostadora compacta", 90, 4.4, 65, "cocina"),
    ],
    columns=["producto", "precio", "calificacion", "popularidad", "categoria"],
)

# X contiene las características y y contiene las etiquetas que el modelo
# aprenderá a predecir. Se excluye el nombre porque no es una medida numérica.
caracteristicas = ["precio", "calificacion", "popularidad"]
X = productos[caracteristicas]
y = productos["categoria"]

# La partición estratificada conserva ejemplos de cada categoría tanto en
# entrenamiento como en prueba, para evaluar el modelo con datos no vistos.
X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

# El escalador evita que el precio domine las distancias solo por tener valores
# más grandes. El clasificador KNN asigna la categoría de los vecinos cercanos.
modelo = Pipeline(
    [
        ("escalador", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=3)),
    ]
)
modelo.fit(X_entrenamiento, y_entrenamiento)

# Se mide la proporción de categorías acertadas en el conjunto de prueba.
predicciones = modelo.predict(X_prueba)
precision = accuracy_score(y_prueba, predicciones)
print(f"Precisión del modelo en prueba: {precision:.2%}")

# Tras evaluar, se reajusta con el catálogo completo para que las
# recomendaciones puedan considerar todos los productos disponibles.
modelo.fit(X, y)


def recomendar_producto(nombre_producto: str, cantidad: int = 3) -> list[str]:
    """Devuelve los nombres de productos más cercanos al producto indicado."""
    if cantidad < 1:
        raise ValueError("La cantidad de recomendaciones debe ser al menos 1.")

    coincidencias = productos.index[
        productos["producto"].str.casefold() == nombre_producto.casefold()
    ]
    if len(coincidencias) == 0:
        raise ValueError(f"No se encontró el producto: {nombre_producto}")

    indice_producto = int(coincidencias[0])
    datos_escalados = modelo.named_steps["escalador"].transform(X)
    vecinos = modelo.named_steps["knn"]
    # Se consultan todos los artículos para poder elegir vecinos cercanos de
    # la misma categoría, incluso si hay productos de otras categorías más cerca.
    _, indices = vecinos.kneighbors(
        np.asarray([datos_escalados[indice_producto]]),
        n_neighbors=len(productos),
    )
    recomendaciones = [
        productos.iloc[indice]["producto"]
        for indice in indices[0]
        if indice != indice_producto
        and productos.iloc[indice]["categoria"]
        == productos.iloc[indice_producto]["categoria"]
    ]
    return recomendaciones[:cantidad]


# Ejemplos de uso: cada llamada muestra artículos similares del catálogo.
for producto_consultado in ("Teléfono avanzado", "Bicicleta urbana"):
    recomendaciones = recomendar_producto(producto_consultado)
    print(f"\nProductos similares a «{producto_consultado}»:")
    for recomendacion in recomendaciones:
        print(f"- {recomendacion}")