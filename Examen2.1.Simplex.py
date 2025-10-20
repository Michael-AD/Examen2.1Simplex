"""
Proyecto: Mini-TORA
Caso que resuelve: Maximización con restricciones de tipo <= y variables >= 0.
Incluye:
  - Simplex (imprime cada iteración tipo tableau).
  - Método gráfico (solo 2 variables: región factible y óptimo).
Librerías usadas: numpy, pandas, matplotlib.
Importante: NO uso ningún solver (nada de linprog ni similares).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

def leer_lista_float(prompt, n_esperado=None):
    """
    Leo números separados por espacio o coma y regreso list[float].
    Si n_esperado está definido, valido el tamaño.
    """
    while True:
        raw = input(prompt).strip().replace(",", " ")
        vals = [v for v in raw.split() if v]
        try:
            nums = [float(v) for v in vals]
            if n_esperado is not None and len(nums) != n_esperado:
                print(f"-> Deben ser {n_esperado} números. Intenta de nuevo.")
                continue
            return nums
        except ValueError:
            print("-> Entrada inválida: escribe solo números.")

def leer_entero(prompt, minimo=1):
    """Entero con validación básica."""
    while True:
        try:
            x = int(input(prompt))
            if x < minimo:
                print(f"-> Debe ser un entero ≥ {minimo}.")
                continue
            return x
        except ValueError:
            print("-> Escribe un entero (sin decimales).")

# SIMPLEX (max, <=, x>=0)
def construir_tableau_max_leq(c, A, b):
    """
    Armo el tableau inicial del Simplex:
      Max z = c^T x
      s.a. A x <= b, x >= 0
    Agrego holguras (s) para pasar de <= a =.
    Retorno: tableau (np.array), nombres de columnas y base inicial.
    """
    m, n = A.shape
    I = np.eye(m)
    cuerpo = np.hstack([A, I, b.reshape(-1, 1)])  # [A | I | b]
    fila_z = np.hstack([-c, np.zeros(m), [0.0]])  # z - c^T x = 0  -> coef de x son -c
    tableau = np.vstack([cuerpo, fila_z])

    cols_x = [f"x{j+1}" for j in range(n)]
    cols_s = [f"s{i+1}" for i in range(m)]
    nombres_columnas = cols_x + cols_s + ["Resultados"]  # Resultados = lado derecho (b)
    base = cols_s.copy()  # inicio con holguras en la base
    return tableau.astype(float), nombres_columnas, base

def elegir_columna_entrante(fila_z):
    """
    Selección de variable entrante:
    - Tomo el coeficiente más negativo en la fila de Z (excluyendo Resultados).
    - Si no hay negativos, ya estoy en óptimo.
    """
    costos = fila_z[:-1]
    j = np.argmin(costos)
    if costos[j] >= 0:
        return None
    return j

def elegir_fila_saliente(tableau, col_in):
    """
    Regla del cociente mínimo: Resultados / columna_entrante (solo con entradas > 0).
    Si todas las entradas en esa columna son <= 0 -> problema ilimitado.
    """
    m = tableau.shape[0] - 1 
    rhs = tableau[:m, -1]
    col = tableau[:m, col_in]
    ratios = []
    for i in range(m):
        if col[i] > 1e-12:
            ratios.append(rhs[i] / col[i])
        else:
            ratios.append(np.inf)
    i = np.argmin(ratios)
    if np.isinf(ratios[i]):
        return None
    return i

def pivoteo(tableau, i_piv, j_piv):
    """
    Pivoteo estándar:
    - Normalizo la fila pivote para que el pivote sea 1.
    - Hago ceros el resto de la columna con operaciones fila.
    """
    piv = tableau[i_piv, j_piv]
    tableau[i_piv, :] = tableau[i_piv, :] / piv
    m, n = tableau.shape
    for i in range(m):
        if i == i_piv:
            continue
        factor = tableau[i, j_piv]
        tableau[i, :] = tableau[i, :] - factor * tableau[i_piv, :]
    return tableau

def imprimir_iteracion(tableau, nombres_columnas, base, iteracion, col_in=None, fila_out=None):
    """
    Imprimo el tableau como DataFrame para que se lea mejor.
    También muestro qué variable entra y cuál sale de la base.
    """
    m = tableau.shape[0] - 1
    index = base + ["Z"]
    df = pd.DataFrame(tableau, columns=nombres_columnas, index=index)
    print("\n" + "="*80)
    print(f"Iteración {iteracion}")
    if col_in is not None and fila_out is not None:
        print(f"  Entra -> {nombres_columnas[col_in]}   |   Sale -> {base[fila_out]}")
        print(f"  Pivote en [{fila_out}, {col_in}] = {tableau[fila_out, col_in]:.6f}")
    print(df.round(6).to_string())
    print("="*80)

def simplex_max(A, b, c, mostrar_pasos=True):
    """
    Simplex para maximizar con restricciones <= y x>=0.
    Retorna: (x_opt, z_opt, estado) donde estado es 'optimo' o 'ilimitado'.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    tableau, nombres, base = construir_tableau_max_leq(c, A, b)

    iteracion = 0
    if mostrar_pasos:
        imprimir_iteracion(tableau, nombres, base, iteracion)

    while True:
        iteracion += 1
        fila_z = tableau[-1, :]
        col_in = elegir_columna_entrante(fila_z)
        if col_in is None:
            break

        fila_out = elegir_fila_saliente(tableau, col_in)
        if fila_out is None:
            if mostrar_pasos:
                print("\n[Aviso] Problema ILIMITADO: en la columna entrante todas las entradas son <= 0.")
            return None, np.inf, "ilimitado"

        # Actualizo la base y pivoteo
        base[fila_out] = nombres[col_in]
        tableau = pivoteo(tableau, fila_out, col_in)

        if mostrar_pasos:
            imprimir_iteracion(tableau, nombres, base, iteracion, col_in, fila_out)

    # Leo solución básica factible desde la base
    m, n_total = tableau.shape
    m -= 1  # filas de restricciones
    n_vars = len([col for col in nombres if col.startswith("x")])
    x = np.zeros(n_vars)
    for i in range(m):
        nombre = base[i]
        if nombre.startswith("x"):
            j = int(nombre[1:]) - 1
            x[j] = tableau[i, -1]
    z = tableau[-1, -1]
    return x, z, "optimo"

# MÉTODO GRÁFICO (2 variables) 
def interseccion(L1, L2):
    """
    Intersección de:
      a1 x + b1 y = c1
      a2 x + b2 y = c2
    Si son paralelas, regreso None.
    """
    a1, b1, c1 = L1
    a2, b2, c2 = L2
    det = a1*b2 - a2*b1
    if abs(det) < 1e-12:
        return None
    x = (c1*b2 - c2*b1) / det
    y = (a1*c2 - a2*c1) / det
    return (x, y)

def es_factible(x, y, A, b):
    """Chequeo Ax <= b y no negatividad."""
    if x < -1e-12 or y < -1e-12:
        return False
    lhs = A @ np.array([x, y])
    return np.all(lhs <= b + 1e-12)

def vertices_factibles(A, b):
    """
    Cálculo de vértices de la región factible:
    - Intersecciones entre parejas de rectas de restricciones (tomadas como =).
    - Intersecciones con ejes (x=0, y=0).
    - Filtro por factibilidad.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m = A.shape[0]

    rectas = [(A[i, 0], A[i, 1], b[i]) for i in range(m)]
    rectas += [(1, 0, 0), (0, 1, 0)]  # ejes

    candidatos = set()

    # Intersecciones de pares
    for L1, L2 in combinations(rectas, 2):
        p = interseccion(L1, L2)
        if p is None:
            continue
        x, y = p
        if es_factible(x, y, A, b):
            candidatos.add((round(x, 10), round(y, 10)))

    # Proyecciones con ejes, se aseguran puntos sobre ejes si son factibles
    for (a, beta, c) in rectas[:-2]:  # omito las dos de ejes
        if abs(beta) > 1e-12:  # x=0
            y = c / beta
            x = 0.0
            if es_factible(x, y, A, b):
                candidatos.add((round(x, 10), round(y, 10)))
        if abs(a) > 1e-12:     # y=0
            x = c / a
            y = 0.0
            if es_factible(x, y, A, b):
                candidatos.add((round(x, 10), round(y, 10)))

    # Origen si aplica
    if es_factible(0.0, 0.0, A, b):
        candidatos.add((0.0, 0.0))

    return np.array(list(candidatos), dtype=float)

def grafico_max_2vars(c, A, b, mostrar=True):
    """
    Método gráfico:
      Max z = c1 x + c2 y
      s.a. A x <= b, x,y >= 0
    Devuelvo (punto_optimo, z_opt).
    Si mostrar=True, dibujo región factible y marco el óptimo.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    V = vertices_factibles(A, b)
    if V.size == 0:
        print("No hay región factible con las restricciones dadas.")
        return None, None

    Z = V @ c
    idx = np.argmax(Z)
    p_opt = V[idx]
    z_opt = Z[idx]

    # Tabla de evaluación de Z
    tabla = pd.DataFrame({"x1": V[:, 0], "x2": V[:, 1], "Z = c·x": Z})
    print("\nVértices factibles y evaluación de Z (ordenado):")
    print(tabla.sort_values("Z = c·x", ascending=False).reset_index(drop=True).round(6).to_string(index=False))

    if mostrar:
        # Rango de ploteo con margen
        xs = np.linspace(0, max(1, V[:, 0].max()) * 1.2, 400)
        ys = np.linspace(0, max(1, V[:, 1].max()) * 1.2, 400)

        # Sombreo de región factible con malla booleana
        XX, YY = np.meshgrid(xs, ys)
        mascara = np.ones_like(XX, dtype=bool)
        for i in range(A.shape[0]):
            mascara &= (A[i, 0] * XX + A[i, 1] * YY <= b[i] + 1e-12)
        mascara &= (XX >= -1e-12) & (YY >= -1e-12)

        plt.figure()
        # Dibujo de rectas de restricción
        for i in range(A.shape[0]):
            a, beta = A[i, 0], A[i, 1]
            if abs(beta) > 1e-12:
                y_line = (b[i] - a * xs) / beta
                plt.plot(xs, y_line, label=f"{a:.2f}x1 + {beta:.2f}x2 = {b[i]:.2f}")
            else:
                if abs(a) > 1e-12:
                    x_line = np.full_like(ys, b[i] / a)
                    plt.plot(x_line, ys, label=f"{a:.2f}x1 = {b[i]:.2f}")

        # Región factible
        plt.imshow(mascara[::-1], extent=[xs.min(), xs.max(), ys.min(), ys.max()],
                   alpha=0.2, origin='lower')

        # Vértices y óptimo
        plt.scatter(V[:, 0], V[:, 1], s=35)
        plt.scatter([p_opt[0]], [p_opt[1]], s=90, marker='*')
        plt.title("Método gráfico: región factible y óptimo")
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.xlim(0, xs.max())
        plt.ylim(0, ys.max())
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return p_opt, z_opt

# Interfaz
def correr_simplex_interactivo():
    print("\n=== SIMPLEX (Max, restricciones ≤, variables ≥ 0) ===")
    n = leer_entero("Número de variables: ")
    m = leer_entero("Número de restricciones (≤): ")

    c = leer_lista_float(f"Coeficientes de Z para x1..x{n} (ej. 3 5 2): ", n_esperado=n)

    A, b_vals = [], []
    for i in range(m):
        ai = leer_lista_float(f"Coeficientes de la restricción {i+1} (x1..x{n}) en '≤ b{i+1}': ", n_esperado=n)
        bi = float(input(f"  Valor de b{i+1}: "))
        A.append(ai)
        b_vals.append(bi)

    x, z, estado = simplex_max(A, b_vals, c, mostrar_pasos=True)
    if estado == "optimo":
        print("\n>> Solución óptima (Simplex)")
        for j, val in enumerate(x, start=1):
            print(f"   x{j} = {val:.6f}")
        print(f"   Z*   = {z:.6f}")
    else:
        print("\n>> El problema es ILIMITADO para Z (no hay cota superior).")

def correr_grafico_interactivo():
    print("\n=== MÉTODO GRÁFICO (2 variables, ≤, no negatividad) ===")
    print("Este módulo dibuja la región factible y marca el punto óptimo.\n")
    n = 2
    m = leer_entero("Número de restricciones (≤): ")
    c = leer_lista_float("Coeficientes de Z (x1, x2): ", n_esperado=n)

    A, b_vals = [], []
    for i in range(m):
        ai = leer_lista_float(f"Coeficientes restricción {i+1} (x1, x2) en '≤ b{i+1}': ", n_esperado=n)
        bi = float(input(f"  Valor de b{i+1}: "))
        A.append(ai)
        b_vals.append(bi)

    p, z = grafico_max_2vars(c, A, b_vals, mostrar=True)
    if p is not None:
        print(f"\n>> Óptimo gráfico: x1={p[0]:.6f}, x2={p[1]:.6f}, Z*={z:.6f}")

def main():
    print("================================")
    print("TORA Simplex y Método Gráfico ")
    print("================================")
    while True:
        print("\n1. Simplex (max, ≤)")
        print("2. Método gráfico (2 variables, ≤)")
        print("0. Salir")
        op = input("Opción: ").strip()
        if op == "1":
            correr_simplex_interactivo()
        elif op == "2":
            correr_grafico_interactivo()
        elif op == "0":
            print("Listo. Fin del programa.")
            break
        else:
            print("Opción inválida, intenta de nuevo.")

if __name__ == "__main__":
    main()
