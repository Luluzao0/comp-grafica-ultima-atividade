"""
Atividade Prática: Simulação de Ray Casting em Python
======================================================

Objetivo: Implementar uma simulação simplificada do algoritmo de ray casting 
para identificar qual triângulo de uma cena 2D é visível a partir de um ponto 
de projeção (câmera), considerando oclusão.

Conteúdo Relacionado:
- Pipeline tradicional de visualização
- Transformações geométricas
- Reflexão difusa
- Oclusão e visibilidade
- Ray casting
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path

# =============================================================================
# ETAPA 1: Modelagem da Cena
# =============================================================================
# Criação de dois triângulos em 2D com vértices definidos
# Definição do ponto de projeção (CA) e do ponto de observação (P)

# Triângulos definidos por seus vértices (x, y)
tri1 = np.array([[1, 3], [2, 5], [3, 3]])  # Triângulo 1 (laranja)
tri2 = np.array([[2, 2], [3, 4], [4, 2]])  # Triângulo 2 (azul)

# Centro de projeção (câmera) - origem do raio
CA = np.array([0, 0])

# Ponto de observação - destino do raio
P = np.array([3, 3])


# =============================================================================
# ETAPA 2: Visualização da Cena
# =============================================================================
def plot_scene(tri1, tri2, CA, P, visible_triangle=None, intersection_point=None):
    """
    Plota os triângulos, o ponto CA (câmera), o ponto P (observação) 
    e a linha de projeção (raio).
    
    Parâmetros:
    - tri1: array numpy com vértices do triângulo 1
    - tri2: array numpy com vértices do triângulo 2
    - CA: array numpy com coordenadas do centro de projeção
    - P: array numpy com coordenadas do ponto de observação
    - visible_triangle: string indicando qual triângulo é visível
    - intersection_point: ponto de interseção (se houver)
    """
    plt.figure(figsize=(8, 8))
    
    # Plotar os triângulos preenchidos
    plt.fill(tri1[:, 0], tri1[:, 1], 'orange', alpha=0.5, label='Triângulo 1', edgecolor='darkorange', linewidth=2)
    plt.fill(tri2[:, 0], tri2[:, 1], 'blue', alpha=0.5, label='Triângulo 2', edgecolor='darkblue', linewidth=2)
    
    # Plotar a linha de projeção (raio)
    plt.plot([CA[0], P[0]], [CA[1], P[1]], 'k--', linewidth=2, label='Raio projetado')
    
    # Plotar o centro de projeção (câmera)
    plt.scatter(*CA, color='black', s=100, zorder=5, label='CA (Câmera)')
    
    # Plotar o ponto de observação
    plt.scatter(*P, color='red', s=100, zorder=5, label='Ponto P')
    
    # Plotar o ponto de interseção, se existir
    if intersection_point is not None:
        plt.scatter(*intersection_point, color='green', s=150, marker='x', 
                   linewidths=3, zorder=6, label='Ponto de Interseção')
    
    # Configurações do gráfico
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)
    
    # Título com informação do triângulo visível
    title = 'Cena 2D com Ray Casting'
    if visible_triangle:
        title += f'\nTriângulo Visível: {visible_triangle}'
    plt.title(title, fontsize=14)
    
    # Ajustar limites dos eixos
    plt.xlim(-1, 6)
    plt.ylim(-1, 6)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig('ray_casting_result.png', dpi=150)
    plt.show()


# =============================================================================
# ETAPA 3: Interseção com Triângulos
# =============================================================================
def ray_intersects(triangle, CA, P, num_samples=100):
    """
    Verifica se o raio de CA para P intersecta o triângulo.
    
    Esta função usa amostragem ao longo do raio para verificar se algum 
    ponto está dentro do triângulo. Retorna True e o primeiro ponto de 
    interseção encontrado, ou False e None se não houver interseção.
    
    Parâmetros:
    - triangle: array numpy com os vértices do triângulo
    - CA: array numpy com coordenadas do centro de projeção
    - P: array numpy com coordenadas do ponto de observação
    - num_samples: número de amostras ao longo do raio
    
    Retorna:
    - (bool, point): tupla indicando se houve interseção e o ponto de interseção
    """
    # Criar um objeto Path a partir dos vértices do triângulo
    path = Path(triangle)
    
    # Direção do raio (vetor de CA para P)
    direction = P - CA
    
    # Amostrar pontos ao longo do raio usando interpolação linear
    for t in np.linspace(0, 1, num_samples):
        # Calcular ponto ao longo do raio: CA + t * (P - CA)
        point = CA + t * direction
        
        # Verificar se o ponto está dentro do triângulo
        if path.contains_point(point):
            return True, point
    
    return False, None


def find_visible_triangle(triangles, CA, P):
    """
    Encontra qual triângulo é visível (mais próximo) a partir do ponto CA
    na direção do ponto P.
    
    Parâmetros:
    - triangles: lista de triângulos (arrays numpy)
    - CA: centro de projeção
    - P: ponto de observação
    
    Retorna:
    - string indicando o triângulo visível
    - ponto de interseção mais próximo (ou None)
    """
    intersections = []
    
    # Verificar interseção com cada triângulo
    for i, triangle in enumerate(triangles):
        intersected, point = ray_intersects(triangle, CA, P)
        if intersected:
            distance = np.linalg.norm(point - CA)
            intersections.append({
                'triangle_idx': i,
                'triangle_name': f'Triângulo {i + 1}',
                'point': point,
                'distance': distance
            })
    
    if not intersections:
        return 'Nenhum triângulo intersectado', None
    
    # Ordenar por distância e retornar o mais próximo
    intersections.sort(key=lambda x: x['distance'])
    closest = intersections[0]
    
    return closest['triangle_name'], closest['point']


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("SIMULAÇÃO DE RAY CASTING EM 2D")
    print("=" * 60)
    
    # Mostrar configuração da cena
    print("\n--- Configuração da Cena ---")
    print(f"Centro de Projeção (CA): {CA}")
    print(f"Ponto de Observação (P): {P}")
    print(f"\nTriângulo 1 (vértices):\n{tri1}")
    print(f"\nTriângulo 2 (vértices):\n{tri2}")
    
    # Verificar interseções individuais
    print("\n--- Verificação de Interseções ---")
    
    inter1, pt1 = ray_intersects(tri1, CA, P)
    inter2, pt2 = ray_intersects(tri2, CA, P)
    
    print(f"Triângulo 1: {'Intersectado' if inter1 else 'Não intersectado'}")
    if inter1:
        print(f"  Ponto de interseção: {pt1}")
        print(f"  Distância de CA: {np.linalg.norm(pt1 - CA):.4f}")
    
    print(f"Triângulo 2: {'Intersectado' if inter2 else 'Não intersectado'}")
    if inter2:
        print(f"  Ponto de interseção: {pt2}")
        print(f"  Distância de CA: {np.linalg.norm(pt2 - CA):.4f}")
    
    # Determinar qual triângulo é visível (oclusão)
    print("\n--- Determinação de Visibilidade (Oclusão) ---")
    
    triangles = [tri1, tri2]
    visible, intersection_pt = find_visible_triangle(triangles, CA, P)
    
    print(f"Triângulo visível: {visible}")
    if intersection_pt is not None:
        print(f"Ponto de interseção mais próximo: {intersection_pt}")
    
    # Plotar a cena com resultado
    print("\n--- Renderizando Cena ---")
    plot_scene(tri1, tri2, CA, P, visible, intersection_pt)
    
    print("\n" + "=" * 60)
    print("Simulação concluída! Imagem salva em 'ray_casting_result.png'")
    print("=" * 60)


# =============================================================================
# DESAFIO EXTRA
# =============================================================================
def desafio_extra():
    """
    Implementação do desafio extra:
    - Adicionar mais triângulos à cena
    - Simular múltiplos raios
    """
    print("\n" + "=" * 60)
    print("DESAFIO EXTRA: CENA COM MÚLTIPLOS TRIÂNGULOS E RAIOS")
    print("=" * 60)
    
    # Triângulos adicionais
    triangles_extra = [
        np.array([[1, 3], [2, 5], [3, 3]]),   # Triângulo 1
        np.array([[2, 2], [3, 4], [4, 2]]),   # Triângulo 2
        np.array([[4, 4], [5, 6], [6, 4]]),   # Triângulo 3
        np.array([[0.5, 1], [1.5, 2.5], [2.5, 1]])  # Triângulo 4
    ]
    
    colors = ['orange', 'blue', 'green', 'purple']
    
    # Centro de projeção
    CA_extra = np.array([0, 0])
    
    # Múltiplos pontos de observação (múltiplos raios)
    points = [
        np.array([3, 3]),
        np.array([5, 5]),
        np.array([1.5, 2]),
        np.array([6, 4])
    ]
    
    plt.figure(figsize=(10, 10))
    
    # Plotar triângulos
    for i, tri in enumerate(triangles_extra):
        plt.fill(tri[:, 0], tri[:, 1], colors[i], alpha=0.4, 
                label=f'Triângulo {i + 1}', edgecolor='black', linewidth=2)
    
    # Plotar câmera
    plt.scatter(*CA_extra, color='black', s=150, zorder=5, label='CA (Câmera)')
    
    # Processar cada raio
    ray_colors = ['red', 'cyan', 'magenta', 'yellow']
    for j, P_point in enumerate(points):
        # Encontrar triângulo visível
        visible, inter_pt = find_visible_triangle(triangles_extra, CA_extra, P_point)
        
        # Plotar raio
        plt.plot([CA_extra[0], P_point[0]], [CA_extra[1], P_point[1]], 
                color=ray_colors[j], linestyle='--', linewidth=1.5, 
                label=f'Raio {j + 1} → {visible}')
        
        # Plotar ponto de destino
        plt.scatter(*P_point, color=ray_colors[j], s=80, zorder=5)
        
        # Plotar interseção
        if inter_pt is not None:
            plt.scatter(*inter_pt, color=ray_colors[j], s=100, marker='x', 
                       linewidths=2, zorder=6)
    
    plt.legend(loc='upper right', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)
    plt.title('Desafio Extra: Ray Casting com Múltiplos Triângulos e Raios', fontsize=14)
    plt.xlim(-1, 8)
    plt.ylim(-1, 8)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('ray_casting_extra.png', dpi=150)
    plt.show()
    
    print("Imagem do desafio extra salva em 'ray_casting_extra.png'")


# Para executar o desafio extra, descomente a linha abaixo:
# desafio_extra()
