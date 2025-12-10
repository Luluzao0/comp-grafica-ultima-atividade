"""
Atividade Prática: Visualização em Python
==========================================

PARTE I: Modelo de Iluminação de Phong em Python
PARTE II: Comparação de Tonalização Constante vs Interpolada

Objetivo:
- Entender como os três componentes do modelo de Phong (ambiente, difusa e especular) 
  influenciam a iluminação.
- Explorar os parâmetros ka, kd, ks e shininess para observar diferentes efeitos visuais.
- Comparar tonalização constante vs interpolada em uma malha simples.
- Relacionar teoria com prática.

Disciplina: Computação Gráfica
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import matplotlib.colors as mcolors


# =============================================================================
# PARTE I: Modelo de Iluminação de Phong
# =============================================================================

def phong_model(normal, light_dir, view_dir,
                Ia=0.1, Id=0.7, Is=0.5,
                ka=0.5, kd=0.7, ks=0.9, shininess=20):
    """
    Calcula a intensidade de iluminação usando o modelo de Phong.
    
    Parâmetros:
    - normal: vetor normal da superfície
    - light_dir: direção da luz
    - view_dir: direção do observador
    - Ia, Id, Is: intensidades ambiente, difusa e especular
    - ka, kd, ks: coeficientes ambiente, difuso e especular
    - shininess: expoente especular (controla o tamanho do brilho)
    
    Retorna:
    - Intensidade final de iluminação
    """
    # Normalização dos vetores
    normal = normal / np.linalg.norm(normal)
    light_dir = light_dir / np.linalg.norm(light_dir)
    view_dir = view_dir / np.linalg.norm(view_dir)

    # Componente ambiente - iluminação constante independente da posição
    Iamb = Ia * ka

    # Componente difusa - depende do ângulo entre normal e direção da luz
    diff = max(np.dot(normal, light_dir), 0)
    Idiff = Id * kd * diff

    # Componente especular - reflexão espelhada
    reflect_dir = 2 * np.dot(normal, light_dir) * normal - light_dir
    spec = max(np.dot(view_dir, reflect_dir), 0) ** shininess
    Ispec = Is * ks * spec

    # Intensidade final é a soma dos três componentes
    return Iamb + Idiff + Ispec


def parte1_superficie_plana():
    """
    PARTE I: Demonstração do modelo de Phong em uma superfície plana.
    """
    print("=" * 60)
    print("PARTE I: MODELO DE ILUMINAÇÃO DE PHONG")
    print("=" * 60)
    
    # Criando uma grade de pontos simulando uma superfície
    x = np.linspace(-1, 1, 50)
    y = np.linspace(-1, 1, 50)
    X, Y = np.meshgrid(x, y)

    # Normal da superfície (plana - apontando para cima em Z)
    normal = np.array([0, 0, 1])
    light_dir = np.array([1, 1, 1])
    view_dir = np.array([0, 0, 1])

    # Calculando intensidade para cada ponto
    intensity = np.zeros_like(X)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            intensity[i, j] = phong_model(normal, light_dir, view_dir)

    # Plotando resultado
    plt.figure(figsize=(8, 6))
    im = plt.imshow(intensity, cmap='inferno', extent=(-1, 1, -1, 1))
    plt.title("Iluminação de Phong - Superfície Plana", fontsize=14)
    plt.colorbar(im, label="Intensidade da luz")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.savefig('phong_superficie_plana.png', dpi=150)
    plt.show()
    
    print("Imagem salva: phong_superficie_plana.png")
    print(f"\nParâmetros utilizados:")
    print(f"  Normal: {normal}")
    print(f"  Direção da luz: {light_dir}")
    print(f"  Direção do observador: {view_dir}")


def parte1_variacao_shininess():
    """
    Demonstra como o parâmetro shininess afeta o brilho especular.
    """
    print("\n--- Variação do Shininess ---")
    
    normal = np.array([0, 0, 1])
    light_dir = np.array([1, 1, 1])
    view_dir = np.array([0, 0, 1])
    
    shininess_values = [5, 20, 50, 100]
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    x = np.linspace(-1, 1, 50)
    y = np.linspace(-1, 1, 50)
    X, Y = np.meshgrid(x, y)
    
    for idx, s in enumerate(shininess_values):
        intensity = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                intensity[i, j] = phong_model(normal, light_dir, view_dir, shininess=s)
        
        im = axes[idx].imshow(intensity, cmap='inferno', extent=(-1, 1, -1, 1))
        axes[idx].set_title(f'Shininess = {s}', fontsize=12)
        plt.colorbar(im, ax=axes[idx])
    
    plt.suptitle('Efeito do Parâmetro Shininess no Brilho Especular', fontsize=14)
    plt.tight_layout()
    plt.savefig('phong_shininess_comparacao.png', dpi=150)
    plt.show()
    
    print("Imagem salva: phong_shininess_comparacao.png")


def parte1_variacao_luz():
    """
    Demonstra como diferentes direções de luz afetam a iluminação.
    """
    print("\n--- Variação da Direção da Luz ---")
    
    normal = np.array([0, 0, 1])
    view_dir = np.array([0, 0, 1])
    
    light_directions = [
        np.array([1, 1, 1]),
        np.array([-1, 1, 1]),
        np.array([0, 0, 1]),
        np.array([1, 0, 0.5])
    ]
    light_names = ['(1,1,1)', '(-1,1,1)', '(0,0,1)', '(1,0,0.5)']
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    x = np.linspace(-1, 1, 50)
    y = np.linspace(-1, 1, 50)
    X, Y = np.meshgrid(x, y)
    
    for idx, (light_dir, name) in enumerate(zip(light_directions, light_names)):
        intensity = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                intensity[i, j] = phong_model(normal, light_dir, view_dir)
        
        im = axes[idx].imshow(intensity, cmap='inferno', extent=(-1, 1, -1, 1))
        axes[idx].set_title(f'Direção da Luz = {name}', fontsize=12)
        plt.colorbar(im, ax=axes[idx])
    
    plt.suptitle('Efeito da Direção da Luz na Iluminação', fontsize=14)
    plt.tight_layout()
    plt.savefig('phong_luz_comparacao.png', dpi=150)
    plt.show()
    
    print("Imagem salva: phong_luz_comparacao.png")


# =============================================================================
# PARTE II: Tonalização Constante vs Interpolada
# =============================================================================

def phong_reflection(normal, light_dir, view_dir,
                     ka=0.2, kd=0.7, ks=0.5, s=10,
                     Ia=np.array([0.1, 0.1, 0.1]),
                     Id=np.array([1.0, 1.0, 1.0]),
                     Is=np.array([1.0, 1.0, 1.0])):
    """
    Calcula a cor resultante em um ponto usando o modelo de Phong (versão RGB).
    
    Parâmetros:
    - normal: vetor normal da superfície
    - light_dir: direção da luz
    - view_dir: direção do observador
    - ka, kd, ks: coeficientes ambiente, difuso e especular
    - s: expoente especular
    - Ia, Id, Is: cores/intensidades ambiente, difusa e especular (RGB)
    
    Retorna:
    - Cor RGB resultante
    """
    # Normalização
    normal = normal / np.linalg.norm(normal)
    light_dir = light_dir / np.linalg.norm(light_dir)
    view_dir = view_dir / np.linalg.norm(view_dir)

    # Componente ambiente
    Iamb = ka * Ia

    # Componente difusa
    diff = max(np.dot(normal, light_dir), 0.0)
    Idiff = kd * diff * Id

    # Componente especular
    reflect_dir = 2 * np.dot(normal, light_dir) * normal - light_dir
    spec = max(np.dot(view_dir, reflect_dir), 0.0) ** s
    Ispec = ks * spec * Is

    # Cor final (limitada a [0, 1])
    color = Iamb + Idiff + Ispec
    return np.clip(color, 0, 1)


def parte2_tonalizacao():
    """
    PARTE II: Comparação entre tonalização constante e interpolada.
    """
    print("\n" + "=" * 60)
    print("PARTE II: TONALIZAÇÃO CONSTANTE VS INTERPOLADA")
    print("=" * 60)
    
    # Definição de vértices de um triângulo
    vertices = np.array([[0, 0, 0],
                         [1, 0, 0],
                         [0.5, 1, 0]])

    # Normais (iguais para simplificação - superfície plana)
    normal = np.array([0, 0, 1])

    # Direções de luz e câmera
    light_dir = np.array([0.5, 0.5, 1])
    view_dir = np.array([0, 0, 1])

    # Cores nos vértices usando modelo de Phong
    colors = [phong_reflection(normal, light_dir, view_dir) for v in vertices]
    colors_array = np.array(colors)

    # Tonalização constante: mesma cor em todo polígono (média das cores dos vértices)
    constant_color = np.mean(colors_array, axis=0)

    print(f"\nCores calculadas nos vértices:")
    for i, c in enumerate(colors):
        print(f"  Vértice {i}: RGB = {c}")
    print(f"\nCor constante (média): RGB = {constant_color}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Tonalização Constante
    axes[0].fill(vertices[:, 0], vertices[:, 1], color=constant_color)
    axes[0].set_title("Tonalização Constante (Flat Shading)", fontsize=12)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_xlim(-0.2, 1.2)
    axes[0].set_ylim(-0.2, 1.2)
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)

    # Tonalização Interpolada (Gouraud-like shading)
    # Criar uma grade para interpolação
    from scipy.interpolate import LinearNDInterpolator
    
    # Pontos dos vértices e suas cores
    points = vertices[:, :2]
    
    # Criar grade para interpolação
    xi = np.linspace(0, 1, 100)
    yi = np.linspace(0, 1, 100)
    Xi, Yi = np.meshgrid(xi, yi)
    
    # Interpolar cada canal de cor separadamente
    interpolated_image = np.zeros((100, 100, 3))
    for channel in range(3):
        interp = LinearNDInterpolator(points, colors_array[:, channel])
        interpolated_image[:, :, channel] = interp(Xi, Yi)
    
    # Preencher valores NaN (fora do triângulo) com branco
    interpolated_image = np.nan_to_num(interpolated_image, nan=1.0)
    
    # Criar máscara do triângulo
    from matplotlib.path import Path
    triangle_path = Path(vertices[:, :2])
    mask = np.zeros((100, 100), dtype=bool)
    for i in range(100):
        for j in range(100):
            if triangle_path.contains_point([Xi[i, j], Yi[i, j]]):
                mask[i, j] = True
    
    # Aplicar máscara (fundo branco)
    for i in range(100):
        for j in range(100):
            if not mask[i, j]:
                interpolated_image[i, j] = [1, 1, 1]
    
    axes[1].imshow(interpolated_image, origin='lower', extent=[0, 1, 0, 1])
    axes[1].set_title("Tonalização Interpolada (Gouraud Shading)", fontsize=12)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_xlim(-0.2, 1.2)
    axes[1].set_ylim(-0.2, 1.2)
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Comparação: Tonalização Constante vs Interpolada', fontsize=14)
    plt.tight_layout()
    plt.savefig('tonalizacao_comparacao.png', dpi=150)
    plt.show()
    
    print("\nImagem salva: tonalizacao_comparacao.png")


def parte2_variacao_parametros():
    """
    Desafio: Variação dos parâmetros ka, kd, ks e s.
    """
    print("\n--- Variação dos Parâmetros de Iluminação ---")
    
    vertices = np.array([[0, 0, 0],
                         [1, 0, 0],
                         [0.5, 1, 0]])
    
    normal = np.array([0, 0, 1])
    light_dir = np.array([0.5, 0.5, 1])
    view_dir = np.array([0, 0, 1])
    
    # Diferentes configurações de parâmetros
    configs = [
        {'ka': 0.1, 'kd': 0.9, 'ks': 0.1, 's': 10, 'name': 'Difuso dominante'},
        {'ka': 0.1, 'kd': 0.3, 'ks': 0.9, 's': 50, 'name': 'Especular dominante'},
        {'ka': 0.8, 'kd': 0.1, 'ks': 0.1, 's': 10, 'name': 'Ambiente dominante'},
        {'ka': 0.3, 'kd': 0.5, 'ks': 0.5, 's': 30, 'name': 'Balanceado'},
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    for idx, config in enumerate(configs):
        colors = [phong_reflection(normal, light_dir, view_dir, 
                                   ka=config['ka'], kd=config['kd'], 
                                   ks=config['ks'], s=config['s']) 
                  for v in vertices]
        constant_color = np.mean(colors, axis=0)
        
        axes[idx].fill(vertices[:, 0], vertices[:, 1], color=constant_color)
        axes[idx].set_title(f"{config['name']}\nka={config['ka']}, kd={config['kd']}, "
                           f"ks={config['ks']}, s={config['s']}", fontsize=10)
        axes[idx].set_xlim(-0.2, 1.2)
        axes[idx].set_ylim(-0.2, 1.2)
        axes[idx].set_aspect('equal')
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Efeito dos Parâmetros de Iluminação', fontsize=14)
    plt.tight_layout()
    plt.savefig('parametros_iluminacao.png', dpi=150)
    plt.show()
    
    print("Imagem salva: parametros_iluminacao.png")


def parte2_multiplos_poligonos():
    """
    Desafio: Criar novos polígonos e comparar tonalização.
    """
    print("\n--- Múltiplos Polígonos ---")
    
    normal = np.array([0, 0, 1])
    light_dir = np.array([0.5, 0.5, 1])
    view_dir = np.array([0, 0, 1])
    
    # Definir múltiplos triângulos
    triangles = [
        np.array([[0, 0], [1, 0], [0.5, 0.8]]),
        np.array([[1.2, 0], [2.2, 0], [1.7, 0.8]]),
        np.array([[0.6, 1], [1.6, 1], [1.1, 1.8]]),
    ]
    
    # Diferentes normais para cada triângulo (simulando superfícies inclinadas)
    normals = [
        np.array([0, 0, 1]),
        np.array([0.3, 0, 0.95]),
        np.array([-0.2, 0.2, 0.96]),
    ]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Tonalização Constante
    for tri, n in zip(triangles, normals):
        n = n / np.linalg.norm(n)
        color = phong_reflection(n, light_dir, view_dir)
        axes[0].fill(tri[:, 0], tri[:, 1], color=color, edgecolor='black', linewidth=1)
    
    axes[0].set_title("Tonalização Constante - Múltiplos Polígonos", fontsize=12)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    
    # Tonalização com variação de cores nos vértices
    for tri, n in zip(triangles, normals):
        # Simular diferentes normais nos vértices para efeito de interpolação
        vertex_colors = []
        for i, v in enumerate(tri):
            # Perturbar levemente a normal para cada vértice
            perturbed_normal = n + np.array([0.1 * (i - 1), 0.1 * (i - 1), 0])
            perturbed_normal = perturbed_normal / np.linalg.norm(perturbed_normal)
            perturbed_normal = np.append(perturbed_normal[:2], abs(perturbed_normal[2]) if len(perturbed_normal) > 2 else 1)
            color = phong_reflection(perturbed_normal, light_dir, view_dir)
            vertex_colors.append(color)
        
        # Usar cor média com leve variação
        mean_color = np.mean(vertex_colors, axis=0)
        axes[1].fill(tri[:, 0], tri[:, 1], color=mean_color, edgecolor='black', linewidth=1)
    
    axes[1].set_title("Tonalização com Variação - Múltiplos Polígonos", fontsize=12)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Comparação com Múltiplos Polígonos', fontsize=14)
    plt.tight_layout()
    plt.savefig('multiplos_poligonos.png', dpi=150)
    plt.show()
    
    print("Imagem salva: multiplos_poligonos.png")


# =============================================================================
# DESAFIO EXTRA: Adicionar Textura
# =============================================================================

def desafio_textura():
    """
    Desafio: Adicionar uma textura simples sobre o polígono.
    """
    print("\n" + "=" * 60)
    print("DESAFIO EXTRA: TEXTURA SOBRE POLÍGONO")
    print("=" * 60)
    
    # Criar uma textura procedural (padrão xadrez)
    texture_size = 50
    texture = np.zeros((texture_size, texture_size, 3))
    
    # Criar padrão xadrez
    for i in range(texture_size):
        for j in range(texture_size):
            if (i // 10 + j // 10) % 2 == 0:
                texture[i, j] = [0.8, 0.2, 0.2]  # Vermelho
            else:
                texture[i, j] = [0.2, 0.2, 0.8]  # Azul
    
    # Aplicar iluminação de Phong sobre a textura
    normal = np.array([0, 0, 1])
    light_dir = np.array([0.5, 0.5, 1])
    view_dir = np.array([0, 0, 1])
    
    # Calcular fator de iluminação
    light_factor = phong_model(normal, light_dir, view_dir,
                               Ia=0.2, Id=0.6, Is=0.3,
                               ka=0.3, kd=0.7, ks=0.5, shininess=20)
    
    # Aplicar iluminação à textura
    textured_illuminated = texture * light_factor
    textured_illuminated = np.clip(textured_illuminated, 0, 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Textura original
    axes[0].imshow(texture, extent=(0, 1, 0, 1), origin='lower')
    axes[0].set_title("Textura Original", fontsize=12)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    
    # Textura com iluminação
    axes[1].imshow(textured_illuminated, extent=(0, 1, 0, 1), origin='lower')
    axes[1].set_title(f"Textura com Iluminação\n(Fator: {light_factor:.3f})", fontsize=12)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    
    # Textura aplicada a um polígono (triângulo)
    vertices = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
    
    # Criar máscara triangular
    from matplotlib.path import Path
    triangle_path = Path(vertices)
    
    xi = np.linspace(0, 1, texture_size)
    yi = np.linspace(0, 1, texture_size)
    Xi, Yi = np.meshgrid(xi, yi)
    
    masked_texture = textured_illuminated.copy()
    for i in range(texture_size):
        for j in range(texture_size):
            if not triangle_path.contains_point([Xi[i, j], Yi[i, j]]):
                masked_texture[i, j] = [1, 1, 1]  # Fundo branco
    
    axes[2].imshow(masked_texture, extent=(0, 1, 0, 1), origin='lower')
    axes[2].plot(np.append(vertices[:, 0], vertices[0, 0]), 
                 np.append(vertices[:, 1], vertices[0, 1]), 'k-', linewidth=2)
    axes[2].set_title("Textura Aplicada ao Triângulo", fontsize=12)
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    
    plt.suptitle('Desafio: Aplicação de Textura com Iluminação', fontsize=14)
    plt.tight_layout()
    plt.savefig('textura_iluminada.png', dpi=150)
    plt.show()
    
    print("Imagem salva: textura_iluminada.png")


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("*" * 60)
    print("ATIVIDADE: VISUALIZAÇÃO EM PYTHON")
    print("Modelo de Iluminação de Phong e Tonalização")
    print("*" * 60)
    
    # PARTE I: Modelo de Phong
    parte1_superficie_plana()
    parte1_variacao_shininess()
    parte1_variacao_luz()
    
    # PARTE II: Tonalização
    parte2_tonalizacao()
    parte2_variacao_parametros()
    parte2_multiplos_poligonos()
    
    # DESAFIO EXTRA: Textura
    desafio_textura()
    
    print("\n" + "*" * 60)
    print("ATIVIDADE CONCLUÍDA!")
    print("Todas as imagens foram salvas no diretório atual.")
    print("*" * 60)
