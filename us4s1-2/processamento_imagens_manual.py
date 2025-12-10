"""
Atividade Prática: Processamento de Imagens sem Bibliotecas
Objetivo: Compreender como funcionam os filtros digitais (convolução e correlação)
implementando-os manualmente em Python, sem recorrer a bibliotecas prontas.

Situação-Problema: Desenvolver um sistema de visão computacional para um robô
que precisa identificar bordas de objetos em imagens, sem usar bibliotecas externas.
"""

# =============================================================================
# PASSO 1 – Representação da Imagem
# =============================================================================

# Matriz representando uma pequena imagem em níveis de cinza (0 a 255)
imagem_exemplo = [
    [100, 100, 100, 100, 100],
    [100, 200, 200, 200, 100],
    [100, 200,  50, 200, 100],
    [100, 200, 200, 200, 100],
    [100, 100, 100, 100, 100]
]

def exibir_matriz(matriz, titulo="Matriz"):
    """Exibe uma matriz de forma formatada"""
    print(f"\n{titulo}:")
    print("-" * 40)
    for linha in matriz:
        print("  ".join(f"{val:4}" for val in linha))
    print("-" * 40)

exibir_matriz(imagem_exemplo, "Imagem Original (5x5)")

# =============================================================================
# PASSO 2 – Definição de Filtros
# =============================================================================

# Filtro Laplaciano para detectar bordas
filtro_laplaciano = [
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
]

# Filtro Sobel X (detecta bordas verticais)
filtro_sobel_x = [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
]

# Filtro Sobel Y (detecta bordas horizontais)
filtro_sobel_y = [
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
]

# Filtro de Média (suavização)
filtro_media = [
    [1/9, 1/9, 1/9],
    [1/9, 1/9, 1/9],
    [1/9, 1/9, 1/9]
]

# Filtro Gaussiano simplificado (suavização)
filtro_gaussiano = [
    [1/16, 2/16, 1/16],
    [2/16, 4/16, 2/16],
    [1/16, 2/16, 1/16]
]

print("\nFiltros Definidos:")
exibir_matriz(filtro_laplaciano, "Filtro Laplaciano")
exibir_matriz(filtro_sobel_x, "Filtro Sobel X (Bordas Verticais)")
exibir_matriz(filtro_sobel_y, "Filtro Sobel Y (Bordas Horizontais)")

# =============================================================================
# PASSO 3 – Implementação da Convolução (SEM BIBLIOTECAS)
# =============================================================================

def aplicar_convolucao(imagem, filtro):
    """
    Aplica um filtro de convolução sobre uma imagem.
    
    Args:
        imagem: Matriz 2D representando a imagem em níveis de cinza
        filtro: Matriz 2D representando o filtro/máscara
    
    Returns:
        Matriz 2D com o resultado da convolução
    """
    altura = len(imagem)
    largura = len(imagem[0])
    tamanho_filtro = len(filtro)
    offset = tamanho_filtro // 2
    
    # Cria matriz de saída preenchida com zeros
    resultado = [[0 for _ in range(largura)] for _ in range(altura)]
    
    # Percorre cada pixel da imagem (exceto bordas)
    for i in range(offset, altura - offset):
        for j in range(offset, largura - offset):
            soma = 0
            # Aplica o filtro
            for fi in range(tamanho_filtro):
                for fj in range(tamanho_filtro):
                    soma += imagem[i - offset + fi][j - offset + fj] * filtro[fi][fj]
            resultado[i][j] = soma
    
    return resultado

# =============================================================================
# DESAFIO 4 – Função de Normalização
# =============================================================================

def normalizar(matriz, min_val=0, max_val=255):
    """
    Normaliza os valores da matriz para o intervalo [min_val, max_val].
    
    Args:
        matriz: Matriz 2D com valores a serem normalizados
        min_val: Valor mínimo do intervalo de saída
        max_val: Valor máximo do intervalo de saída
    
    Returns:
        Matriz 2D com valores normalizados
    """
    # Encontra os valores mínimo e máximo da matriz
    valores = [val for linha in matriz for val in linha]
    val_min = min(valores)
    val_max = max(valores)
    
    # Evita divisão por zero
    if val_max == val_min:
        return [[min_val for _ in linha] for linha in matriz]
    
    # Normaliza cada valor
    resultado = []
    for linha in matriz:
        linha_normalizada = []
        for val in linha:
            normalizado = int((val - val_min) / (val_max - val_min) * (max_val - min_val) + min_val)
            linha_normalizada.append(normalizado)
        resultado.append(linha_normalizada)
    
    return resultado

# =============================================================================
# PASSO 4 – Teste dos Filtros
# =============================================================================

print("\n" + "=" * 60)
print("TESTE DOS FILTROS")
print("=" * 60)

# Aplicar Filtro Laplaciano
resultado_laplaciano = aplicar_convolucao(imagem_exemplo, filtro_laplaciano)
resultado_laplaciano_norm = normalizar(resultado_laplaciano)

exibir_matriz(resultado_laplaciano, "Resultado Laplaciano (sem normalização)")
exibir_matriz(resultado_laplaciano_norm, "Resultado Laplaciano (normalizado)")

# Aplicar Filtro Sobel X
resultado_sobel_x = aplicar_convolucao(imagem_exemplo, filtro_sobel_x)
resultado_sobel_x_norm = normalizar(resultado_sobel_x)

exibir_matriz(resultado_sobel_x, "Resultado Sobel X (sem normalização)")
exibir_matriz(resultado_sobel_x_norm, "Resultado Sobel X (normalizado)")

# Aplicar Filtro Sobel Y
resultado_sobel_y = aplicar_convolucao(imagem_exemplo, filtro_sobel_y)
resultado_sobel_y_norm = normalizar(resultado_sobel_y)

exibir_matriz(resultado_sobel_y, "Resultado Sobel Y (sem normalização)")
exibir_matriz(resultado_sobel_y_norm, "Resultado Sobel Y (normalizado)")

# =============================================================================
# DESAFIO – Carregar e Processar Imagem Real (usando apenas leitura básica)
# =============================================================================

def carregar_imagem_png(caminho):
    """
    Carrega uma imagem PNG e converte para escala de cinza.
    Usa apenas a biblioteca padrão do Python para leitura de bytes.
    Para simplificação, usamos PIL apenas para carregar a imagem.
    """
    try:
        # Usando PIL apenas para carregar a imagem (alternativa sem bibliotecas seria muito complexa)
        from PIL import Image
        img = Image.open(caminho).convert('L')  # Converte para escala de cinza
        largura, altura = img.size
        pixels = list(img.getdata())
        
        # Converte para matriz 2D
        matriz = []
        for i in range(altura):
            linha = pixels[i * largura:(i + 1) * largura]
            matriz.append(list(linha))
        
        return matriz
    except ImportError:
        print("PIL não disponível. Usando imagem de exemplo.")
        return None
    except FileNotFoundError:
        print(f"Arquivo {caminho} não encontrado.")
        return None

def salvar_como_pgm(matriz, caminho):
    """
    Salva uma matriz como imagem PGM (formato simples, sem bibliotecas).
    """
    altura = len(matriz)
    largura = len(matriz[0])
    
    with open(caminho, 'w') as f:
        f.write("P2\n")  # Formato PGM ASCII
        f.write(f"{largura} {altura}\n")
        f.write("255\n")
        for linha in matriz:
            f.write(" ".join(str(int(max(0, min(255, val)))) for val in linha) + "\n")
    
    print(f"Imagem salva em: {caminho}")

print("\n" + "=" * 60)
print("PROCESSAMENTO DE IMAGEM REAL")
print("=" * 60)

# Tenta carregar imagem real
imagem_real = carregar_imagem_png('a.png')

if imagem_real:
    print(f"\nImagem carregada: {len(imagem_real)}x{len(imagem_real[0])} pixels")
    
    # Aplica filtros na imagem real
    print("\nAplicando filtros na imagem real...")
    
    # Laplaciano
    resultado_real_laplaciano = aplicar_convolucao(imagem_real, filtro_laplaciano)
    resultado_real_laplaciano_norm = normalizar(resultado_real_laplaciano)
    salvar_como_pgm(resultado_real_laplaciano_norm, 'resultado_laplaciano.pgm')
    
    # Sobel X
    resultado_real_sobel_x = aplicar_convolucao(imagem_real, filtro_sobel_x)
    resultado_real_sobel_x_norm = normalizar(resultado_real_sobel_x)
    salvar_como_pgm(resultado_real_sobel_x_norm, 'resultado_sobel_x.pgm')
    
    # Sobel Y
    resultado_real_sobel_y = aplicar_convolucao(imagem_real, filtro_sobel_y)
    resultado_real_sobel_y_norm = normalizar(resultado_real_sobel_y)
    salvar_como_pgm(resultado_real_sobel_y_norm, 'resultado_sobel_y.pgm')
    
    print("\nFiltros aplicados e salvos com sucesso!")

# =============================================================================
# ANÁLISE E EXPLICAÇÕES
# =============================================================================

print("\n" + "=" * 60)
print("ANÁLISE DOS FILTROS")
print("=" * 60)

explicacoes = """
1. FILTRO LAPLACIANO:
   - Detecta bordas em TODAS as direções
   - Realça regiões onde há mudança brusca de intensidade
   - Valores positivos e negativos indicam transições claro→escuro e escuro→claro
   - Útil para detecção de contornos gerais

2. FILTRO SOBEL X (Horizontal):
   - Detecta bordas VERTICAIS (transições da esquerda para direita)
   - Realça linhas verticais na imagem
   - O gradiente é calculado na direção horizontal

3. FILTRO SOBEL Y (Vertical):
   - Detecta bordas HORIZONTAIS (transições de cima para baixo)
   - Realça linhas horizontais na imagem
   - O gradiente é calculado na direção vertical

4. COMPARAÇÃO:
   - Laplaciano: detecta todas as bordas, mais sensível a ruído
   - Sobel X: melhor para bordas verticais (ex: laterais de objetos)
   - Sobel Y: melhor para bordas horizontais (ex: topo/base de objetos)
   - Combinar Sobel X e Y dá uma detecção mais completa de bordas

5. NORMALIZAÇÃO:
   - Necessária porque a convolução pode gerar valores fora de [0, 255]
   - Mapeia os resultados de volta para o intervalo válido de pixels
   - Preserva a proporção relativa entre os valores
"""

print(explicacoes)
