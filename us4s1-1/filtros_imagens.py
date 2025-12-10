"""
Atividade Prática: Filtros de Imagens Digitais
Objetivo: Explorar filtros digitais em imagens utilizando Python e bibliotecas como OpenCV e Matplotlib.
"""

# =============================================================================
# PREPARAÇÃO - Importação das Bibliotecas
# =============================================================================
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# PARTE 1 – Carregar e Visualizar a Imagem Original
# =============================================================================

# Carregar a imagem original
# Imagens disponíveis: a.png, b.png, c.png
imagem = cv2.imread('a.png')

# Converter de BGR para RGB (OpenCV carrega em BGR)
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

# Converter para escala de cinza
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

# Visualizar a imagem original
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(imagem_rgb)
plt.title('Imagem Original (Colorida)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original (Escala de Cinza)')
plt.axis('off')

plt.tight_layout()
plt.show()

print(f'Dimensões da imagem: {imagem.shape}')

# =============================================================================
# PARTE 2 – Aplicar Filtros Básicos
# =============================================================================

# -----------------------------------------------------------------------------
# Filtro Negativo
# O filtro negativo inverte os valores de intensidade de cada pixel.
# -----------------------------------------------------------------------------
imagem_negativo = 255 - imagem_cinza

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(imagem_negativo, cmap='gray')
plt.title('Filtro Negativo')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Filtro de Limiarização (Threshold)
# Converte a imagem em binária com base em um valor de limiar.
# -----------------------------------------------------------------------------
valor_limiar = 127
_, imagem_limiar = cv2.threshold(imagem_cinza, valor_limiar, 255, cv2.THRESH_BINARY)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(imagem_limiar, cmap='gray')
plt.title(f'Limiarização (Limiar = {valor_limiar})')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 3 – Filtros por Convolução
# =============================================================================

# -----------------------------------------------------------------------------
# Filtro Laplaciano
# Detecta bordas em todas as direções.
# -----------------------------------------------------------------------------
imagem_laplaciano = cv2.Laplacian(imagem_cinza, cv2.CV_64F)
imagem_laplaciano = np.uint8(np.absolute(imagem_laplaciano))

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(imagem_laplaciano, cmap='gray')
plt.title('Filtro Laplaciano')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Filtro Sobel
# Detecta bordas nas direções X e Y separadamente.
# -----------------------------------------------------------------------------
# Sobel X - detecta bordas verticais
sobel_x = cv2.Sobel(imagem_cinza, cv2.CV_64F, 1, 0, ksize=3)
sobel_x = np.uint8(np.absolute(sobel_x))

# Sobel Y - detecta bordas horizontais
sobel_y = cv2.Sobel(imagem_cinza, cv2.CV_64F, 0, 1, ksize=3)
sobel_y = np.uint8(np.absolute(sobel_y))

# Combinação de Sobel X e Y
sobel_combinado = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

plt.figure(figsize=(15, 4))

plt.subplot(1, 4, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(sobel_x, cmap='gray')
plt.title('Sobel X (Bordas Verticais)')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(sobel_y, cmap='gray')
plt.title('Sobel Y (Bordas Horizontais)')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(sobel_combinado, cmap='gray')
plt.title('Sobel Combinado')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 4 – Histograma
# =============================================================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.hist(imagem_cinza.ravel(), bins=256, range=(0, 256), color='black', alpha=0.7)
plt.title('Histograma da Imagem')
plt.xlabel('Intensidade de Pixel')
plt.ylabel('Frequência')
plt.xlim([0, 256])

plt.tight_layout()
plt.show()

# =============================================================================
# FILTRO ADICIONAL – Filtro Gaussiano e Filtro de Média
# =============================================================================

# Filtro Gaussiano - suaviza a imagem reduzindo ruído
imagem_gaussiano = cv2.GaussianBlur(imagem_cinza, (5, 5), 0)

# Filtro de Média - suaviza a imagem calculando a média dos pixels vizinhos
imagem_media = cv2.blur(imagem_cinza, (5, 5))

plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(imagem_gaussiano, cmap='gray')
plt.title('Filtro Gaussiano (5x5)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(imagem_media, cmap='gray')
plt.title('Filtro de Média (5x5)')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# QUESTÕES PARA ANÁLISE
# =============================================================================
"""
1. Compare a imagem original com a versão negativa. Em quais situações esse 
   filtro pode ser útil?
   R: O filtro negativo é útil em imagens médicas (raio-X), para realçar 
   detalhes em imagens muito escuras, e em aplicações artísticas.

2. O que acontece com a informação da imagem após aplicar o filtro de 
   limiarização?
   R: A imagem perde informação de tons intermediários, ficando apenas com 
   dois valores (preto e branco). Detalhes sutis são perdidos, mas facilita 
   a segmentação de objetos.

3. Observe o resultado do filtro Laplaciano. Quais regiões da imagem são 
   destacadas?
   R: O filtro Laplaciano destaca as bordas e regiões de transição brusca 
   de intensidade em todas as direções.

4. Compare os filtros Sobel X e Sobel Y. Qual deles realça melhor as bordas 
   da imagem escolhida?
   R: Sobel X realça bordas verticais e Sobel Y realça bordas horizontais. 
   A escolha depende da orientação predominante das bordas na imagem.

5. Analise o histograma da imagem original. Ele indica uma imagem de alto 
   contraste ou baixo contraste? Justifique.
   R: Se o histograma está espalhado por toda a faixa (0-255), indica alto 
   contraste. Se concentrado em uma região, indica baixo contraste.

6. Escolha outro filtro (ex.: Gaussiano ou Média) e aplique sobre a mesma 
   imagem. Explique o efeito obtido.
   R: O filtro Gaussiano e o filtro de Média suavizam a imagem, reduzindo 
   ruídos e detalhes finos. O Gaussiano preserva melhor as bordas pois usa 
   pesos variáveis baseados na distribuição gaussiana.
"""
