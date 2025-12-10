"""
Atividade Prática: Segmentação de Imagens
Objetivo: Explorar técnicas de segmentação de imagens:
• Detecção de bordas
• Filtros de Sobel e Roberts
• Gradiente
• Segmentação por similaridade
• Watershed
"""

# =============================================================================
# PREPARAÇÃO - Importação das Bibliotecas
# =============================================================================
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

# =============================================================================
# Carregar Imagem
# =============================================================================

# Imagens disponíveis: 14a-d.png, 19a-d.png, 22a-f.png, 28a-d.png, 29e-h.png, 36a-c.png
imagem = cv2.imread('14a.png')
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

print(f"Imagem carregada: {imagem.shape}")

plt.figure(figsize=(10, 4))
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

# =============================================================================
# PARTE 1 – Detecção de Bordas
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 1 - DETECÇÃO DE BORDAS")
print("=" * 60)

# Detector de bordas Canny
bordas_canny = cv2.Canny(imagem_cinza, 50, 150)

# Detector de bordas Laplaciano
laplaciano = cv2.Laplacian(imagem_cinza, cv2.CV_64F)
bordas_laplaciano = np.uint8(np.absolute(laplaciano))

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(bordas_canny, cmap='gray')
plt.title('Bordas - Canny')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(bordas_laplaciano, cmap='gray')
plt.title('Bordas - Laplaciano')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 2 – Filtros de Sobel e Roberts
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 2 - FILTROS DE SOBEL E ROBERTS")
print("=" * 60)

# -----------------------------------------------------------------------------
# Filtro Sobel
# -----------------------------------------------------------------------------

# Sobel UD (Up-Down) - detecta bordas horizontais
sobel_ud = cv2.Sobel(imagem_cinza, cv2.CV_64F, 0, 1, ksize=3)
sobel_ud = np.uint8(np.absolute(sobel_ud))

# Sobel LR (Left-Right) - detecta bordas verticais
sobel_lr = cv2.Sobel(imagem_cinza, cv2.CV_64F, 1, 0, ksize=3)
sobel_lr = np.uint8(np.absolute(sobel_lr))

# Soma dos dois resultados
sobel_soma = cv2.addWeighted(sobel_ud, 0.5, sobel_lr, 0.5, 0)

# Magnitude combinada
sobel_magnitude = np.sqrt(sobel_ud.astype(float)**2 + sobel_lr.astype(float)**2)
sobel_magnitude = np.uint8(np.clip(sobel_magnitude, 0, 255))

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(sobel_ud, cmap='gray')
plt.title('Sobel UD (Bordas Horizontais)')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(sobel_lr, cmap='gray')
plt.title('Sobel LR (Bordas Verticais)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(sobel_soma, cmap='gray')
plt.title('Sobel Soma (UD + LR)')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(sobel_magnitude, cmap='gray')
plt.title('Sobel Magnitude')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Filtro Roberts
# -----------------------------------------------------------------------------

# Kernels de Roberts
kernel_roberts_x = np.array([[1, 0], [0, -1]], dtype=np.float64)
kernel_roberts_y = np.array([[0, 1], [-1, 0]], dtype=np.float64)

# Aplicar filtro Roberts
roberts_x = cv2.filter2D(imagem_cinza.astype(np.float64), -1, kernel_roberts_x)
roberts_y = cv2.filter2D(imagem_cinza.astype(np.float64), -1, kernel_roberts_y)

# Magnitude Roberts
roberts_magnitude = np.sqrt(roberts_x**2 + roberts_y**2)
roberts_magnitude = np.uint8(np.clip(roberts_magnitude, 0, 255))

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(np.abs(roberts_x), cmap='gray')
plt.title('Roberts X')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(np.abs(roberts_y), cmap='gray')
plt.title('Roberts Y')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(roberts_magnitude, cmap='gray')
plt.title('Roberts Magnitude')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 3 – Gradiente
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 3 - GRADIENTE")
print("=" * 60)

# Gradiente morfológico
kernel = np.ones((3, 3), np.uint8)
gradiente_morfologico = cv2.morphologyEx(imagem_cinza, cv2.MORPH_GRADIENT, kernel)

# Gradiente usando Sobel (magnitude)
grad_x = cv2.Sobel(imagem_cinza, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(imagem_cinza, cv2.CV_64F, 0, 1, ksize=3)
gradiente_sobel = np.sqrt(grad_x**2 + grad_y**2)
gradiente_sobel = np.uint8(np.clip(gradiente_sobel, 0, 255))

# Direção do gradiente
direcao_gradiente = np.arctan2(grad_y, grad_x) * 180 / np.pi

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(imagem_cinza, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(gradiente_morfologico, cmap='gray')
plt.title('Gradiente Morfológico')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(gradiente_sobel, cmap='gray')
plt.title('Gradiente (Magnitude Sobel)')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(direcao_gradiente, cmap='hsv')
plt.title('Direção do Gradiente')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 4 – Segmentação por Similaridade (Threshold e Crescimento de Regiões)
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 4 - SEGMENTAÇÃO POR SIMILARIDADE")
print("=" * 60)

# -----------------------------------------------------------------------------
# Threshold (Limiarização)
# -----------------------------------------------------------------------------

# Carregar imagem para threshold (usar 19a.png se disponível)
try:
    imagem_threshold = cv2.imread('19a.png', cv2.IMREAD_GRAYSCALE)
    if imagem_threshold is None:
        imagem_threshold = imagem_cinza
except:
    imagem_threshold = imagem_cinza

# Diferentes valores de limiar
limiares = [100, 127, 150, 170, 200]

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(imagem_threshold, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

for i, limiar in enumerate(limiares):
    _, img_limiar = cv2.threshold(imagem_threshold, limiar, 255, cv2.THRESH_BINARY)
    plt.subplot(2, 3, i + 2)
    plt.imshow(img_limiar, cmap='gray')
    plt.title(f'Threshold = {limiar}')
    plt.axis('off')

plt.tight_layout()
plt.show()

# Threshold automático (Otsu)
_, threshold_otsu = cv2.threshold(imagem_threshold, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Threshold adaptativo
threshold_adaptativo = cv2.adaptiveThreshold(
    imagem_threshold, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(imagem_threshold, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(threshold_otsu, cmap='gray')
plt.title('Threshold Otsu (Automático)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(threshold_adaptativo, cmap='gray')
plt.title('Threshold Adaptativo')
plt.axis('off')

plt.tight_layout()
plt.show()

# Histograma da imagem
plt.figure(figsize=(10, 4))
plt.hist(imagem_threshold.ravel(), bins=256, range=(0, 256), color='black', alpha=0.7)
plt.title('Histograma - Ajuda na escolha do limiar')
plt.xlabel('Intensidade')
plt.ylabel('Frequência')
plt.axvline(x=170, color='r', linestyle='--', label='Limiar 170')
plt.legend()
plt.show()

# -----------------------------------------------------------------------------
# Crescimento de Regiões
# -----------------------------------------------------------------------------

def crescimento_regioes(imagem, semente, similaridade):
    """
    Implementa o algoritmo de crescimento de regiões.
    
    Args:
        imagem: Imagem em escala de cinza
        semente: Tupla (y, x) com a posição inicial
        similaridade: Diferença máxima permitida para incluir um pixel
    
    Returns:
        Máscara binária da região segmentada
    """
    altura, largura = imagem.shape
    mascara = np.zeros((altura, largura), dtype=np.uint8)
    
    # Fila de pixels a processar
    fila = [semente]
    valor_semente = float(imagem[semente[0], semente[1]])
    
    # Direções: 4-conectividade
    direcoes = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    while fila:
        y, x = fila.pop(0)
        
        if mascara[y, x] == 255:
            continue
            
        valor_pixel = float(imagem[y, x])
        
        if abs(valor_pixel - valor_semente) <= similaridade:
            mascara[y, x] = 255
            
            # Adicionar vizinhos à fila
            for dy, dx in direcoes:
                ny, nx = y + dy, x + dx
                if 0 <= ny < altura and 0 <= nx < largura:
                    if mascara[ny, nx] == 0:
                        fila.append((ny, nx))
    
    return mascara

# Carregar imagem para crescimento de regiões
try:
    imagem_regioes = cv2.imread('22a.png', cv2.IMREAD_GRAYSCALE)
    if imagem_regioes is None:
        imagem_regioes = imagem_cinza
except:
    imagem_regioes = imagem_cinza

# Definir semente (centro da imagem)
altura, largura = imagem_regioes.shape
semente = (altura // 2, largura // 2)

# Testar diferentes valores de similaridade
valores_s = [5, 15, 30, 50, 100]

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(imagem_regioes, cmap='gray')
plt.plot(semente[1], semente[0], 'ro', markersize=10)
plt.title(f'Original (Semente: {semente})')
plt.axis('off')

for i, s in enumerate(valores_s):
    mascara = crescimento_regioes(imagem_regioes, semente, s)
    plt.subplot(2, 3, i + 2)
    plt.imshow(mascara, cmap='gray')
    plt.title(f'Similaridade s = {s}')
    plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 5 – Watershed
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 5 - WATERSHED")
print("=" * 60)

# Carregar imagem para watershed
try:
    imagem_watershed = cv2.imread('36a.png')
    if imagem_watershed is None:
        imagem_watershed = imagem.copy()
except:
    imagem_watershed = imagem.copy()

imagem_watershed_rgb = cv2.cvtColor(imagem_watershed, cv2.COLOR_BGR2RGB)
imagem_watershed_cinza = cv2.cvtColor(imagem_watershed, cv2.COLOR_BGR2GRAY)

# Passo 1: Calcular o gradiente
gradiente = cv2.morphologyEx(imagem_watershed_cinza, cv2.MORPH_GRADIENT, kernel)

# Passo 2: Threshold para encontrar regiões de primeiro plano (sure foreground)
_, thresh = cv2.threshold(imagem_watershed_cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Passo 3: Operações morfológicas para remover ruído
kernel_morph = np.ones((3, 3), np.uint8)
abertura = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_morph, iterations=2)

# Passo 4: Encontrar área de fundo (sure background)
sure_bg = cv2.dilate(abertura, kernel_morph, iterations=3)

# Passo 5: Encontrar área de primeiro plano (sure foreground)
dist_transform = cv2.distanceTransform(abertura, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
sure_fg = np.uint8(sure_fg)

# Passo 6: Encontrar região desconhecida
regiao_desconhecida = cv2.subtract(sure_bg, sure_fg)

# Passo 7: Rotular marcadores
_, marcadores = cv2.connectedComponents(sure_fg)
marcadores = marcadores + 1
marcadores[regiao_desconhecida == 255] = 0

# Passo 8: Aplicar watershed
marcadores_watershed = cv2.watershed(imagem_watershed, marcadores)

# Marcar bordas encontradas
imagem_resultado = imagem_watershed_rgb.copy()
imagem_resultado[marcadores_watershed == -1] = [255, 0, 0]  # Bordas em vermelho

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(imagem_watershed_rgb)
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(gradiente, cmap='gray')
plt.title('Gradiente')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(thresh, cmap='gray')
plt.title('Threshold (Otsu)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(dist_transform, cmap='jet')
plt.title('Transformada de Distância')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(marcadores, cmap='nipy_spectral')
plt.title('Marcadores')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(imagem_resultado)
plt.title('Resultado Watershed')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# QUESTÕES E RESPOSTAS
# =============================================================================

print("\n" + "=" * 60)
print("QUESTÕES REFLEXIVAS")
print("=" * 60)

respostas = """
BASEADAS NO SLIDE 14 (SOBEL UD/LR):

1. Compare os resultados dos filtros Sobel UD e LR. Qual direção de borda cada 
   um destaca?
   R: Sobel UD (Up-Down) detecta bordas HORIZONTAIS (transições verticais).
   Sobel LR (Left-Right) detecta bordas VERTICAIS (transições horizontais).
   Cada filtro é sensível a bordas perpendiculares à sua direção de aplicação.

2. O que muda quando somamos os dois resultados?
   R: A soma combina as detecções de bordas em ambas as direções, resultando
   em uma imagem que mostra TODAS as bordas da imagem, independente da
   orientação. A magnitude combinada fornece uma detecção mais completa.

BASEADAS NO SLIDE 19 (SIMILARIDADE – THRESHOLD):

3. Por que o limiar de 170 segmenta bem a imagem sintética mas falha na imagem 
   real?
   R: Imagens sintéticas têm valores de intensidade bem definidos e separados,
   facilitando a escolha de um limiar fixo. Imagens reais têm variações de
   iluminação, ruído e gradientes suaves que tornam a limiarização simples
   inadequada.

4. Como o histograma pode ajudar na escolha automática do limiar?
   R: O histograma mostra a distribuição de intensidades. Um bom limiar
   geralmente está no "vale" entre dois picos (bimodal). Métodos como Otsu
   encontram automaticamente esse ponto de separação ótimo.

BASEADAS NO SLIDE 22 (CRESCIMENTO DE REGIÕES):

5. Explique o impacto da variação do parâmetro s (similaridade).
   R: O parâmetro s define a tolerância para incluir pixels na região:
   - s pequeno: critério rigoroso, regiões menores e mais homogêneas
   - s grande: critério relaxado, regiões maiores e mais heterogêneas

6. O que acontece quando s é muito pequeno? E quando é muito grande?
   R: s muito pequeno: a região cresce pouco, podendo não capturar todo o
   objeto de interesse (sub-segmentação).
   s muito grande: a região pode "vazar" para áreas vizinhas de intensidade
   diferente (super-segmentação), unindo objetos distintos.

QUESTÕES DE SIMILARIDADE:

7. Em quais situações a segmentação por similaridade é mais adequada que a 
   detecção de bordas?
   R: - Quando os objetos têm intensidade uniforme bem definida
      - Quando as bordas são fracas ou descontínuas
      - Quando há interesse em regiões internas, não apenas contornos
      - Em imagens médicas com regiões homogêneas (órgãos, tumores)

8. Quais problemas podem ocorrer em imagens reais?
   R: - Variação de iluminação dificulta a escolha do limiar
      - Ruído causa segmentação irregular
      - Sombras são confundidas com objetos
      - Objetos com textura complexa são mal segmentados
      - Bordas suaves causam "vazamento" no crescimento de regiões

QUESTÕES DE WATERSHED (SLIDE 28 – ANALOGIA DA INUNDAÇÃO):

9. Explique a analogia da inundação no watershed.
   R: Imagine a imagem como um relevo topográfico onde a intensidade representa
   altitude. A "água" começa a subir de pontos mínimos (marcadores), inundando
   os "vales". Quando águas de diferentes fontes se encontram, construímos
   "barreiras" (bordas de segmentação) para separar as "bacias hidrográficas".

10. Por que é necessário construir barreiras entre regiões?
    R: As barreiras impedem que regiões de diferentes objetos se misturem
    durante a "inundação". Sem elas, toda a imagem seria uma única região.
    As barreiras definem os limites entre os objetos segmentados.

QUESTÕES DE WATERSHED (SLIDE 36 – APLICAÇÃO PRÁTICA):

11. Compare a imagem original, o gradiente e o resultado do watershed.
    R: - Original: mostra os objetos com suas intensidades e texturas
       - Gradiente: destaca as bordas (transições), "relevo" para watershed
       - Resultado: mostra os objetos separados por linhas de segmentação,
         cada região identificada como um objeto distinto

12. Qual a importância dos marcadores na segmentação por watershed?
    R: Os marcadores definem os pontos de início da "inundação" e evitam
    super-segmentação. Sem marcadores adequados, cada mínimo local geraria
    uma região separada, fragmentando objetos em muitas partes. Marcadores
    bem posicionados garantem uma segmentação coerente com os objetos reais.
"""

print(respostas)
