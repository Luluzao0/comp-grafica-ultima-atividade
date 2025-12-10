"""
Atividade Prática: Filtros no Domínio da Frequência
Objetivo: Explorar a Transformada de Fourier e filtros no domínio da frequência
em imagens digitais, aplicando conceitos vistos em aula.
"""

# =============================================================================
# PREPARAÇÃO - Importação das Bibliotecas
# =============================================================================
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# PARTE 1 – Transformada Discreta de Fourier (DFT)
# =============================================================================

# Carregar imagem em escala de cinza
# Imagens disponíveis: 17-1.png, 17-2.png, 17-3.png, 19-1.png, 19-2.png, etc.
imagem = cv2.imread('17-1.png', cv2.IMREAD_GRAYSCALE)

print(f"Imagem carregada: {imagem.shape}")

# Aplicar a Transformada Discreta de Fourier (DFT)
dft = np.fft.fft2(imagem)

# Calcular o espectro de magnitude (sem deslocamento)
magnitude_sem_shift = np.abs(dft)
magnitude_sem_shift_log = np.log1p(magnitude_sem_shift)  # log para melhor visualização

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(magnitude_sem_shift_log, cmap='gray')
plt.title('Espectro de Magnitude (sem shift)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(np.angle(dft), cmap='gray')
plt.title('Espectro de Fase')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 2 – Deslocamento do Centro da DFT
# =============================================================================

# Deslocar o componente de frequência zero para o centro
dft_shift = np.fft.fftshift(dft)

# Calcular o espectro de magnitude (com deslocamento)
magnitude_com_shift = np.abs(dft_shift)
magnitude_com_shift_log = np.log1p(magnitude_com_shift)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(magnitude_sem_shift_log, cmap='gray')
plt.title('Espectro SEM Deslocamento')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(magnitude_com_shift_log, cmap='gray')
plt.title('Espectro COM Deslocamento (centralizado)')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 3 – Filtros no Domínio da Frequência
# =============================================================================

# Função auxiliar para criar máscaras de filtro
def criar_mascara_passa_baixa(shape, raio):
    """Cria uma máscara circular passa-baixa"""
    rows, cols = shape
    centro_y, centro_x = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mascara = np.sqrt((x - centro_x)**2 + (y - centro_y)**2) <= raio
    return mascara.astype(float)

def criar_mascara_passa_alta(shape, raio):
    """Cria uma máscara circular passa-alta"""
    return 1 - criar_mascara_passa_baixa(shape, raio)

def criar_mascara_gaussiana_passa_baixa(shape, sigma):
    """Cria uma máscara gaussiana passa-baixa"""
    rows, cols = shape
    centro_y, centro_x = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    distancia = (x - centro_x)**2 + (y - centro_y)**2
    mascara = np.exp(-distancia / (2 * sigma**2))
    return mascara

def criar_mascara_gaussiana_passa_alta(shape, sigma):
    """Cria uma máscara gaussiana passa-alta"""
    return 1 - criar_mascara_gaussiana_passa_baixa(shape, sigma)

# -----------------------------------------------------------------------------
# Filtro Passa-Alta (detecta bordas - similar ao Laplaciano)
# -----------------------------------------------------------------------------

print("\n" + "=" * 60)
print("FILTRO PASSA-ALTA")
print("=" * 60)

# Aplicar DFT e centralizar
dft = np.fft.fft2(imagem)
dft_shift = np.fft.fftshift(dft)

# Criar máscara passa-alta
raio_passa_alta = 30
mascara_passa_alta = criar_mascara_passa_alta(imagem.shape, raio_passa_alta)

# Aplicar o filtro
dft_filtrado = dft_shift * mascara_passa_alta

# Transformada inversa
dft_inversa = np.fft.ifftshift(dft_filtrado)
imagem_passa_alta = np.abs(np.fft.ifft2(dft_inversa))

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(mascara_passa_alta, cmap='gray')
plt.title(f'Máscara Passa-Alta (r={raio_passa_alta})')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(np.log1p(np.abs(dft_filtrado)), cmap='gray')
plt.title('Espectro Filtrado')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(imagem_passa_alta, cmap='gray')
plt.title('Resultado Passa-Alta')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Filtro Passa-Baixa (suavização - Gaussiano)
# -----------------------------------------------------------------------------

print("\n" + "=" * 60)
print("FILTRO PASSA-BAIXA (GAUSSIANO)")
print("=" * 60)

# Criar máscara gaussiana passa-baixa
sigma = 30
mascara_gaussiana = criar_mascara_gaussiana_passa_baixa(imagem.shape, sigma)

# Aplicar o filtro
dft_shift = np.fft.fftshift(np.fft.fft2(imagem))
dft_filtrado_gauss = dft_shift * mascara_gaussiana

# Transformada inversa
imagem_passa_baixa = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_filtrado_gauss)))

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(mascara_gaussiana, cmap='gray')
plt.title(f'Máscara Gaussiana (σ={sigma})')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(np.log1p(np.abs(dft_filtrado_gauss)), cmap='gray')
plt.title('Espectro Filtrado')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(imagem_passa_baixa, cmap='gray')
plt.title('Resultado Passa-Baixa (Suavizado)')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Comparação: Filtro de Média vs Filtro Gaussiano
# -----------------------------------------------------------------------------

print("\n" + "=" * 60)
print("COMPARAÇÃO: MÉDIA vs GAUSSIANO")
print("=" * 60)

# Filtro de média no domínio espacial (para comparação)
imagem_media = cv2.blur(imagem, (15, 15))
imagem_gaussiano_espacial = cv2.GaussianBlur(imagem, (15, 15), 0)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(imagem_media, cmap='gray')
plt.title('Filtro de Média (15x15)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(imagem_gaussiano_espacial, cmap='gray')
plt.title('Filtro Gaussiano (15x15)')
plt.axis('off')

plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# Filtros de Sobel no domínio da frequência
# -----------------------------------------------------------------------------

print("\n" + "=" * 60)
print("FILTROS DE SOBEL (PASSA-ALTA)")
print("=" * 60)

# Aplicar Sobel no domínio espacial
sobel_x = cv2.Sobel(imagem, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(imagem, cv2.CV_64F, 0, 1, ksize=3)
sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

# Mostrar o espectro do resultado Sobel
dft_sobel = np.fft.fftshift(np.fft.fft2(sobel_magnitude))

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(imagem, cmap='gray')
plt.title('Imagem Original')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(np.abs(sobel_x), cmap='gray')
plt.title('Sobel X')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(np.abs(sobel_y), cmap='gray')
plt.title('Sobel Y')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(sobel_magnitude, cmap='gray')
plt.title('Magnitude Sobel')
plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# PARTE 4 – Compressão com DCT (Discrete Cosine Transform)
# =============================================================================

print("\n" + "=" * 60)
print("COMPRESSÃO COM DCT")
print("=" * 60)

# Ajustar imagem para dimensões pares (DCT requer dimensões pares)
rows, cols = imagem.shape
if rows % 2 != 0:
    imagem_dct = imagem[:-1, :]
else:
    imagem_dct = imagem
if cols % 2 != 0:
    imagem_dct = imagem_dct[:, :-1]

# Aplicar DCT (Transformada Discreta do Cosseno)
imagem_float = np.float32(imagem_dct)
dct = cv2.dct(imagem_float)

# Visualizar os coeficientes DCT
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(imagem_dct, cmap='gray')
plt.title('Imagem Original (ajustada)')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.log1p(np.abs(dct)), cmap='gray')
plt.title('Coeficientes DCT (log)')
plt.axis('off')

plt.tight_layout()
plt.show()

# Compressão: zerar coeficientes de alta frequência
def comprimir_dct(dct_coefs, percentual_manter):
    """
    Comprime a imagem zerando coeficientes de alta frequência.
    percentual_manter: 0.1 = 10% dos coeficientes, 0.5 = 50%, etc.
    """
    rows, cols = dct_coefs.shape
    mascara = np.zeros((rows, cols))
    
    # Manter apenas os coeficientes no canto superior esquerdo (baixa frequência)
    limite_y = int(rows * percentual_manter)
    limite_x = int(cols * percentual_manter)
    mascara[:limite_y, :limite_x] = 1
    
    return dct_coefs * mascara

# Testar diferentes níveis de compressão
niveis_compressao = [0.5, 0.25, 0.1, 0.05]

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(imagem_dct, cmap='gray')
plt.title('Original (100%)')
plt.axis('off')

for i, nivel in enumerate(niveis_compressao):
    dct_comprimido = comprimir_dct(dct, nivel)
    imagem_reconstruida = cv2.idct(dct_comprimido)
    
    plt.subplot(2, 3, i + 2)
    plt.imshow(imagem_reconstruida, cmap='gray')
    plt.title(f'Compressão: {int(nivel*100)}% coefs')
    plt.axis('off')

plt.tight_layout()
plt.show()

# =============================================================================
# QUESTÕES E RESPOSTAS
# =============================================================================

print("\n" + "=" * 60)
print("QUESTÕES E RESPOSTAS")
print("=" * 60)

respostas = """
1. Compare o espectro de Fourier com e sem deslocamento. Qual facilita mais a 
   interpretação?
   R: O espectro COM deslocamento (centralizado) facilita mais a interpretação,
   pois coloca as baixas frequências no centro e as altas nas bordas, 
   permitindo visualizar melhor a distribuição de energia da imagem.

2. O que acontece com a imagem ao aplicar o filtro passa-alta? Quais regiões 
   são destacadas?
   R: O filtro passa-alta remove as baixas frequências (áreas uniformes) e
   mantém as altas frequências, destacando BORDAS e DETALHES da imagem.
   Regiões com transições bruscas de intensidade são realçadas.

3. Compare os resultados do filtro de média e do filtro gaussiano. Qual 
   suaviza mais a imagem?
   R: Ambos suavizam a imagem, mas o filtro de média tende a criar mais
   artefatos (efeito "blocky"). O filtro gaussiano suaviza de forma mais
   natural, preservando melhor as bordas. Com mesmo tamanho de kernel,
   o filtro de média suaviza mais uniformemente.

4. Explique por que os filtros de Sobel são considerados passa-alta.
   R: Os filtros de Sobel são passa-alta porque detectam mudanças rápidas
   de intensidade (bordas), que correspondem a altas frequências. Eles
   atenuam áreas uniformes (baixas frequências) e realçam transições.

5. Na compressão com DCT, o que ocorre ao zerar coeficientes de alta 
   frequência?
   R: Ao zerar coeficientes de alta frequência, perde-se detalhes finos e
   bordas nítidas da imagem. A imagem fica mais suavizada/borrada, mas
   mantém a estrutura geral. Quanto mais coeficientes zerados, maior a
   compressão mas menor a qualidade.

6. Em quais aplicações práticas (além de compressão) o domínio da frequência 
   pode ser útil?
   R: - Remoção de ruído periódico (padrões repetitivos)
      - Análise de texturas
      - Reconhecimento de padrões
      - Restauração de imagens
      - Detecção de bordas
      - Marca d'água digital
      - Análise de movimento em vídeos
      - Processamento de sinais médicos (ECG, EEG)
"""

print(respostas)
