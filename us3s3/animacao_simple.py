"""
Animação 3D Simplificada com Iluminação Phong
Usando matplotlib para renderização 3D
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio
from matplotlib import cm

def create_cube():
    """Cria vértices e faces de um cubo"""
    # 8 vértices
    vertices = np.array([
        [-0.5, -0.5, -0.5],
        [+0.5, -0.5, -0.5],
        [+0.5, +0.5, -0.5],
        [-0.5, +0.5, -0.5],
        [-0.5, -0.5, +0.5],
        [+0.5, -0.5, +0.5],
        [+0.5, +0.5, +0.5],
        [-0.5, +0.5, +0.5],
    ])
    
    # 6 faces (índices dos vértices)
    faces = [
        [0, 1, 2, 3],  # Face traseira
        [4, 5, 6, 7],  # Face frontal
        [0, 1, 5, 4],  # Face inferior
        [2, 3, 7, 6],  # Face superior
        [0, 3, 7, 4],  # Face esquerda
        [1, 2, 6, 5],  # Face direita
    ]
    
    return vertices, faces

def rotation_matrix_y(theta):
    """Matriz de rotação em Y"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

def calculate_phong_lighting(normal, light_dir, view_dir, ks, s):
    """
    Calcula iluminação Phong
    
    Args:
        normal: Vetor normal da face
        light_dir: Direção da luz
        view_dir: Direção do observador
        ks: Coeficiente especular
        s: Expoente especular
    """
    # Normalizar vetores
    N = normal / (np.linalg.norm(normal) + 1e-8)
    L = light_dir / (np.linalg.norm(light_dir) + 1e-8)
    V = view_dir / (np.linalg.norm(view_dir) + 1e-8)
    
    # Componente ambiente
    ka = 0.3
    Ia = 0.2
    
    # Componente difusa (Lambert)
    kd = 0.8
    diff = max(np.dot(N, L), 0.0)
    Id = diff
    
    # Componente especular (Phong)
    R = 2 * np.dot(N, L) * N - L
    spec = max(np.dot(R, V), 0.0) ** s
    Is = ks * spec
    
    # Intensidade total
    intensity = ka * Ia + kd * Id + Is
    return np.clip(intensity, 0, 1)

def render_frame(vertices, faces, theta, ks, s, frame_num, total_frames):
    """Renderiza um frame da animação"""
    # Rotacionar vértices
    rot_matrix = rotation_matrix_y(theta)
    rotated_vertices = vertices @ rot_matrix.T
    
    # Configurar figura
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Configurações da câmera
    eye = np.array([0, 0, 3.0])
    light_pos = np.array([2.0, 2.0, 2.0])
    
    # Cor base do material (azul)
    base_color = np.array([0.2, 0.6, 0.9])
    
    # Calcular cores de cada face
    face_colors = []
    for face_indices in faces:
        # Vértices da face
        face_verts = rotated_vertices[face_indices]
        
        # Calcular normal da face
        v1 = face_verts[1] - face_verts[0]
        v2 = face_verts[2] - face_verts[0]
        normal = np.cross(v1, v2)
        
        # Centro da face
        center = np.mean(face_verts, axis=0)
        
        # Direções
        light_dir = light_pos - center
        view_dir = eye - center
        
        # Calcular iluminação
        intensity = calculate_phong_lighting(normal, light_dir, view_dir, ks, s)
        
        # Aplicar intensidade à cor base
        color = base_color * intensity
        face_colors.append((*color, 0.9))  # Adiciona alpha
    
    # Criar coleção de polígonos
    poly_collection = Poly3DCollection(
        [rotated_vertices[face] for face in faces],
        facecolors=face_colors,
        edgecolors='black',
        linewidths=0.5,
        alpha=0.9
    )
    
    ax.add_collection3d(poly_collection)
    
    # Configurar limites e aparência
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_box_aspect([1,1,1])
    
    # Fundo escuro
    ax.set_facecolor('#0D0D14')
    fig.patch.set_facecolor('#0D0D14')
    
    # Remover eixos
    ax.set_axis_off()
    
    # Título com informações
    title = f'Frame {frame_num+1}/{total_frames} | ks={ks:.2f} | s={s:.1f}'
    ax.text2D(0.5, 0.95, title, transform=ax.transAxes,
              ha='center', color='white', fontsize=12,
              bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
    
    # Converter para imagem
    fig.canvas.draw()
    # Usar buffer RGBA ao invés de RGB
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    image = buf.reshape(h, w, 4)[:, :, :3]  # Remover canal alpha
    
    plt.close(fig)
    return image

def create_animation(n_frames=120, fps=30, output_file='animacao_cubo_phong.gif'):
    """Cria a animação completa"""
    print(f"🎬 Gerando animação com {n_frames} frames a {fps} fps...")
    
    vertices, faces = create_cube()
    frames = []
    
    for i in range(n_frames):
        # Parâmetros de tempo
        t = i / float(n_frames)
        
        # Rotação (uma volta completa)
        theta = 2.0 * np.pi * t
        
        # Variação de material: fosco → brilhante
        ks = 0.1 + 0.9 * t      # 0.1 → 1.0
        s = 8.0 + 64.0 * t      # 8 → 72
        
        # Renderizar frame
        print(f"  Renderizando frame {i+1}/{n_frames} (ks={ks:.2f}, s={s:.1f})...", end='\r')
        frame = render_frame(vertices, faces, theta, ks, s, i, n_frames)
        frames.append(frame)
    
    print(f"\n\n💾 Salvando GIF: {output_file}...")
    imageio.mimsave(output_file, frames, fps=fps, loop=0)
    
    print(f"\n🎉 Animação criada com sucesso!")
    print(f"   📁 Arquivo: {output_file}")
    print(f"   📊 {n_frames} frames @ {fps} fps")
    print(f"   ⏱️  Duração: {n_frames/fps:.1f} segundos")
    print(f"   ✨ Variação: ks (0.1 → 1.0), s (8 → 72)")
    print(f"\n📚 Conceitos implementados:")
    print(f"   ✓ Iluminação Phong (ambiente + difusa + especular)")
    print(f"   ✓ Variação de material ao longo do tempo")
    print(f"   ✓ Rotação 3D em torno do eixo Y")

if __name__ == "__main__":
    create_animation(
        n_frames=120,
        fps=30,
        output_file='animacao_cubo_phong.gif'
    )
