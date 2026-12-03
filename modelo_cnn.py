# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: CNN (RED NEURONAL CONVOLUCIONAL)
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import EJECUTAR_CNN

class RedCNN(nn.Module):
    """Arquitectura de Red Neuronal Convolucional para MNIST."""
    
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

def configurar_dispositivo():
    """
    Configura el dispositivo (CPU o GPU).
    
    Returns:
        Dispositivo de PyTorch
    """
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))
    return dispositivo

def cargar_datos_mnist():
    """
    Carga y prepara el dataset MNIST.
    
    Returns:
        cargador_entrenamiento, cargador_prueba, dataset_prueba
    """
    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    entrenamiento = datasets.MNIST(
        "datos/MNIST",
        train=True,
        download=True,
        transform=transformacion
    )
    
    prueba = datasets.MNIST(
        "datos/MNIST",
        train=False,
        download=True,
        transform=transformacion
    )
    
    cargador_entrenamiento = DataLoader(
        entrenamiento,
        batch_size=128,
        shuffle=True
    )
    
    cargador_prueba = DataLoader(
        prueba,
        batch_size=256,
        shuffle=False
    )
    
    return cargador_entrenamiento, cargador_prueba, prueba

def entrenar_cnn(modelo, cargador_entrenamiento, dispositivo, epocas=5):
    """
    Entrena la CNN.
    
    Args:
        modelo: Modelo CNN
        cargador_entrenamiento: DataLoader de entrenamiento
        dispositivo: Dispositivo de PyTorch
        epocas: Número de épocas
        
    Returns:
        Modelo entrenado
    """
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)
    
    for epoca in range(epocas):
        modelo.train()
        perdida_total = 0
        
        for imagenes, etiquetas in cargador_entrenamiento:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            
            optimizador.zero_grad()
            salidas = modelo(imagenes)
            error = perdida(salidas, etiquetas)
            error.backward()
            optimizador.step()
            
            perdida_total += error.item()
        
        print(
            f"Epoca {epoca + 1}: "
            f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}"
        )
    
    return modelo

def evaluar_cnn(modelo, cargador_prueba, dispositivo):
    """
    Evalúa la CNN.
    
    Args:
        modelo: Modelo entrenado
        cargador_prueba: DataLoader de prueba
        dispositivo: Dispositivo de PyTorch
        
    Returns:
        Accuracy del modelo
    """
    modelo.eval()
    correctos = 0
    total = 0
    
    with torch.no_grad():
        for imagenes, etiquetas in cargador_prueba:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            
            salidas = modelo(imagenes)
            predicciones = salidas.argmax(dim=1)
            
            correctos += (predicciones == etiquetas).sum().item()
            total += etiquetas.size(0)
    
    accuracy = correctos / total
    print("\nACCURACY CNN:", round(accuracy * 100, 2), "%")
    
    return accuracy

def predecir_individual(modelo, dataset_prueba, dispositivo, ruta="resultados/prediccion_cnn.png"):
    """
    Realiza una predicción individual y guarda la imagen.
    
    Args:
        modelo: Modelo entrenado
        dataset_prueba: Dataset de prueba
        dispositivo: Dispositivo de PyTorch
        ruta: Ruta para guardar la imagen
    """
    imagen, etiqueta_real = dataset_prueba[0]
    
    with torch.no_grad():
        entrada = imagen.unsqueeze(0).to(dispositivo)
        salida = modelo(entrada)
        prediccion = salida.argmax(dim=1).item()
    
    print("\nPREDICCION CNN")
    print("Numero real:", etiqueta_real)
    print("Numero reconocido:", prediccion)
    
    plt.figure(figsize=(5, 5))
    plt.imshow(
        imagen.squeeze().numpy() * 0.3081 + 0.1307,
        cmap="gray"
    )
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")
    plt.axis("off")
    plt.savefig(ruta)
    plt.close()
    print(f"Predicción visual guardada en: {ruta}")

def guardar_modelo_cnn(modelo, ruta="modelos/cnn_logistica.pth"):
    """
    Guarda los pesos del modelo CNN.
    
    Args:
        modelo: Modelo entrenado
        ruta: Ruta para guardar los pesos
    """
    torch.save(modelo.state_dict(), ruta)
    print(f"Modelo CNN guardado en: {ruta}")

def ejecutar_cnn():
    """
    Ejecuta el proceso completo de CNN.
    
    Returns:
        Modelo CNN entrenado
    """
    if not EJECUTAR_CNN:
        print("\nCNN desactivada. Saltando Actividad 4.")
        return None
    
    print("\n" + "=" * 65)
    print("ACTIVIDAD 4: CNN")
    print("=" * 65)
    
    dispositivo = configurar_dispositivo()
    cargador_entrenamiento, cargador_prueba, dataset_prueba = cargar_datos_mnist()
    
    modelo = RedCNN().to(dispositivo)
    modelo = entrenar_cnn(modelo, cargador_entrenamiento, dispositivo, epocas=5)
    
    evaluar_cnn(modelo, cargador_prueba, dispositivo)
    predecir_individual(modelo, dataset_prueba, dispositivo)
    guardar_modelo_cnn(modelo)
    
    return modelo
