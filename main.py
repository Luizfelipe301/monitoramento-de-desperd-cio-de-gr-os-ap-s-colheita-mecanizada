import cv2
from ultralytics import YOLO

caminho_imagem1 = r"C:\Users\mende\OneDrive\Imagens\iamgens para treinamento - soja\img4.jpg"
modelo = YOLO("yolo26n.pt")
imagem = cv2.imread(caminho_imagem1)

if imagem is None:
    print("Erro: imagem não encontrada. Verifique o caminho.")
else:
    print(imagem.shape)  # dimensões e canais RGB (deve mostrar 3 canais)
    cv2.imshow('Imagem original', imagem)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    imagem = cv2.resize(imagem, (800,600))
    print(imagem.shape)

    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    cv2.imshow('Imagem em cinza', imagem_cinza)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(imagem_cinza.shape)

    # Aplicar threshold para separar grãos do fundo
_, imagem_binaria = cv2.threshold(imagem_cinza, 127, 255, cv2.THRESH_BINARY_INV)

cv2.imshow('Imagem binária', imagem_binaria)
cv2.waitKey(0)
cv2.destroyAllWindows()

    # Encontrar contornos na imagem binária
contornos, _ = cv2.findContours(imagem_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print(f"Número de grãos detectados: {len(contornos)}")

# Desenhar os contornos na imagem original para conferência visual
imagem_contornos = imagem.copy()
cv2.drawContours(imagem_contornos, contornos, -1, (0, 255, 0), 2)

cv2.imshow('Grãos detectados', imagem_contornos)
cv2.waitKey(0)
cv2.destroyAllWindows()