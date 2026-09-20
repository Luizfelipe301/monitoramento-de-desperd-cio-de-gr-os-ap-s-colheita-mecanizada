import cv2 #opencv
import drive
import cv2.imshow 

drive.mount('drive') #preciso trazer o google drive

imagem = cv2.imread('drive') #colocar caminho da imagem do google drive aqui
imagem.shape #retorna dimensoes da imagem, e canais rbg, aqui são 3, a imagem ainda está colorida
cv2.imshow(imagem)

imagem = cv2.resize(imagem, (800, 600)) #diminuir a imagem pra auxiliar no desempenho do processamento
imagem.shape # aqui é o resultado da imagem diminuida
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY) #imagem cinza
cv2_imgshow(imagem_cinza)
imagem_cinza.shape #aqui eu devo ter o retorno do shape (800, 600) sem numero de canais rgb

detector_grao = cv2.CascadeClassifier('') #veriricar classificador de grao do opencv

