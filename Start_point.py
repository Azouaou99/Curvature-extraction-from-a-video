import cv2
import numpy as np

# Lire l'image (en couleur)
img = cv2.imread(r'/home/aouyouce/Bureau/Postdoc_folders/Tests_Elsa/Curves/First_point.jpg')

# OpenCV lit l'image en BGR, pas en RGB
B = img[:, :, 0]
G = img[:, :, 1]
R = img[:, :, 2]

# Dimensions de l'image
a, b = img.shape[:2]   # a = hauteur (rows), b = largeur (cols)
# Initialisation
k = 0
sum1 = 0  # somme des colonnes (x)
sum2 = 0  # somme des lignes (y)

# Parcours pixel par pixel
for i in range(a):
    for j in range(b):
        if R[i, j] > 100 and G[i, j] < 50 and B[i, j] < 50:
            sum1 += j
            sum2 += i
            k += 1

# Coordonnée moyenne du point rouge
start = (round(sum1 / k), round(sum2 / k))

print("Nombre de pixels rouges détectés :", k)
print("Coordonnée du point de départ (x, y) :", start)
print("*Dimension de l'image :", a,"X",b)


