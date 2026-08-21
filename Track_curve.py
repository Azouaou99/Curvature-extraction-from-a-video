import cv2
import numpy as np
import matplotlib.pyplot as plt
# -------------------
# 1️⃣ Lecture de l'image
img = cv2.imread("/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/Curve/frame03905.jpg")
h, w = img.shape[:2]

# -------------------
# 2️⃣ Point rouge connu
start = (605, 859)
x_curr, y_curr = start
x_prev, y_prev = start  # pour la condition de distance

# -------------------
# 3️⃣ Paramètres
radius = 5           # distance exacte
threshold = 90       # pixels sombres < threshold
point_radius = 3
max_steps = 1000      # nombre max de pixels à suivre

# -------------------
# 4️⃣ Masques pour zones indésirables
mask = np.zeros((h, w), dtype=bool)
mask[863:960,:] = True

# 4️⃣ Masques pour zones indésirables
#mask = np.zeros((h, w), dtype=bool)
mask[830:863, 615:649] = True

#if w > 1000:
#    mask[:, 1000:] = True
#mask[430:456, 170:301] = True


# -------------------
# 5️⃣ Détection du vert
B, G, R = cv2.split(img)
is_green = (G > 100) & (R < 80) & (B < 80)

# Pixels à ignorer
ignore_mask = mask | is_green

# -------------------
# 6️⃣ Conversion en gris
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -------------------
# 7️⃣ Pré-calcul des offsets pour rayon exact 10
offsets = []
for dx in range(-radius, radius+1):
    for dy in range(-radius, radius+1):
        d = np.hypot(dx, dy)
        if radius - 0.5 <= d <= radius + 0.5:
            offsets.append((dx, dy))

# -------------------
# 8️⃣ Suivi par pas de 10 pixels avec condition distance
curve_points = [(x_curr, y_curr)]
visited = set()
visited.add((x_curr, y_curr))

for step in range(max_steps):
    candidates = []
    for dx, dy in offsets:
        xn, yn = x_curr + dx, y_curr + dy
        if 0 <= xn < w and 0 <= yn < h:
            if (xn, yn) in visited:
                continue
            if ignore_mask[yn, xn] or gray[yn, xn] >= threshold:
                continue
            # condition : plus proche du point courant que du précédent
            dist_curr = np.hypot(xn - x_curr, yn - y_curr)
            dist_prev = np.hypot(xn - x_prev, yn - y_prev)
            if dist_curr > dist_prev:
                continue
            candidates.append((xn, yn, gray[yn, xn]))

    if len(candidates) == 0:
        print(f"Fin du suivi après {len(curve_points)} points")
        break

    # choisir le pixel le plus sombre parmi les candidats
    xn, yn, _ = min(candidates, key=lambda t: t[2])

    x_prev, y_prev = x_curr, y_curr
    x_curr, y_curr = xn, yn
    curve_points.append((x_curr, y_curr))
    visited.add((x_curr, y_curr))

# -------------------
# 9️⃣ Affichage
img_show = img.copy()
img_show = img
img_show[mask] = 255  # zones masquées

# point de départ en rouge
#cv2.circle(img_show, start, 6, (0, 0, 255), -1)

# courbe suivie en bleu
#for (x, y) in curve_points:
#cv2.circle(img_show, (x, y), point_radius, (255, 0, 0), -1)

#cv2.imshow("Suivi a distance 10 pixels avec direction", img_show)
#cv2.waitKey(0)
#cv2.destroyAllWindows()
# -------------------
# Affichage avec matplotlib (sans OpenCV GUI)

# conversion BGR → RGB pour affichage correct
img_rgb = cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.axis("off")

# point de départ (rouge)
plt.scatter(start[0], start[1],
            c='red', s=80, label="Point départ")

# courbe suivie (bleu)
curve_np = np.array(curve_points)
plt.scatter(curve_np[:, 0], curve_np[:, 1],
            c='blue', s=5, label="Courbe suivie")

plt.legend()
plt.title("Suivi à distance fixe")
plt.show()

print("Nombre de points suivis :", len(curve_points))
