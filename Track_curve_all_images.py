import cv2
import numpy as np
import os
from glob import glob
import matplotlib.pyplot as plt
# ======================================================
# 📁 Dossier d’images
folder = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/Curve/"
image_paths = sorted(glob(os.path.join(folder, "*.jpg")))

# ======================================================
# 🎯 Point de départ
start = (605, 859)

# ======================================================
# ⚙️ Paramètres
radius = 50           # distance exacte
threshold = 80       # pixels sombres < threshold
max_steps = 1000
pixel_size = 2.026 / 390.86 /1000  # m / pixel
point_radius = 3
skip = 2
raw_point_radius = 5      # 🔵 points détectés
interp_point_radius = 3   # 🔴 points interpolés

# ======================================================
# 🖼️ Image de fond
img_bg = cv2.imread(image_paths[0])
h, w = img_bg.shape[:2]
img_show = img_bg.copy()

# ======================================================
# 🔷 Interpolation par longueur d’arc (CORRECTE)
def interpolate_curve_arclength(points, step=1.0):
    pts = np.array(points, dtype=float)

    if len(pts) < 5:
        return None, None

    d = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))
    s = np.insert(np.cumsum(d), 0, 0)

    s_new = np.arange(0, s[-1], step)

    x_new = np.interp(s_new, s, pts[:, 0])
    y_new = np.interp(s_new, s, pts[:, 1])

    return x_new, y_new

# ======================================================
# 🔁 Boucle sur les images
for idx in range(0, len(image_paths), skip):

    print(f"Processing frame {idx}")

    img = cv2.imread(image_paths[idx])
    if img is None:
        continue

    x_curr, y_curr = start
    x_prev, y_prev = start

      # -------------------
    # 4️⃣ Masques pour zones indésirables
    mask = np.zeros((h, w), dtype=bool)
    mask[863:960,:] = True

    # 4️⃣ Masques pour zones indésirables
    #mask = np.zeros((h, w), dtype=bool)
    mask[830:863, 615:649] = True
    ignore_mask = mask 

    # -------------------
    # Gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -------------------
    # Offsets cercle
    offsets = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if radius - 0.5 <= np.hypot(dx, dy) <= radius + 0.5:
                offsets.append((dx, dy))

    # -------------------
    # Tracking
    visited = set()
    visited.add((x_curr, y_curr))
    curve_points = [(x_curr, y_curr)]

    for _ in range(max_steps):
        candidates = []

        for dx, dy in offsets:
            xn, yn = x_curr + dx, y_curr + dy
            if 0 <= xn < w and 0 <= yn < h:
                if (xn, yn) in visited:
                    continue
                if ignore_mask[yn, xn]:
                    continue
                if gray[yn, xn] >= threshold:
                    continue

                dist_curr = np.hypot(xn - x_curr, yn - y_curr)
                dist_prev = np.hypot(xn - x_prev, yn - y_prev)
                if dist_curr > dist_prev:
                    continue

                candidates.append((xn, yn, gray[yn, xn]))

        if not candidates:
            break

        xn, yn, _ = min(candidates, key=lambda t: t[2])

        x_prev, y_prev = x_curr, y_curr
        x_curr, y_curr = xn, yn

        curve_points.append((x_curr, y_curr))
        visited.add((x_curr, y_curr))

    # ==================================================
    # 🔵 AFFICHAGE DES POINTS BRUTS
    for (x, y) in curve_points:
        cv2.circle(img_show, (x, y), raw_point_radius, (255, 0, 0), -1)


    # ==================================================
    # 🔴 INTERPOLATION DE CETTE COURBE
    x_i, y_i = interpolate_curve_arclength(curve_points, step=1.0)

    if x_i is None:
        continue

    for x, y in zip(x_i.astype(int), y_i.astype(int)):
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(img_show, (x, y), 1, (0, 0, 255), -1)

# ======================================================
# 🎯 Point de départ
#cv2.circle(img_show, start, 6, (0, 0, 255), -1)

# ======================================================
# Affichage final
#cv2.imshow("Points bruts (bleu) + courbes interpolees (rouge)", img_show)
#cv2.waitKey(0)
#cv2.destroyAllWindows()
# ======================================================
# Affichage final avec matplotlib (sans OpenCV GUI)

# conversion BGR → RGB
img_rgb = cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.axis("off")

# 🎯 Point de départ (rouge)
plt.scatter(start[0], start[1],
            c='red', s=80, label="Point départ")

# (optionnel) points bruts suivis
curve_np = np.array(curve_points)
plt.scatter(curve_np[:, 0], curve_np[:, 1],
            c='blue', s=6, label="Points bruts")

# (optionnel) courbe interpolée si elle existe
if 'curve_fit' in globals():
    # repasser en pixels pour superposition image
    curve_fit_px = curve_fit / scale
    curve_fit_px[0, :] += start[0]
    curve_fit_px[1, :] += start[1]
    plt.plot(curve_fit_px[0, :], curve_fit_px[1, :],
             'r-', linewidth=2, label="Courbe interpolée")

plt.legend()
plt.title("Points bruts (bleu) + courbe interpolée (rouge)")
plt.show()
