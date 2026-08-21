import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import least_squares

# -------------------
#Lecture de l'image
img_path = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/Curve/frame01105.jpg"
img = cv2.imread(img_path)
h, w = img.shape[:2]

# -------------------
#Point de départ
start = (605, 859)
x_curr, y_curr = start
x_prev, y_prev = start

# -------------------
#Paramètres
radius = 5           # distance exacte
threshold = 80       # pixels sombres < threshold
max_steps = 1000
pixel_size = 2.026 / 390.86 /1000  # m / pixel
n_segments = 1          # nombre de segments à approximer

# -------------------
#Masques pour zones indésirables
mask = np.zeros((h, w), dtype=bool)
mask[:, 0:172] = True
if w > 1000:
    mask[:, 1000:] = True
mask[430:456, 170:301] = True

# -------------------
#Détection du vert
B, G, R = cv2.split(img)
is_green = (G > 100) & (R < 80) & (B < 80)
ignore_mask = mask | is_green

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -------------------
#Pré-calcul des offsets
offsets = [(dx, dy) for dx in range(-radius, radius+1)
                     for dy in range(-radius, radius+1)
                     if radius - 0.5 <= np.hypot(dx, dy) <= radius + 0.5]

# -------------------
#Suivi de la courbe
curve_points = [(x_curr, y_curr)]
visited = {(x_curr, y_curr)}

for step in range(max_steps):
    candidates = []
    for dx, dy in offsets:
        xn, yn = x_curr + dx, y_curr + dy
        if 0 <= xn < w and 0 <= yn < h:
            if (xn, yn) in visited:
                continue
            if ignore_mask[yn, xn] or gray[yn, xn] >= threshold:
                continue
            # distance plus courte que le pas précédent
            if np.hypot(xn - x_curr, yn - y_curr) > np.hypot(xn - x_prev, yn - y_prev):
                continue
            candidates.append((xn, yn, gray[yn, xn], np.hypot(xn - x_curr, yn - y_curr)))
    if not candidates:
        print(f"Fin du suivi après {len(curve_points)} points")
        break
    xn, yn, _, _ = min(candidates, key=lambda t: t[3])
    x_prev, y_prev = x_curr, y_curr
    x_curr, y_curr = xn, yn
    curve_points.append((x_curr, y_curr))
    visited.add((x_curr, y_curr))

# -------------------
#Conversion en mètres et interpolation uniforme
curve_array = np.array(curve_points, float) * pixel_size
curve_array -= curve_array[0]  # départ à (0,0)

dx = np.diff(curve_array[:,0])
dy = np.diff(curve_array[:,1])
s = np.insert(np.cumsum(np.hypot(dx, dy)), 0, 0)

s_uniform = np.linspace(0, s[-1], max(200, len(s)*5))
x_s = np.interp(s_uniform, s, curve_array[:,0])
y_s = np.interp(s_uniform, s, curve_array[:,1])

# Lissage savgol
win = min(21, len(x_s)//2*2+1)
x_s = savgol_filter(x_s, win, 3)
y_s = savgol_filter(y_s, win, 3)

# -------------------
#Découpage en segments
segment_indices = np.linspace(0, len(x_s), n_segments+1, dtype=int)

fitted_curves = []
curvatures = []
Radii = []

for i in range(len(segment_indices)-1):
    idx_start = segment_indices[i]
    idx_end = segment_indices[i+1]
    x_i = x_s[idx_start:idx_end]
    y_i = y_s[idx_start:idx_end]

    if len(x_i) < 3:
        continue  # trop peu de points pour ajuster un cercle

    # estimation initiale
    R0 = np.mean(np.hypot(x_i, y_i))

    def residuals(p, x, y):
        xc, yc, R = p
        return np.sqrt((x-xc)**2 + (y-yc)**2) - R

    res = least_squares(residuals, [0,0,R0], args=(x_i, y_i))
    xc, yc, R_opt = res.x

    # courbure signée
    dx_t, dy_t = np.gradient(x_i), np.gradient(y_i)
    tangent = np.array([dx_t.mean(), dy_t.mean()])
    normal = np.array([xc - x_i.mean(), yc - y_i.mean()])
    sign = np.sign(tangent[0]*normal[1] - tangent[1]*normal[0]) or 1
    K = sign / R_opt

    curvatures.append(K)
    Radii.append(R_opt)

    # reconstruction arc (sans décalage, même position que points originaux)
    ang = np.arctan2(y_i - yc, x_i - xc)
    xf = xc + R_opt * np.cos(ang)
    yf = yc + R_opt * np.sin(ang)
    fitted_curves.append((xf, yf))

# -------------------
#Affichage
plt.figure(figsize=(8,6))
plt.plot(x_s, y_s, 'bo-', label='Courbe suivie (lissée)')
for i, (xf, yf) in enumerate(fitted_curves):
    plt.plot(xf, yf, 'r--', label=f'Arc segment {i+1}' if i==0 else None)
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.title("Courbe approximée par arcs de cercle par segment")
plt.show()

# -------------------
#Rayons et courbures
for i, (R, K) in enumerate(zip(Radii, curvatures)):
    print(f"Segment {i+1}: Rayon = {R:.6f} m, Courbure = {K:.6f} 1/m")
