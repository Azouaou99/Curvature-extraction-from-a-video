import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.signal import savgol_filter

# ============================================================
# 1️⃣ Lecture image
# ============================================================
#img_path = "/home/aouyouce/Bureau/Postdoc_folders/Tests_15-01-2026/Curvatures/Frames/+4.jpg"
img_path = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/Curve/frame00155.jpg"
img = cv2.imread(img_path)
h, w = img.shape[:2]

# ============================================================
# 2️⃣ Point de départ
# ============================================================
# ======================================================
# 🎯 Point de départ
start = (605, 859)

x_curr, y_curr = start
x_prev, y_prev = start

# ============================================================
# 3️⃣ Paramètres suivi
# ============================================================
radius = 80           # distance exacte
threshold = 160       # pixels sombres < threshold
max_steps = 1000

# -------------------
# 4️⃣ Masques pour zones indésirables
mask = np.zeros((h, w), dtype=bool)
mask[863:960,:] = True

# 4️⃣ Masques pour zones indésirables
#mask = np.zeros((h, w), dtype=bool)
mask[830:863, 615:649] = True

# ============================================================
# 5️⃣ Détection vert
# ============================================================
B, G, R = cv2.split(img)
is_green = (G > 100) & (R < 80) & (B < 80)
ignore_mask = mask | is_green

# ============================================================
# 6️⃣ Image niveaux de gris
# ============================================================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ============================================================
# 7️⃣ Offsets cercle
# ============================================================
offsets = [(dx, dy) for dx in range(-radius, radius + 1)
           for dy in range(-radius, radius + 1)
           if radius - 0.5 <= np.hypot(dx, dy) <= radius + 0.5]

# ============================================================
# 8️⃣ Suivi de la courbe
# ============================================================
curve_points = [(x_curr, y_curr)]
visited = {(x_curr, y_curr)}

for _ in range(max_steps):
    candidates = []
    for dx, dy in offsets:
        xn, yn = x_curr + dx, y_curr + dy
        if 0 <= xn < w and 0 <= yn < h:
            if (xn, yn) in visited:
                continue
            if ignore_mask[yn, xn] or gray[yn, xn] >= threshold:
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

print("Nombre de points suivis :", len(curve_points))

# ============================================================
# 9️⃣ Conversion pixel → mètre et recentrage
# ============================================================
pixel_size = 2.026 / 390.86 / 1000  # m / pixel
curve_px = np.array(curve_points, dtype=float)
curve_m = curve_px * pixel_size
curve_m -= curve_m[0]  # départ à (0,0)

# ============================================================
# 🔟 Interpolation + lissage
# ============================================================
dx = np.diff(curve_m[:, 0])
dy = np.diff(curve_m[:, 1])
ds = np.sqrt(dx**2 + dy**2)
s = np.insert(np.cumsum(ds), 0, 0)

s_uniform = np.linspace(0, s[-1], 500)
npts = len(curve_m)
win = min(21, npts if npts % 2 == 1 else npts - 1)
poly = min(3, win - 1)

if win >= 5:
    x_smooth = savgol_filter(curve_m[:, 0], win, poly)
    y_smooth = savgol_filter(curve_m[:, 1], win, poly)
else:
    x_smooth = curve_m[:, 0]
    y_smooth = curve_m[:, 1]

x_interp = np.interp(s_uniform, s, x_smooth)
y_interp = np.interp(s_uniform, s, y_smooth)

# ============================================================
# 1️⃣1️⃣ Ajustement cercle par moindres carrés
# ============================================================
def circle_error(params, x_pts, y_pts):
    xc, yc, R = params
    d = np.sqrt((x_pts - xc)**2 + (y_pts - yc)**2)
    return np.sum((d - R)**2)

# estimation initiale
x_center_guess = 0.0
y_center_guess = 0.0
R_guess = np.mean(np.sqrt((x_interp - x_center_guess)**2 + (y_interp - y_center_guess)**2))
params0 = [x_center_guess, y_center_guess, R_guess]

res = minimize(circle_error, params0, args=(x_interp, y_interp), method='L-BFGS-B')
xc_opt, yc_opt, R_opt = res.x
K_opt = 1 / R_opt
print("Centre optimisé :", xc_opt, yc_opt)
print("Rayon optimisé [m] :", R_opt)
print("Courbure optimisée [1/m] :", K_opt)

# ============================================================
# 1️⃣2️⃣ Reconstruction de l’arc
# ============================================================
angles = np.arctan2(y_interp - yc_opt, x_interp - xc_opt)
x_arc_opt = xc_opt + R_opt * np.cos(angles)
y_arc_opt = yc_opt + R_opt * np.sin(angles)

# recentrage à (0,0)
x_arc_opt -= x_arc_opt[0]
y_arc_opt -= y_arc_opt[0]

# ============================================================
# 1️⃣3️⃣ Affichage
# ============================================================
plt.figure(figsize=(8,6))
plt.plot(x_interp - x_interp[0], y_interp - y_interp[0], 'b', lw=2, label="Courbe mesurée")
plt.plot(x_arc_opt, y_arc_opt, 'r--', lw=2, label="Cercle optimisé")
plt.axis('equal')
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Courbe mesurée vs arc à courbure constante (cercle LS)")
plt.grid()
plt.legend()
plt.show()
