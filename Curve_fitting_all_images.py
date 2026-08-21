import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.optimize import minimize
from scipy.signal import savgol_filter

# ============================================================
# 📁 Dossier images
# ============================================================
folder = "/home/aouyouce/Bureau/Postdoc_folders/Test_Hang/Curve/"
image_files = sorted([
    f for f in os.listdir(folder)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
])


# ======================================================
# 🎯 Point de départ
start = (605, 859)

# ======================================================
# ⚙️ Paramètres
radius = 50           # distance exacte
threshold = 80       # pixels sombres < threshold
max_steps = 1000
pixel_size = 2.026 / 390.86 /1000  # m / pixel
curvatures = []
Radius=[]
measured_curves = []
fitted_curves = []
step = 1  # 1 curve every 50 for readability of the figure
# ============================================================
# 🔁 Boucle sur toutes les images
# ============================================================
for fname in image_files:
    print(f"Traitement : {fname}")
    img = cv2.imread(os.path.join(folder, fname))
    h, w = img.shape[:2]

    x_curr, y_curr = start
    x_prev, y_prev = start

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


    ignore_mask = mask 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    offsets = [(dx, dy) for dx in range(-radius, radius + 1)
               for dy in range(-radius, radius + 1)
               if radius - 0.5 <= np.hypot(dx, dy) <= radius + 0.5]

    curve_points = [(x_curr, y_curr)]
    visited = {(x_curr, y_curr)}

    for _ in range(max_steps):
        candidates = []
        for dx, dy in offsets:
            xn, yn = x_curr + dx, y_curr + dy
            if 0 <= xn < w and 0 <= yn < h:
                if (xn, yn) in visited:
                    continue
                print(type(yn), yn)
                print(type(xn), xn)
                if ignore_mask[yn, xn] or gray[yn, xn] >= threshold:
                    continue
                if np.hypot(xn - x_curr, yn - y_curr) > np.hypot(xn - x_prev, yn - y_prev):
                    continue
                candidates.append((xn, yn, gray[yn, xn]))
        if not candidates:
            break
        xn, yn, _ = min(candidates, key=lambda t: t[2])
        x_prev, y_prev = x_curr, y_curr
        x_curr, y_curr = xn, yn
        curve_points.append((x_curr, y_curr))
        visited.add((x_curr, y_curr))

    if len(curve_points) < 10:
        curvatures.append(np.nan)
        continue

    curve_m = np.array(curve_points, float) * pixel_size
    curve_m -= curve_m[0]

    dx = np.diff(curve_m[:, 0])
    dy = np.diff(curve_m[:, 1])
    s = np.insert(np.cumsum(np.hypot(dx, dy)), 0, 0)
    s_uniform = np.linspace(0, s[-1], 500)

    win = min(21, len(curve_m) if len(curve_m) % 2 else len(curve_m) - 1)
    poly = min(3, win - 1)

    x_s = savgol_filter(curve_m[:, 0], win, poly) if win >= 5 else curve_m[:, 0]
    y_s = savgol_filter(curve_m[:, 1], win, poly) if win >= 5 else curve_m[:, 1]

    x_i = np.interp(s_uniform, s, x_s)
    y_i = np.interp(s_uniform, s, y_s)
    x_i -= x_i[0]
    y_i -= y_i[0]

    measured_curves.append((x_i, y_i))
    R0 = np.mean(np.hypot(x_i, y_i))
    def residuals(p, x, y):
        xc, yc, R = p
        return np.sqrt((x-xc)**2 + (y-yc)**2) - R

    res = least_squares(
        residuals,
        [0, 0, R0],
        args=(x_i, y_i),
        method="trf"
    )
    xc, yc, R_opt = res.x

    # Courbure signée
    dx_t, dy_t = np.gradient(x_i), np.gradient(y_i)
    tangent = np.array([dx_t.mean(), dy_t.mean()])
    normal = np.array([xc - x_i.mean(), yc - y_i.mean()])
    sign = np.sign(tangent[0]*normal[1] - tangent[1]*normal[0]) or 1
    K = sign / R_opt
    curvatures.append(K)
    Radius.append(R_opt)
    # Arc de cercle reconstruit
    ang = np.arctan2(y_i - yc, x_i - xc)
    xf = xc + R_opt * np.cos(ang)
    yf = yc + R_opt * np.sin(ang)
    xf -= xf[0]
    yf -= yf[0]
    fitted_curves.append((xf, yf))

# ============================================================
# 📐 Figure 1 : Courbes mesurées et arcs ajustés (1/10)
# ============================================================
K = np.array(curvatures)
R=np.array(Radius)
K_min_threshold = 1  # minimal curvature threshold to ignore near-flat curves

plt.figure(figsize=(7, 7))


for i in range(0, len(measured_curves), step):
    K_val = curvatures[i]
    if np.isnan(K_val) or abs(K_val) < K_min_threshold:
        continue  # skip near-zero curvature cases

    xm, ym = measured_curves[i]
    xf, yf = fitted_curves[i]

    plt.plot(xm, ym, color='tab:blue', alpha=0.4)
    plt.plot(xf, yf, '--', color='tab:red', alpha=0.4)

plt.axis('equal')
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Measured Curves and Fitted Circular Arcs")

# Color code (legend)
plt.plot([], [], color='tab:blue', label='Measured curves')
plt.plot([], [], '--', color='tab:red', label='Fitted circular arcs')
plt.legend()

plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# ⏱️ Time vector (1 s per image)
# ============================================================
time = np.arange(len(curvatures))  # seconds
K = np.array(curvatures)
d=R*2*1000
print(d) #Diameter in mm 
#print(K)
# ============================================================
# 📈 Figure 2 : Curvature vs Time
# ============================================================
plt.figure(figsize=(8, 4))

plt.plot(time, d, marker='o', linestyle='-', linewidth=1)
plt.xlabel("Time [s]")
plt.ylabel("Diameter [mm]")
plt.title("Diameter Evolution Over Time")

plt.grid(True)
plt.tight_layout()
plt.show()
