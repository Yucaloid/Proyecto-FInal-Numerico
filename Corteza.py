import numpy as np
import matplotlib.pyplot as plt

# simulamos una superficie parecida a la corteza cerebral
def cortex_surface(u, v):
    x = u
    y = v
    z = 0.4 * np.sin(2*u) * np.cos(3*v)
    return x, y, z

def partial_derivatives(u, v, h=1e-5):
    x, y, z = cortex_surface(u, v)
    xu = (np.array(cortex_surface(u + h, v)) - np.array(cortex_surface(u - h, v))) / (2*h)
    xv = (np.array(cortex_surface(u, v + h)) - np.array(cortex_surface(u, v - h))) / (2*h)
    xuu = (np.array(cortex_surface(u + h, v)) - 2*np.array([x,y,z]) + np.array(cortex_surface(u - h, v))) / (h**2)
    xuv = (np.array(cortex_surface(u + h, v + h)) - np.array(cortex_surface(u + h, v - h)) - 
           np.array(cortex_surface(u - h, v + h)) + np.array(cortex_surface(u - h, v - h))) / (4*h**2)
    xvv = (np.array(cortex_surface(u, v + h)) - 2*np.array([x,y,z]) + np.array(cortex_surface(u, v - h))) / (h**2)
    return xu, xv, xuu, xuv, xvv

def christoffel_symbols(u, v):
    xu, xv, xuu, xuv, xvv = partial_derivatives(u, v)
    E = np.dot(xu, xu)
    F = np.dot(xu, xv)
    G = np.dot(xv, xv)
    g = np.array([[E, F], [F, G]])
    g_inv = np.linalg.inv(g)

    Γ = np.zeros((2, 2, 2))
    for i, d1 in enumerate([xuu, xuv]):
        for j, d2 in enumerate([xuu, xvv]):
            for k in range(2):
                Γ[k, i, j] = 0.5 * sum(g_inv[k, l] * 
                    (np.dot(d1, [xu, xv][l]) + np.dot(d2, [xu, xv][l]) - np.dot([xuu, xvv][l], [xu, xv][k]))
                    for l in range(2))
    return Γ

def geo_system(_, Y):
    u, v, p, q = Y
    Γ = christoffel_symbols(u, v)
    du = p
    dv = q
    dp = -(Γ[0,0,0]*p**2 + 2*Γ[0,0,1]*p*q + Γ[0,1,1]*q**2)
    dq = -(Γ[1,0,0]*p**2 + 2*Γ[1,0,1]*p*q + Γ[1,1,1]*q**2)
    return np.array([du, dv, dp, dq])

def rk4_step(f, y, h):
    k1 = f(0, y)
    k2 = f(0, y + h/2 * k1)
    k3 = f(0, y + h/2 * k2)
    k4 = f(0, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

def integrate(y0, h=0.01, N=500):
    traj = [y0[:2]]
    Y = y0.copy()
    for _ in range(N):
        Y = rk4_step(geo_system, Y, h)
        traj.append(Y[:2])
    return np.array(traj)

def uv_to_xyz(traj):
    return np.array([cortex_surface(u, v) for u, v in traj]).T

initial_conditions = [
    [0.5, 1.0, 0.5, -0.5],
    [1.0, 0.5, -0.5, 1.0],
    [1.5, 1.5, -1.0, -0.2],
    [2.0, 0.8, -0.5, 1.0],
]

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

U, V = np.meshgrid(np.linspace(0, 2*np.pi, 80), np.linspace(0, 2*np.pi, 80))
X, Y, Z = cortex_surface(U, V)
ax.plot_surface(X, Y, Z, alpha=0.3, color='gray', edgecolor='none')

colors = ['g', 'b', 'm', 'c']
for i, y0 in enumerate(initial_conditions):
    traj = integrate(np.array(y0))
    x, y, z = uv_to_xyz(traj)
    ax.plot(x, y, z, color=colors[i], label=f'Geo {i+1}')

ax.set_title("Geodésicas sobre superficie tipo corteza cerebral")
ax.legend()
plt.tight_layout()
plt.show()