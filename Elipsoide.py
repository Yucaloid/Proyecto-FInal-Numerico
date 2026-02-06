import numpy as np
import matplotlib.pyplot as plt

A, B, C = 2.0, 1.5, 1.0      #  radios del elipsoide

# se calculan loscoeficientes y sus derivadas de la primeraforma fundamental
def coef(u, v):
    su, cu = np.sin(u), np.cos(u)
    sv, cv = np.sin(v), np.cos(v)
    E = A**2*cu**2*cv**2 + B**2*cu**2*sv**2 + C**2*su**2
    F = (B**2-A**2)*su*cu*sv*cv
    G = su**2*(A**2*sv**2 + B**2*cv**2)

    Eu = 2*cu*su*(C**2-(A**2*cv**2+B**2*sv**2))
    Ev = 2*cu**2*sv*cv*(B**2-A**2)
    Fu = (B**2-A**2)*(cu**2-su**2)*sv*cv
    Fv = (B**2-A**2)*su*cu*(cv**2-sv**2)
    Gu = 2*su*cu*(A**2*sv**2+B**2*cv**2)
    Gv = 2*su**2*sv*cv*(A**2-B**2)
    return (E, F, G), (Eu, Ev, Fu, Fv, Gu, Gv)

# calculamos los simbolos de christoffel
def christoffel(u, v):
    (E, F, G), d = coef(u, v)
    Eu, Ev, Fu, Fv, Gu, Gv = d
    g    = np.array([[E, F], [F, G]])
    ginv = np.linalg.inv(g)

    dten = np.zeros((2, 2, 2))
    dten[0, 0, 0], dten[1, 0, 0] = Eu, Ev
    dten[0, 0, 1] = dten[0, 1, 0] = Fu
    dten[1, 0, 1] = dten[1, 1, 0] = Fv
    dten[0, 1, 1], dten[1, 1, 1] = Gu, Gv

    Γ = np.zeros((2, 2, 2))
    for k in range(2):
        for i in range(2):
            for j in range(2):
                Γ[k, i, j] = 0.5*sum(
                    ginv[k, l]*(dten[i, l, j] + dten[j, l, i] - dten[l, i, j])
                    for l in range(2)
                )
    return Γ

# construimos el sistema de ecauciones diferenciales
def geo_ode(_, Y):
    u, v, p, q = Y
    Γ = christoffel(u, v)
    du, dv = p, q
    dp = -(Γ[0,0,0]*p**2 + 2*Γ[0,0,1]*p*q + Γ[0,1,1]*q**2)
    dq = -(Γ[1,0,0]*p**2 + 2*Γ[1,0,1]*p*q + Γ[1,1,1]*q**2)
    return np.array([du, dv, dp, dq])

# metodos numericos
def euler_step(f, y, h):       return y + h*f(0, y)
def rk4_step(f, y, h):
    k1 = f(0, y)
    k2 = f(0, y + h/2*k1)
    k3 = f(0, y + h/2*k2)
    k4 = f(0, y + h*k3)
    return y + h/6*(k1 + 2*k2 + 2*k3 + k4)

def integrar(y0, h, N, metodo):
    step = rk4_step if metodo == 'rk4' else euler_step
    Y, traj = y0.copy(), [y0[:2]]
    for _ in range(N):
        Y = step(geo_ode, Y, h)
        traj.append(Y[:2])
    return np.array(traj)

def uv_xyz(tr):
    u, v = tr[:,0], tr[:,1]
    x = A*np.sin(u)*np.cos(v)
    y = B*np.sin(u)*np.sin(v)
    z = C*np.cos(u)
    return x, y, z

# condiciones iniciales 
ci = {
    "Ecuador": [np.pi/2,  0.00, 0.00, 1.00],
    "Norte"  : [np.pi/3,  0.40, 0.00, 1.00],
    "Sur"    : [2*np.pi/3,1.00, 0.00, 1.00],
}

h_rk4, N_rk4 = 0.002, 2000
h_eu , N_eu  = 0.0004, 10000          

rk4_tray, eu_tray = {}, {}
for name, y0 in ci.items():
    y0 = np.array(y0)
    rk4_tray[name] = integrar(y0, h_rk4, N_rk4, 'rk4')
    eu_tray[name]  = integrar(y0, h_eu , N_eu , 'euler')


def plot_set(tr_dict, titulo, linestyle):
    fig = plt.figure(figsize=(8,6))
    ax  = fig.add_subplot(111, projection='3d')
    U,V = np.meshgrid(np.linspace(0,np.pi,70), np.linspace(0,2*np.pi,70))
    ax.plot_surface(A*np.sin(U)*np.cos(V),
                    B*np.sin(U)*np.sin(V),
                    C*np.cos(U),
                    color='lightgray',alpha=.28,edgecolor='none')
    colors = ['r','b','g']
    for (name,tr), col in zip(tr_dict.items(), colors):
        ax.plot(*uv_xyz(tr), col, lw=2, ls=linestyle, label=name)
    ax.set_box_aspect([A,B,C])
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title(titulo)
    ax.legend(); plt.tight_layout(); plt.show()


plot_set(rk4_tray, 'Geodésicas - RK-4', linestyle='-')
plot_set(eu_tray , 'Geodésicas - Euler', linestyle='--')
