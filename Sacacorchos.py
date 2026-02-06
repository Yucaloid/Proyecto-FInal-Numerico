import numpy as np
import matplotlib.pyplot as plt


alpha = 1.0          
beta  = 0.8          
Umax  = 15.0       
Vmax  = 12*np.pi     

E = 1 + beta**2
F = alpha * beta

def detg(u):   return alpha**2 + (1+beta**2)*u**2     
def G(u):      return u**2 + alpha**2

def geo_ode(_, Y):
    u, v, p, q = Y
    D = detg(u)
    du, dv = p, q
    dp = -u*G(u)/D * q**2          
    dq = -2*u*E/D * p*q            
    return np.array([du, dv, dp, dq])

def euler(y, h): return y + h*geo_ode(0, y)
def rk4(y, h):
    k1 = geo_ode(0, y)
    k2 = geo_ode(0, y + h/2*k1)
    k3 = geo_ode(0, y + h/2*k2)
    k4 = geo_ode(0, y + h*k3)
    return y + h/6*(k1 + 2*k2 + 2*k3 + k4)

def integrate(y0, h, N, method):
    step = rk4 if method == 'rk4' else euler
    Y, traj = y0.copy(), [y0[:2]]
    for _ in range(N):
        Y = step(Y, h)
        u, v = Y[0], Y[1]
        if abs(u) > Umax or abs(v) > Vmax:    
            break
        traj.append([u, v])
    return np.array(traj)

def uv_xyz(tr):
    u, v = tr[:, 0], tr[:, 1]
    x = u * np.cos(v)
    y = u * np.sin(v)
    z = alpha*v + beta*u
    return x, y, z

ci = dict(
    Giro1 = [1.2, 0.0,  0.05, 5.5],
    Giro2 = [1.4, 1.0, -0.06, 5.0],
    Giro3 = [1.6,-1.2,  0.04, 5.8],
)

h_rk4, N_rk4 = 0.001, 18000        
h_eu , N_eu  = 0.0002, 90000         

rk4_tr, eu_tr = {}, {}
for name, vec in ci.items():
    y0 = np.array(vec)
    rk4_tr[name] = integrate(y0, h_rk4, N_rk4, 'rk4')
    eu_tr [name] = integrate(y0, h_eu , N_eu , 'euler')

def plot_dic(dic, title, style):
    fig = plt.figure(figsize=(9, 7))
    ax  = fig.add_subplot(111, projection='3d')

    U = np.linspace(-Umax, Umax, 80)
    V = np.linspace(-Vmax, Vmax, 480)
    U, V = np.meshgrid(U, V)
    X = U * np.cos(V)
    Y = U * np.sin(V)
    Z = alpha * V + beta * U
    ax.plot_surface(X, Y, Z, alpha=.15, color='gray', edgecolor='none')

    colors = ['r', 'b', 'g']
    for (lab, tr), col in zip(dic.items(), colors):
        keep = (np.abs(tr[:, 0]) < Umax) & (np.abs(tr[:, 1]) < Vmax)
        x, y, z = uv_xyz(tr[keep])
        ax.plot(x, y, z, col, lw=2, ls=style, label=lab)
        ax.scatter(*uv_xyz(tr[[0]]),  s=60, c=col, marker='o')   
        ax.scatter(*uv_xyz(tr[[-1]]), s=60, c=col, marker='^')   

    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title(title); ax.legend(); plt.tight_layout(); plt.show()

plot_dic(rk4_tr, 'Geodésicas – sacacorchos (RK-4)', '-')
plot_dic(eu_tr , 'Geodésicas – sacacorchos (Euler)', '--')
