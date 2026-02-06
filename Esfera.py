import numpy as np, matplotlib.pyplot as plt
import pandas as pd


R = 1.0   #radio de nuestra esfera

# calculamos los simbolos de christoffel en este sistema usamos los que estan en el documento ya que al ser
# sencillos no necesitamos calcularlos de manera numerica
def Gamma(u):
    cot = np.cos(u)/np.sin(u)
    G = np.zeros((2,2,2))
    G[0,1,1] = -np.sin(u)*np.cos(u)
    G[1,0,1] = G[1,1,0] = cot
    return G

# construimos el sistema de ecuaciones diferenciales
def geo_ode(_, Y):
    u,v,p,q = Y
    Γ = Gamma(u)
    du,dv = p,q
    dp = -Γ[0,1,1]*q**2
    dq = -2*Γ[1,0,1]*p*q
    return np.array([du,dv,dp,dq])

# metodos numericos utilizados
def euler_step(f,y,h): return y + h*f(0,y)
def rk4_step(f,y,h):
    k1=f(0,y); k2=f(0,y+h/2*k1); k3=f(0,y+h/2*k2); k4=f(0,y+h*k3)
    return y + h/6*(k1+2*k2+2*k3+k4)

def integrar(y0,h,N,met):
    step = rk4_step if met=='rk4' else euler_step
    Y, traj = y0.copy(), [y0[:2]]
    for _ in range(N):
        Y = step(geo_ode,Y,h); traj.append(Y[:2])
    return np.array(traj)

# calculamos la solucion exacta para comparar
def exact_path(y0, t_total, N):
    u0,v0,p0,q0 = y0
    r0 = np.array([np.sin(u0)*np.cos(v0),
                   np.sin(u0)*np.sin(v0),
                   np.cos(u0)])
    ru = np.array([ np.cos(u0)*np.cos(v0),
                    np.cos(u0)*np.sin(v0),
                   -np.sin(u0)])
    rv = np.array([-np.sin(u0)*np.sin(v0),
                    np.sin(u0)*np.cos(v0),
                    0.0])
    v0 = p0*ru + q0*rv
    speed = np.linalg.norm(v0)
    n = np.cross(r0, v0)
    n /= np.linalg.norm(n)

    s = np.linspace(0, speed*t_total, N+1)
    r = (r0[np.newaxis,:]*np.cos(s)[:,None] +
         np.cross(n, r0)[np.newaxis,:]*np.sin(s)[:,None])

    z = r[:,2]
    u = np.arccos(z)
    v = np.arctan2(r[:,1], r[:,0]) % (2*np.pi)

    return np.column_stack([u, v])


# pasamos de corrdenadas esfericas a coordenadas cartesianas para poder graficar correctamente en python
def uv_xyz(tr):
    u,v = tr[:,0], tr[:,1]
    return (np.sin(u)*np.cos(v),
            np.sin(u)*np.sin(v),
            np.cos(u))

# condiciones iniciales 
ci = {
    "Ecuador": [np.pi/2,0.0, 0.0,1.0],
    "Norte"  : [np.pi/3,0.3, 0.0,1.0],
    "Sur"    : [2*np.pi/3,1.0,0.0,1.0]
}

# parámetros
h_rk4,N_rk4 = 0.002, 2000
h_eu ,N_eu  = 0.0004,10000
t_total = h_rk4*N_rk4            

rk4_tr, eu_tr, ex_tr = {}, {}, {}
for name, y0 in ci.items():
    y0 = np.array(y0)
    rk4_tr[name] = integrar(y0,h_rk4,N_rk4,'rk4')
    eu_tr [name] = integrar(y0,h_eu ,N_eu ,'euler')
    ex_tr [name] = exact_path(y0,t_total,N_rk4)


def plot_dict(dic,title,ls):
    fig=plt.figure(figsize=(6,5)); ax=fig.add_subplot(111,projection='3d')
    # esfera
    U,V=np.meshgrid(np.linspace(0,np.pi,50),np.linspace(0,2*np.pi,50))
    ax.plot_surface(np.sin(U)*np.cos(V), np.sin(U)*np.sin(V), np.cos(U),
                    alpha=.25,color='lightgray',edgecolor='none')
    cols=['r','b','g']
    for (lab,tr),c in zip(dic.items(),cols):
        if isinstance(tr,tuple): x,y,z = tr       # exacto
        else:                    x,y,z = uv_xyz(tr)
        ax.plot(x,y,z,c,ls=ls,lw=2,label=lab)
    ax.set_box_aspect([1,1,1])
    ax.set_title(title); ax.legend()
    plt.tight_layout(); plt.show()

plot_dict(rk4_tr,'RK-4','-')
plot_dict(eu_tr ,'Euler','--')
plot_dict(ex_tr ,'Solución exacta',':')

# Calculamos el error de nuestro metodo
h_vals = [0.1, 0.05, 0.01, 0.005, 0.001]
errores = []
y0_test = np.array([np.pi/2, 0.0, 0.0, 1.0])
t_total = 1.0

for h in h_vals:
    N = int(t_total / h)
    exact = exact_path(y0_test, t_total, N)
    rk4 = integrar(y0_test, h, N, 'rk4')
    eul = integrar(y0_test, h, N, 'euler')
    err_rk4 = np.linalg.norm(rk4[-1] - exact[-1])
    err_eul = np.linalg.norm(eul[-1] - exact[-1])
    errores.append([h, err_eul, err_rk4])

tabla = pd.DataFrame(errores, columns=["Paso h", "Error Euler", "Error RK4"])
print(tabla)