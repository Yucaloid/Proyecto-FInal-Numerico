import numpy as np
import matplotlib.pyplot as plt


def EFG(u,v):
    diff = u**2 - v**2
    E = 1 + 9*diff**2
    F = -18*u*v*diff             
    G = 1 + 36*u**2*v**2
    return E,F,G

def partials_EFG(u,v):
    diff = u**2 - v**2
    Eu = 36*u*diff
    Ev = -36*v*diff
    Fu = -18*v*(3*u**2 - v**2)
    Fv = -18*u*(u**2 - 3*v**2)
    Gu = 72*u*v**2
    Gv = 72*v*u**2
    return Eu,Ev,Fu,Fv,Gu,Gv


def christoffel(u,v):
    E,F,G = EFG(u,v)
    Eu,Ev,Fu,Fv,Gu,Gv = partials_EFG(u,v)

    g    = np.array([[E,F],[F,G]])
    ginv = np.linalg.inv(g)

    d = np.zeros((2,2,2))          
    d[0,0,0], d[1,0,0] = Eu, Ev
    d[0,0,1] = d[0,1,0] = Fu
    d[1,0,1] = d[1,1,0] = Fv
    d[0,1,1], d[1,1,1] = Gu, Gv

    Γ = np.zeros((2,2,2))
    for k in range(2):
        for i in range(2):
            for j in range(2):
                Γ[k,i,j] = 0.5*sum(
                    ginv[k,l]*(d[i,l,j] + d[j,l,i] - d[l,i,j])
                    for l in range(2)
                )
    return Γ                   

def geo_ode(_,Y):
    u,v,p,q = Y
    Γ = christoffel(u,v)
    du,dv = p,q
    dp = -(Γ[0,0,0]*p**2 + 2*Γ[0,0,1]*p*q + Γ[0,1,1]*q**2)
    dq = -(Γ[1,0,0]*p**2 + 2*Γ[1,0,1]*p*q + Γ[1,1,1]*q**2)
    return np.array([du,dv,dp,dq])

def euler_step(f,y,h): return y + h*f(0,y)
def rk4_step(f,y,h):
    k1=f(0,y); k2=f(0,y+h/2*k1); k3=f(0,y+h/2*k2); k4=f(0,y+h*k3)
    return y + h/6*(k1+2*k2+2*k3+k4)

def integrar(y0, h, N, met, Umax=2.0):
    step = rk4_step if met=='rk4' else euler_step
    Y, traj = y0.copy(), [y0[:2]]
    for _ in range(N):
        Y = step(geo_ode, Y, h)
        u,v = Y[:2]
        if abs(u) > Umax or abs(v) > Umax:
            break                         #  ⟵  corte duro
        traj.append([u,v])
    return np.array(traj)

def uv_xyz(tr):
    u,v = tr[:,0], tr[:,1]
    x = u
    y = v
    z = u**3 - 3*u*v**2
    return x,y,z

ci = {
    "Centro":  [ 0.0 , 0.0 , 1.0 , 0.2 ],
    "Diagonal":[ 0.5 , 0.5 , 0.8 ,-0.3 ],
    "Lejos"  : [-0.8 , 0.6 , 0.6 , 0.7 ],
}

# pasos
h_rk4,N_rk4 = 0.002, 2500
h_eu ,N_eu  = 0.0004,12500     

rk4_tr, eu_tr = {}, {}
for name,y0 in ci.items():
    y0 = np.array(y0)
    rk4_tr[name] = integrar(y0,h_rk4,N_rk4,'rk4')
    eu_tr [name] = integrar(y0,h_eu ,N_eu ,'euler')



def plot_set(dic, title, ls):
    xs,ys,zs = [],[],[]
    for tr in dic.values():
        x,y,z = uv_xyz(tr)
        xs.extend(x); ys.extend(y); zs.extend(z)
    pad = 0.2*max(max(xs)-min(xs), max(ys)-min(ys))   # acolchado 20 %
    xmin,xmax = min(xs)-pad, max(xs)+pad
    ymin,ymax = min(ys)-pad, max(ys)+pad
    zmin,zmax = min(zs)-pad, max(zs)+pad

    fig = plt.figure(figsize=(8,6))
    ax  = fig.add_subplot(111, projection='3d')

    U, V = np.meshgrid(np.linspace(xmin,xmax,90),
                       np.linspace(ymin,ymax,90))
    X = U
    Y = V
    Z = U**3 - 3*U*V**2
    ax.plot_surface(X, Y, Z, alpha=.15, color='gray', edgecolor='none')

    cols=['r','b','g']
    for (lab,tr),c in zip(dic.items(),cols):
        ax.plot(*uv_xyz(tr), c, ls=ls, lw=2, label=lab)

    ax.set_xlim(xmin,xmax); ax.set_ylim(ymin,ymax); ax.set_zlim(zmin,zmax)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title(title); ax.legend(); plt.tight_layout(); plt.show()

plot_set(rk4_tr,'Geodésicas sobre la silla de mono - RK-4','-')
plot_set(eu_tr ,'Geodésicas sobre la silla de mono - Euler','--')
