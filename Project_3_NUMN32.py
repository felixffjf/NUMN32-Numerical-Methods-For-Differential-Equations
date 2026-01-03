import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sparse

#%%
N = 100
dx = 1 / (N + 1)

subdiag = np.ones(N - 1)
supdiag = np.ones(N - 1)
diag = -2 * np.ones(N)


Tdx = ((1 / dx) ** 2) * sparse.diags([subdiag, diag, supdiag], [-1, 0, 1])


def eulerstep(Tdx, uold, dt):  
    return uold + dt * Tdx.dot(uold)


def diff_solver(N, M, tend, g_func):
    xx = np.linspace(0, 1, N + 2)  
    dt = tend / M 
    u = g_func(xx)  
    u[0], u[-1] = 0, 0  
    
    
    sol = np.zeros((M + 1, N + 2))  
    sol[0, :] = u
    
    
    for n in range(1, M + 1):
        u_new = eulerstep(Tdx, u[1:-1], dt) 
        u[1:-1] = u_new  
        sol[n, :] = u  
    
    return sol, xx


def g(x):
    return 0.1*np.sin(np.pi * x)
tend = 1  
CFL = 0.5*dx**2
print(f'CFL condition: Δt <= {CFL} => M >= {tend/CFL}')

M = 20403  # CFL conditon obeyed
#M = 20370  # CFL condition violated



solution, xx = diff_solver(N, M, tend, g)
solution = solution.T

tt = np.linspace(0, tend, M + 1)
T, X = np.meshgrid(tt, xx)


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(T, X, solution, cmap="viridis")
ax.set_xlabel("Time (t)")
ax.set_ylabel("Space (x)")
ax.set_zlabel("u(t, x)")
plt.title("Numerical Solution of Diffusion Equation (Explicit Euler)")
plt.show()

#%%
#Task 1.2

N = 100
dx = 1 / (N + 1)

M = 100

subdiag = np.ones(N - 1)
supdiag = np.ones(N - 1)
diag = -2 * np.ones(N)


Tdx = ((1 / dx) ** 2) * sparse.diags([subdiag, diag, supdiag], [-1, 0, 1])

def TRstep(Tdx, uold, dt):
    mu = dt
    I = sparse.eye(Tdx.shape[0])
    A = I-(mu/2)*Tdx
    B = I+(mu/2)*Tdx
    unew = sparse.linalg.spsolve(A, B.dot(uold))
    return unew


def diff_solver(N, M, tend, g_func):
    xx = np.linspace(0, 1, N + 2)  
    dt = tend / M 
    u = g_func(xx)  
    u[0], u[-1] = 0, 0  
    
    
    sol = np.zeros((M + 1, N + 2))  
    sol[0, :] = u
    
    
    for n in range(1, M + 1):
        u_new = TRstep(Tdx, u[1:-1], dt) 
        u[1:-1] = u_new  
        sol[n, :] = u  
    
    return sol, xx


def g(x):
    return 0.1*np.sin(np.pi * x)
tend = 1  






solution, xx = diff_solver(N, M, tend, g)
solution = solution.T

tt = np.linspace(0, tend, M + 1)
T, X = np.meshgrid(tt, xx)


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(T, X, solution, cmap="viridis")
ax.set_xlabel("Time (t)")
ax.set_ylabel("Space (x)")
ax.set_zlabel("u(t, x)")
plt.title("Numerical Solution of Diffusion Equation (Crank-Nicolson)")
plt.show()

#%%
#Task 2.1
def LaxWen(u0, amu, M, N):
    sol = np.zeros((M + 1, N))  
    sol[0, :] = u0  
    
    A = np.zeros((N,N))
    np.fill_diagonal(A, 1 - (amu)**2)
    np.fill_diagonal(A[1:], 0.5 * amu * (1 + amu)) #Sub
    np.fill_diagonal(A[:, 1:], - 0.5 * amu * (1 - amu))
    A[0,-1] = 0.5 * amu * (1 + amu)
    A[-1,0] = - 0.5 * amu * (1 - amu)
   
    
    
    for n in range(M):  
        sol[n + 1, :] = A @ sol[n, :]
         
    return sol


def compute_L2_norm(solution):
    return np.sqrt(np.mean(solution**2, axis=1))

# Initial condition
def g(x):
    return np.exp(-100 * (x - 0.5) ** 2) 

N = 100
dx = 1 / N  
tend = 5
grid = np.linspace(0, 1, N, endpoint=False) 
u0 = g(grid)  

a = 1
amu1 = 1
amu2 = 0.9

dt1 = amu1 * dx / abs(a)
M1 = int(tend / dt1)

dt2 = amu2 * dx / abs(a)
M2 = int(tend / dt2)

solution1 = LaxWen(u0, amu1, M1, N)

solution2 = LaxWen(u0, amu2, M2, N)



time_indices1 = np.array([k for k in range(500)]) 
time_values1 = time_indices1 * dt1  

time_indices2 = np.array([k for k in range(500)])
time_values2 = time_indices2 * dt2



T, X = np.meshgrid(time_values1, grid, indexing='xy') 
solution_selected = solution1[time_indices1, :]  

# First 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(T,X, solution_selected.T, cmap="viridis", edgecolor='none')  
ax.set_xlabel("Time (t)")
ax.set_ylabel("Space (x)")
ax.set_zlabel("u(t, x)")
ax.set_title("3D Solution of Advection Equation at 5 Time Steps (Lax-Wendroff, CFL=1.0)")

plt.show()

# Repeat for the second solution with CFL = 0.9
T, X = np.meshgrid(time_values2, grid, indexing='xy')  
solution_selected = solution2[time_indices2, :] 

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(T,X, solution_selected.T, cmap="viridis", edgecolor='none')  
ax.set_xlabel("Time (t)")
ax.set_ylabel("Space (x)")
ax.set_zlabel("u(t, x)")
ax.set_title("3D Solution of Advection Equation at 5 Time Steps (Lax-Wendroff, CFL=0.9)")

plt.show()

plt.figure()

plt.plot(time_values1, compute_L2_norm(solution1[0:-1]))
plt.plot(time_values2, compute_L2_norm(solution1[0:-1]))
#%%
#Task 3.1

def convdiff(u0, a, d, dt, dx, N):
    Tdx = np.zeros((N,N))
    np.fill_diagonal(Tdx, -2)
    np.fill_diagonal(Tdx[1:], 1)
    np.fill_diagonal(Tdx[:, 1:], 1)
    Tdx[0,-1] = 1
    Tdx[-1,0] = 1

    Tdx = (1/dx**2)*Tdx

    Sdx = np.zeros((N,N))
    np.fill_diagonal(Sdx[1:], -1)
    np.fill_diagonal(Sdx[:, 1:], 1)
    Sdx[0,-1] = -1
    Sdx[-1,0] = 1
    Sdx = 1/(2*dx)*Sdx

    L = d*Tdx- a*Sdx
    I = np.eye(N)

    A = I - (dt/2)*L
    B = I + (dt/2)*L

    sol = np.zeros((M+1, N))
    sol[0, :] = u0
    u = u0
    for n in range(M):
        u = np.linalg.solve(A, np.dot(B, u))
        sol[n+1, :] = u
    return sol
    
def g(x):
    return np.exp(-100 * (x - 0.5) ** 2)

# Parameters
N = 100  # Number of grid points
dx = 1 / N  # Grid spacing
tend = 1  # Total time
grid = np.linspace(0, 1, N, endpoint=False)  # Spatial grid
u0 = g(grid)  # Initial condition
M = 100
dt = tend/M
a = 1
d = 0.1 
    
solution = convdiff(u0, a, d, dt, dx, N)

# Time grid for plotting
time = np.linspace(0, tend, M + 1)
X, T = np.meshgrid(grid, time)

# 3D Plot of the Solution
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(T, X, solution, cmap='viridis')

# Labels and Title
ax.set_xlabel('Space (x)')
ax.set_ylabel('Time (t)')
ax.set_zlabel('u(x, t)')
ax.set_title('Convection-Diffusion Equation Solution')

plt.show()    
    
#%%
#Task 4.1 
def LW(uold, dt, dx, N):
    unew = np.zeros(N)
    for i in range(N):
        if i > N-2:
            unew[i] = uold[i] - dt*uold[i]*(uold[0]-uold[i-1])/(2*dx) + (0.5*dt**2)*(2*uold[i]*((uold[0]-uold[i-1])/(2*dx))**2+(uold[i]**2)*((uold[0]-2*uold[i]+uold[i-1])/dx**2))
        else:
            unew[i] = uold[i] - dt*uold[i]*(uold[i+1]-uold[i-1])/(2*dx) + (0.5*dt**2)*(2*uold[i]*((uold[i+1]-uold[i-1])/(2*dx))**2+(uold[i]**2)*((uold[i+1]-2*uold[i]+uold[i-1])/dx**2))
    return unew

def Borgir(u0, a, d, dt, dx, N, M):
    Tdx = np.zeros((N, N))
    np.fill_diagonal(Tdx, -2)
    np.fill_diagonal(Tdx[1:], 1)
    np.fill_diagonal(Tdx[:, 1:], 1)
    Tdx[0, -1] = 1  
    Tdx[-1, 0] = 1  
    
    Tdx = (1 / dx**2) * Tdx
    I = np.eye(N)
    solution = np.zeros((M, N))
    solution[0, :] = u0.copy()
    u = u0

    for i in range(1, M):
        A = I - d * (dt / 2) * Tdx
        B = LW(u, dt, dx, N) + d * (dt / 2) * (Tdx @ u)
        u_new = np.linalg.solve(A, B)
        solution[i, :] = u_new
        u = u_new

    return solution


N = 300         
a = 1.0         
d = 0.01        
dx = 1 / N    
M = 2000       
dt = 1/M

x = np.linspace(0, 1, N, endpoint=False)
u0 = 5*np.exp(-100 * (x - 0.5) ** 2)


# Solve
solution = Borgir(u0, a, d, dt, dx, N, M)

# Create a 3D surface plot
X, T = np.meshgrid(x, np.arange(0, M * dt, dt))
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, T, solution, cmap='viridis')

# Labels and title
ax.set_title("3D Wave Propagation with Diffusion Using Lax-Wendroff")
ax.set_xlabel("x")
ax.set_ylabel("Time")
ax.set_zlabel("Amplitude")
plt.show()

plt.plot(x, solution[150, :])










