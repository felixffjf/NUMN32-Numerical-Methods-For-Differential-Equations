import numpy as np
import scipy.sparse as sparse
import matplotlib.pyplot as plt
from scipy.linalg import eigh
#%%
L = np.pi
N = 499

delta_x = L/(N+1)
grid = np.arange(delta_x, L, delta_x)

def f(x):
    return -np.cos(x)

fvec = f(grid)




def twopBVP(fvec, alpha, beta, L, N, add_boundary):
    T = (1/(delta_x**2))*sparse.diags([-2*np.ones(N), np.ones(N-1), np.ones(N-1)],
                                      [0, -1, 1])
    
    fvec[0] = fvec[0] - alpha/(delta_x**2)
    fvec[-1] = fvec[-1] - beta/(delta_x**2)
    y = sparse.linalg.spsolve(T, fvec)
    if add_boundary:
        y = np.insert(y, 0, alpha)
        y = np.append(y, beta)
    return y






# Solve the problem for various resolutions
Ns = [100, 200, 400, 799, 1600, 3200]  # Different grid sizes
L = np.pi  # Domain length
alpha = 1  # Boundary value at x=0
beta = -1  # Boundary value at x=L

errors = []  # To store the maximum error for each resolution
grid_spacings = []  # To store the grid spacings (delta_x)

for N in Ns:
    delta_x = L / (N + 1)  # Grid spacing
    grid = np.arange(delta_x, L, delta_x)  # Interior grid points
    fvec = f(grid)  # Evaluate f(x) at interior points
    y = twopBVP(fvec, alpha, beta, L, N, add_boundary=True)  # Solve the BVP

    x = np.arange(delta_x, L, delta_x)
    x = np.append(x, np.pi)
    x = np.insert(x,0,0)
    # Compute the error
    exact_solution = np.cos(x)
    error = np.abs(exact_solution - y)
    max_error = np.max(error)  # Maximum error
    errors.append(max_error)
    grid_spacings.append(delta_x)

# Plot the error on a log-log scale
plt.figure(figsize=(8, 6))
plt.loglog(grid_spacings, errors, '-o', label="Error")
plt.loglog(grid_spacings, [errors[0] * (h / grid_spacings[0])**2 for h in grid_spacings],
           '--', label="O(h^2)")
plt.xlabel("Grid Spacing (delta_x)")
plt.ylabel("Max Error")
plt.title("Error Convergence for 2pBVP Solver Approximating cos(x)")
plt.legend()
plt.grid(True, which="both", linestyle="--")
plt.show()


#%%

L = 10
N = 999
delta_x = L/(N+1)
E = 1.9e+11
grid = np.arange(delta_x, L, delta_x)

def I(x):
    return (3-2*(np.cos(np.pi*x/L))**12)/1000
Ivector = I(grid)


q = np.full(N, -5e+4)

M = twopBVP(q, 0, 0, L, N, add_boundary=False)

ubis = M/(E*Ivector)

u = twopBVP(ubis, 0, 0, L, N, add_boundary=True)

grid = np.insert(grid, 0, 0)
grid = np.append(grid, L)

u_mm = u * 1e3

plt.figure(figsize=(12, 6))
plt.plot(grid, u_mm, label="Deflection (mm)", color="blue", linewidth=2)
plt.title("Beam Deflection for Varying Moment of Inertia", fontsize=16)
plt.xlabel("Position along the beam (m)", fontsize=14)
plt.ylabel("Deflection (mm)", fontsize=14)
plt.grid(True, linestyle="--", linewidth=0.5)
plt.legend(fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()

print(f'The deflection of the beam at the midpoint is {u_mm[501]} mm.')

#%%

def fbis_solver(N):
    delta_x = 1/N #Approach 1
    diag = -2*np.ones(N)
 #   diag[0] = 1
    subdiag = np.ones(N-1)
    subdiag[-1] = 2
    supdiag = np.ones(N-1)
#    subdiag[0] = 0
    
    T = (1/(delta_x**2))*sparse.diags([diag, subdiag, supdiag],
                                    [0, -1, 1])
    T = T.todense()
    #eigvals, eigenvecs = sparse.linalg.eigs(T, k=3, which='SM')
    eigvals, eigenvecs = np.linalg.eig(T)
    idx = np.argsort(abs(eigvals))
    eigvals=eigvals[idx]
    eigenvecs = eigenvecs[:,idx]
    
    return eigvals, eigenvecs
    
    




errors = []


indices = np.array([10,20,50,100,200,500])

for n in indices:
    eigvals, eigenvecs = fbis_solver(n)
    #np.flip(eigvals)
    errors.append(abs(eigvals[0]+(np.pi/2)**2))
    print(eigvals[0])


plt.loglog(indices, errors, 'o', label = 'Error')

#plt.loglog(indices,
#           [errors[0] * (idx / indices[0])**(2) for idx in indices],
#           '--', label="$O(h^2)$ Reference")
plt.title("Error Convergence of Eigenvalue Solver", fontsize=16)
plt.xlabel("Eigenvalue Index (k)", fontsize=14)
plt.ylabel("Error", fontsize=14)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend(fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()



eigenvals, eigenvecs = fbis_solver(500)
x = np.linspace(0, 1, 500)  


plt.plot(x, np.real(eigenvecs[:, 2]), label='Eigenmode 3')
plt.plot(x, np.real(eigenvecs[:, 1]), label='Eigenmode 2')
plt.plot(x, np.real(eigenvecs[:, 0]), label='Eigenmode 1')
print(f'The three first eigenvalues to eight digits {eigenvals[0]},{eigenvals[1]},{eigenvals[2]}')




plt.title("First Three Eigenmodes with Boundary Conditions", fontsize=16)
plt.xlabel("Position along the domain (x)", fontsize=14)
plt.ylabel("Eigenfunction Value", fontsize=14)
plt.grid(True, linestyle="--", linewidth=0.5)
plt.legend(fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()



#%%

def SE_solver(N, V_func, k):
    delta_x = 1 / (1+N) # Grid spacing
    x = np.linspace(delta_x, 1-delta_x, N)  # Discretize the domain
    
   
    diag = -2*np.ones(N)

    subdiag = np.ones(N-1)
    
    supdiag = np.ones(N-1)
    
    
    # Construct the tridiagonal matrix
    T = (1 / delta_x**2) * sparse.diags([diag, subdiag, supdiag], 
                                        [0, -1, 1], format='csr')
    
    print(len(V_func(x)))
    V_vals = sparse.diags([V_func(x)], [0])
    A = V_vals + T
    # Solve for the smallest k eigenvalues and eigenvectors
    eigvals, eigenvecs = sparse.linalg.eigsh(A, k=k, which='SM')
        
    eigenvecs_normalized = []
    for i in range(k):
        eigenvec = np.real(eigenvecs[:, i])  # Extract the real part of the i-th eigenvector
        norm = np.sqrt(np.sum((eigenvec**2) * delta_x))  # Compute the L2 norm with weighting by delta_x
        eigenvecs_normalized.append(eigenvec / norm)  # Normalize
    
    #Return eigenenergy
    return -np.real(eigvals), np.vstack(eigenvecs_normalized).T, x




def plot_eigenfunction(x, eigenvalues, eigenvectors, eigen_index):
    plt.figure(figsize=(8, 6))

    # Use the full x array for plotting, assuming eigenvectors matches x
    plt.plot(x, eigenvectors[:, eigen_index] + eigenvalues[eigen_index], 
             label=f"ψ_{eigen_index+1}(x) + E_{eigen_index+1}")
    plt.title(f"Wave Function ψ_{eigen_index+1}(x)")
    plt.xlabel("x")
    plt.ylabel("ψ(x) + E")
    plt.legend()
    plt.show()


def plot_probability_density(x, eigenvalues, eigenvectors, eigen_index):
    plt.figure(figsize=(8, 6))

    # Use the full x array for plotting
    plt.plot(x, eigenvectors[:, eigen_index]**2 , 
             label=f"|ψ_{eigen_index+1}(x)|² ")
    plt.title(f"Probability Density |ψ_{eigen_index+1}(x)|²")
    plt.xlabel("x")
    plt.ylabel("|ψ(x)|²")
    plt.legend()
    plt.show()

k=4
N=100
# Define potential functions
def zero_potential(x):
    return np.zeros_like(x)

def triangular_potential(x):
    return 700 * (0.5 - np.abs(x - 0.5))

def sine_squared_potential(x):
    return 800 * np.sin(np.pi * x)**2

def custom_potential(x):
    return 500 * (np.sin(3 * np.pi * x)**2)

# Solve and plot for the test cases

eigenvalues, eigenvectors, x = SE_solver(N, sine_squared_potential, k)
# Adjust the eigen_index to select a specific eigenfunction
eigen_index = 1  # Index of the eigenfunction to plot
plot_eigenfunction(x, eigenvalues, eigenvectors, eigen_index)
plot_probability_density(x, eigenvalues, eigenvectors, eigen_index)




