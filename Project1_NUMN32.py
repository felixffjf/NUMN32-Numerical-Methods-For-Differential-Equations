import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import norm
from scipy.integrate import solve_ivp
#%%
#Task 1.1


#Built a slightly different function which can take any number of steps

# Define the RK4 step function
def RK4step(f, told, uold, h, N):
    unew = uold
    tnew = told
    for i in range(N):
        Y1prime = f(tnew, unew)
        Y2prime = f(tnew + h/2, unew + h*Y1prime/2)
        Y3prime = f(tnew + h/2, unew + h*Y2prime/2)
        Y4prime = f(tnew + h, unew + h*Y3prime)
        unew = unew + h * (Y1prime + 2 * Y2prime + 2 * Y3prime + Y4prime) / 6
        tnew = tnew + h
    return tnew, unew

# Parameters
t_initial = 0
y_initial = 1
hvals = np.logspace(-3, 0, 100)  # Step sizes from 0.001 to 1 on a log scale
errors = []
lambda_value = -1.0  # Define lambda as -1 for the test equation y' = lambda * y

# Calculate errors for each step size
for h in hvals:
    t_final, y_approx = RK4step(lambda t, y: lambda_value * y, t_initial, y_initial, h, int(1 / h))
    y_exact = np.exp(lambda_value * t_final)
    errors.append(abs(y_approx - y_exact))

# Plotting
plt.loglog(hvals, errors, marker='o', label="RK4 Global Error")
plt.loglog(hvals, [h**4 for h in hvals], '--', label='$O(h^4)$')
plt.xlabel("Step size (h)")
plt.ylabel("Global Error")
plt.title("Global Error vs Step Size (RK4)")
plt.legend()
plt.grid(True)
plt.show()

#%%
#Task 1.2
#Define RK34step function
def RK34step(f, told, uold, h, N):
    unew = uold
    tnew = told
    for i in range(N):
        Y1prime = f(tnew, unew)
        Y2prime = f(tnew + h/2, unew + h*Y1prime/2)
        Y3prime = f(tnew + h/2, unew + h*Y2prime/2)
        Z3prime = f(tnew + h, unew -h*Y1prime + 2*h*Y2prime)
        Y4prime = f(tnew + h, unew + h*Y3prime)
        unew = unew + h * (Y1prime + 2 * Y2prime + 2 * Y3prime + Y4prime) / 6
        local_error_estimate = norm(h * (2*Y2prime + Z3prime - 2*Y3prime -Y4prime) / 6)
        tnew = tnew + h
    
    return tnew, unew, local_error_estimate

#%%
#Task 1.3 function for new step size

def newstep(tol, err, errold, hold, k):
    hnew = (tol/err)**(2/(3*k))*(tol/errold)**(-1/(3*k))*hold
    return hnew

#%% 
#Task 1.4 combining RK34 and newstep 

def adaptiveRK34(f, t0, tf, y0, tol):
    t = [t0]
    y = [y0]
    h = abs(tf-t0)*tol**(1/4)/(100*(1+norm((f(t0,y0)))))
    errold = tol
    while t[-1] < tf:
        if t[-1] + h > tf: #Forces final value to be tf and makes sure while loop does not continue for ever due to rounding errors.
            h = tf - t[-1]
            
        tnew, ynew, err = RK34step(f, t[-1], y[-1], h, 1)
        
        #If step outside of tolerance, new y and t values are not appended...
        if err <= tol:
            t.append(tnew)
            y.append(ynew)
            errold = err
        
        #Instead h is adjusted to give desired tolerance
        
        h = newstep(tol, err, errold, h, 4)
        
    return np.array(t), np.array(y)




#%% Task 2.1, using RK34 to solve a nonstiff problem

# Creating a function f that describes the derivative of x and y. y is the vector [x, y].
def f(t, y):
    a = 3
    b = 9
    c = 15
    d = 15
    ynew = []
    ynew.append(a * y[0] - b * y[0] * y[1])  # dx/dt
    ynew.append(c * y[0] * y[1] - d * y[1])  # dy/dt
    return np.asarray(ynew)

# Defining function H for later analysis
def H(y):
    a = 3
    b = 9
    c = 15
    d = 15
    return c * y[0] + b * y[1] - d * np.log(y[0]) - a * np.log(y[1])

# Defining variables for the adaptive RK34
t0 = 0   # Start time
tf = 10 # End time
y0 = np.asarray([1, 1]) # Initial conditions: [x(0), y(0)]
tol = 10**(-7)  # Tolerance for adaptive RK34

# Run adaptive RK34 and get results
t, U = adaptiveRK34(f, t0, tf, y0, tol)

# Extracting x and y components from U
x = [U[i][0] for i in range(len(U))]  # Prey population
y = [U[i][1] for i in range(len(U))]  # Predator population

# Calculate normalized Hamiltonian deviation over time
absHlist = [abs(H(U[i]) / H(U[0]) - 1) for i in range(len(U))]
Hlist = [H(U[i]) / H(U[0]) - 1 for i in range(len(U))]


# Plotting predator-prey phase space (x vs y)
plt.figure(figsize=(10, 6))
plt.loglog(x, y, label="Phase Space: Prey vs. Predator")
plt.xlabel("Prey Population (x)")
plt.ylabel("Predator Population (y)")
plt.title("Predator-Prey Phase Space with Initial Conditions " + str(y0[0]) + "," + str(y0[1]))
plt.legend()
plt.grid()
plt.show()

# Plotting prey and predator populations over time
plt.figure(figsize=(10, 6))
plt.semilogy(t, x, label="Prey Population (x)", color="blue")
plt.semilogy(t, y, label="Predator Population (y)", color="orange")
plt.xlabel("Time (t)")
plt.ylabel("Population")
plt.title("Prey and Predator Populations Over Time with Initial Conditions " + str(y0[0]) + "," + str(y0[1]))
plt.legend()
plt.grid()
plt.show()

# Plotting normalized Hamiltonian deviation over time
plt.figure(figsize=(10, 6))
plt.semilogy(t, absHlist, label="Relative Deviation", color="green")
plt.xlabel("Time (t)")
plt.ylabel("Relative Deviation (H/H₀ - 1)")
plt.title("Normalized H Over Time (semilog)")
plt.legend()
plt.grid()
plt.show()

# Plotting normalized Hamiltonian deviation over time
plt.figure(figsize=(10, 6))
plt.plot(t, Hlist, label="Relative Deviation ", color="green")
plt.xlabel("Time (t)")
plt.ylabel("Relative Deviation (H/H₀ - 1)")
plt.title("H Over Time (linear)") 
plt.legend()
plt.grid()
plt.show()


#%%
#Task 3.1
y0 = np.array([2, 0])
mu = 100
f = lambda t, y: np.array([y[1], mu * (1 - y[0]**2) * y[1] - y[0]])



t, y = adaptiveRK34(f, 0, 4*mu, y0, 1e-8)

y1 = y[:, 0]
y2 = y[:, 1]




plt.figure(figsize=(10, 6))  
plt.plot(t, y2, label="$y_2(t)$", color="blue", linewidth=1.5)  
plt.title("Solution $y_2$ as a Function of Time $t$", fontsize=14)
plt.xlabel("Time $t$", fontsize=12)
plt.ylabel("$y_2$", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)  
plt.legend(fontsize=12) 
plt.tight_layout()  
plt.show()


plt.figure(figsize=(10, 6))  
plt.plot(y1, y2, label="Phase Portrait", color="green", linewidth=1.5)  
plt.title("Phase Portrait: $y_2$ as a Function of $y_1$", fontsize=14)
plt.xlabel("$y_1$", fontsize=12)
plt.ylabel("$y_2$", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)  
plt.legend(fontsize=12)  
plt.tight_layout() 
plt.show()

#Task 3.2



y0 = np.array([2, 0])  # Initial condition

# List of mu values
mu = [10, 15, 22, 33, 47, 68, 100, 150, 220, 330, 470, 680, 1000]

N = []  # To store the number of steps for each mu

for mu_value in mu:
    # Redefine the function f for each mu_value
    f = lambda t, y: np.array([y[1], mu_value * (1 - y[0]**2) * y[1] - y[0]])
    
    # Use adaptiveRK34 with time interval dependent on mu_value
    t, y = adaptiveRK34(f, 0, 0.7 * mu_value, y0, 1e-6)
    
    # Append the number of time steps taken
    N.append(len(t))

# Log-log plot of mu vs. number of steps N
plt.figure()
plt.loglog(mu, N, marker='o', label="Steps vs. $\mu$")
plt.title("Scaling of Steps with $\mu$")
plt.xlabel("$\mu$")
plt.ylabel("Number of Steps (N)")
plt.grid(True, which="both", linestyle="--")
plt.legend()
plt.show()

#%%
#Task 3.3
N = []

for mu_value in mu:
    # Define the Van der Pol equation with the current mu_value
    def f(t, y):
        return np.array([y[1], mu_value * (1 - y[0]**2) * y[1] - y[0]])
    
    # Solve the system using the BDF solver
    sol = solve_ivp(
        f,
        [0, 0.7 * mu_value],  # Time interval
        y0,                   # Initial condition
        method='BDF',         # Stiff solver
        rtol=1e-6,            # Tolerance
        atol=1e-6   
    )
    N.append(len(sol.t))  # Record the number of steps

# Log-log plot of mu vs. number of steps N
plt.figure()
plt.loglog(mu, N, marker='o', label="Steps vs. $\mu$")
plt.title("Scaling of Steps with $\mu$ using solve_ivp")
plt.xlabel("$\mu$")
plt.ylabel("Number of Steps (N)")
plt.grid(True, which="both", linestyle="--")
plt.legend()
plt.show()
#%%
#3.3 Continued

f = lambda t, y: np.array([y[1], mu * (1 - y[0]**2) * y[1] - y[0]])
mu = 1e10
sol = solve_ivp(f,
                [0, 0.7*mu],
                y0,
                method='BDF',
                rtol=1e-6,
                atol=1e-6)

print(sol)



















