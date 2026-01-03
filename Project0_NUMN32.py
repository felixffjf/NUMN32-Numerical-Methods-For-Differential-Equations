from scipy.linalg import expm, norm
import numpy as np
import matplotlib.pyplot as plt

def eulerint(A, y0, t0, tf, N):
    h = (tf - t0) / N
    yn = [np.array(y0)]  # Initial condition as a NumPy array
    errorn = [0]  # Start with zero error for initial condition

    # Time grid from t0 to tf with step size h
    tgrid = np.arange(t0, tf + h, h)

    # Iterate and calculate Euler steps
    for i in range(int(N)):
        yn_next = yn[-1] + h * A.dot(yn[-1])  # Euler step: y_{n+1} = y_n + h*A*y_n
        yn.append(yn_next)
        # Calculate relative error at each step
        errorn.append(norm(expm(tf * A) - yn_next) / norm(expm(tf * A)))

    return h, yn, tgrid, errorn

def errorVSh(A, y0, t0, tf):
    # Define step sizes h as (tf - t0) / 2^k for k in range 0 to 10
    hvals = [(tf - t0) / 2**k for k in range(11)]
    Error = []

    for h in hvals:
        # Calculate N based on h: N = (tf - t0) / h
        N = int((tf - t0) / h)
        _, _, _, error = eulerint(A, y0, t0, tf, N)
        Error.append(norm(error[-1]))  # Last error for this step size

    # Plotting error as a function of step length h
    plt.loglog(hvals, Error)
    plt.xlabel("h (Step size)")
    plt.ylabel("Error (Norm of last error)")
    plt.title(f'Error as a function of step length h with A = {A}')
    plt.show()

# Define matrix, initial condition, and parameters
A = np.array([[-1, 10], [0, -3]])
y0 = np.array([1, 1])  # Convert y0 to a NumPy array
t0 = 0
tf = 10
N = 2**10

# Run the Euler integration
h, yn, tgrid, errorn = eulerint(A, y0, t0, tf, N)

# Run and plot error vs step size h
errorVSh(A, y0, t0, tf)

# Plot log of error over time
plt.plot(tgrid, np.log(errorn))  # tgrid and errorn now have the same length
plt.xlabel("Time")
plt.ylabel("Log of error")
plt.title("Error over time (Log scale)")
plt.show()




