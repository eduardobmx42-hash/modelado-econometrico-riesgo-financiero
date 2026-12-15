import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# 1. Simulación de Monte Carlo (10,000 trayectorias a 252 días)
np.random.seed(42)
simulaciones, dias = 10000, 252
mu, sigma = 0.08, 0.15

trayectorias = np.zeros((dias, simulaciones))
trayectorias[0] = 100

for t in range(1, dias):
    z = np.random.normal(0, 1, simulaciones)
    trayectorias[t] = trayectorias[t-1] * np.exp((mu - 0.5 * sigma**2)/dias + sigma * np.sqrt(1/dias) * z)

var_95 = np.percentile(trayectorias[-1], 5)
print(f"Promedio Final: {np.mean(trayectorias[-1]):.2f} | VaR 95%: {var_95:.2f}")

# Gráfica Monte Carlo
plt.figure(figsize=(10, 5))
plt.plot(trayectorias[:, :100], alpha=0.25, linewidth=0.8)
plt.plot(np.mean(trayectorias, axis=1), color='black', linewidth=2, label='Trayectoria Promedio')
plt.title('Simulación Estocástica de Monte Carlo (10,000 Escenarios)', fontsize=13, fontweight='bold')
plt.xlabel('Días de Operación')
plt.ylabel('Valor Indexado')
plt.legend()
plt.tight_layout()
plt.savefig('grafica_montecarlo.png', dpi=300)
plt.show()

# 2. Regresión Logística: Probabilidad de Recesión según Spread (10Y - 2Y)
X_spread = np.array([[-0.8], [-0.5], [-0.2], [0.1], [0.5], [1.2], [1.8], [2.1]])
y_recesion = np.array([1, 1, 1, 0, 0, 0, 0, 0])

clf = LogisticRegression().fit(X_spread, y_recesion)
prob = clf.predict_proba([[-0.15]])[0][1]
print(f"Probabilidad de recesión con spread -0.15%: {prob*100:.2f}%")
