library(quantmod)
library(forecast)

# Descarga tipo de cambio USD/MXN
getSymbols("MXN=X", src = "yahoo", from = "2022-01-01")
usd_mxn <- na.omit(Cl(`MXN=X`))

# Ajuste ARIMA y pronóstico a 30 días
modelo_arima <- auto.arima(usd_mxn)
pronostico <- forecast(modelo_arima, h = 30)

# Guardar gráfica PNG
png("grafica_pronostico_usd_mxn.png", width = 900, height = 500)
plot(pronostico, main = "Pronóstico ARIMA (30 días) - Tipo de Cambio USD/MXN",
     xlab = "Observaciones", ylab = "Pesos por Dólar (MXN)", col = "#1f77b4")
grid()
dev.off()
