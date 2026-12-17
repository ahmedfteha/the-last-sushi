"""Intervalos descriptivos de las diferencias entre políticas fijas sobre las mismas noches."""
import numpy as np
from demanda import DAT, C
from experimentos import csv_salida


def main():
    def leer(m):
        ruta = DAT/'PD_eval.csv' if m=='PD' else next(DAT.glob(f"test_{m}_{C['semillas_test'][0]}_*eval.csv"))
        return np.loadtxt(ruta,delimiter=',',skiprows=1)
    filas = []
    for m,base in [('Stock','Fijo'),('PD','Stock')]:
        diff = leer(m)-leer(base)
        # La unidad de remuestreo es una semana completa de siete días.
        semanas = diff[:,[3,2,4]].reshape(-1,7,3).mean(axis=1)
        rng = np.random.default_rng(C['bootstrap']['semilla'])
        idx = rng.integers(len(semanas),size=(C['bootstrap']['repeticiones'],len(semanas)))
        muestras = semanas[idx].mean(axis=1)
        for i,k in enumerate(['margen','sobras','retorno']):
            filas.append([m,base,k,semanas[:,i].mean(),*np.percentile(muestras[:,i],[2.5,97.5])])
    csv_salida(DAT/'contrastes.csv','metodo base metrica diferencia p025 p975',filas)


if __name__ == '__main__':
    main()
