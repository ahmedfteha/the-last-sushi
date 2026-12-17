"""Prueba adicional con llamadas directas a Pricing.step, sin reentrenar."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from demanda import C, DAT, directos
from agentes import Agente, Servicio
from experimentos import csv_salida, MODELOS, COLUMNAS


def simular(beta):
    envs = directos(beta)
    cfg = C['sensibilidad']
    seed = C['semillas_test'][0]
    filas = []
    for m in ['Fijo','Stock','Q','Double','PD']:
        agente = Agente('Q' if m=='PD' else m,seed,0,1)
        if agente.q is not None:
            ruta = MODELOS/'PD.npz' if m=='PD' else next(MODELOS.glob(f'test_{m}_{seed}_*.npz'))
            with np.load(ruta) as z:
                agente.q = z['q'].tolist()
                agente.b = z['b'].tolist() if z['b'].size else None
        juego = Servicio(agente,None,cfg['semilla'],envs)
        for f in juego.ejecutar(7*cfg['semanas'],False):
            filas.append([beta,m,*f])
    for env in envs:
        env.close()
    return filas


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        grupos = list(pool.map(simular,C['sensibilidad']['coeficientes']))
    csv_salida(DAT/'sensibilidad.csv','beta metodo '+COLUMNAS,[x for g in grupos for x in g])


if __name__ == '__main__':
    main()
