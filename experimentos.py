from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import csv
import json
import numpy as np
from demanda import BASE, C, DAT, cargar
from agentes import Agente, Servicio

MODELOS = BASE/'modelos'
COLUMNAS = 'escenario ingreso sobras margen retorno rebajas'
BANCOS = {}


def csv_salida(ruta, columnas, filas):
    with ruta.open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(columnas.split())
        w.writerows(filas)


def medir(tarea):
    fase,m,seed,a,d = tarea
    nombre = f'{fase}_{m}_{seed}_{a}_{d}'
    for key in ('train',fase):
        if key not in BANCOS:
            BANCOS[key] = cargar(key)
    inicio = perf_counter()
    agente = Agente(m,seed,a,d)
    train = Servicio(agente,BANCOS['train'],seed).ejecutar(C['episodios'])
    tiempo = perf_counter()-inicio if agente.q is not None else 0
    agente.guardar(MODELOS/f'{nombre}.npz')
    # Un generador independiente para las acciones aleatorias de evaluación.
    agente.rng.seed(seed+30000)
    banco = BANCOS[fase]
    ev = Servicio(agente,banco,seed).ejecutar(len(banco),False)
    csv_salida(DAT/f'{nombre}_train.csv',COLUMNAS,train)
    csv_salida(DAT/f'{nombre}_eval.csv',COLUMNAS,ev)
    b = C['bloque']
    bloques = np.array([f[4] for f in train]).reshape(-1,b).mean(1)
    umbral = next(((i+1)*b for i,x in enumerate(bloques) if x>=C['umbral']),0)
    resultado = np.asarray(ev)
    return [nombre,fase,m,seed,a,d,tiempo,umbral,resultado[:,4].mean(),
            resultado[:,4].std(ddof=1),resultado[:,2].mean(),resultado[:,3].mean(),
            np.mean(resultado[:,2]==0)]


def main():
    MODELOS.mkdir(exist_ok=True)
    pares = [(a,C['decaimiento']) for a in C['barrido']['alpha']]
    pares += [(C['alpha'],d) for d in C['barrido']['decaimiento'] if d!=C['decaimiento']]
    mejores = {}
    tareas = [('val',m,s,a,d) for m,s,(a,d) in product(C['metodos'],C['semillas_val'],pares)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        filas = list(pool.map(medir,tareas))
        for m in C['metodos']:
            def media(par):
                return np.mean([x[8] for x in filas if x[2]==m and tuple(x[4:6])==par])
            mejores[m] = max(pares,key=media)
        (DAT/'elegidos.json').write_text(json.dumps(mejores,indent=2))
        print(mejores,flush=True)
        tareas = [('test',m,s,*mejores.get(m,(0,1))) for m,s in
                  product(C['metodos']+C['referencias'],C['semillas_test'])]
        filas.extend(pool.map(medir,tareas))
    csv_salida(DAT/'resumen.csv','id fase metodo semilla alpha descenso segundos umbral media de sobras margen agotado',filas)


if __name__ == '__main__':
    main()
