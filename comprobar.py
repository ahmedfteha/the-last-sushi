"""Verificación de las fórmulas, del inventario y de las evaluaciones guardadas."""
import csv
import json
import numpy as np
from agentes import Agente, Servicio, S, COSTE, T, A
from demanda import cargar, DAT, C
from experimentos import MODELOS


def main():
    q = Agente('Q',41,0.5,1)
    q.q[0][0]=10
    q.q[1]=[3,9,1,1,1,1]
    q.actualizar(0,0,2,1)
    assert q.q[0][0]==10.5
    d = Agente('Double',41,1,1)
    d.q[1]=[4,3,1,1,1,1]
    d.b[1]=[2,9,1,1,1,1]
    d.q[0][0]=d.b[0][0]=0
    d.actualizar(0,0,1,1)
    assert (d.q[0][0],d.b[0][0]) in [(3,0),(0,4)]
    q.alpha=1
    q.actualizar(0,1,-101,None)
    assert q.q[0][1]==-101
    for dem in (0,100):
        servicio = Servicio(Agente('Fijo',0,0,1),[[[dem]*A]*T],0)
        fila = servicio.ejecutar(1,False)[0]
        assert fila[2]==(S if dem==0 else 0)
        assert fila[1]==(0 if dem==0 else S*C['precios'][0])
    bancos = {k:cargar(k) for k in ('test','val')}
    with (DAT/'resumen.csv').open() as f:
        filas = list(csv.DictReader(f))
    assert len(filas)==84
    n = 0
    for f in filas:
        base = f['id']
        sem = int(f['semilla'])
        ag = Agente(f['metodo'],sem,0,1)
        if ag.q is not None:
            with np.load(MODELOS/(base+'.npz')) as z:
                ag.q = z['q'].tolist()
                ag.b = z['b'].tolist() if z['b'].size else None
        ag.rng.seed(sem+30000)
        banco = bancos[f['fase']]
        ev = Servicio(ag,banco,sem).ejecutar(len(banco),False)
        for tipo in ['train','eval']:
            datos = np.loadtxt(DAT/(base+'_'+tipo+'.csv'),skiprows=1,delimiter=',')
            assert len(datos)==(C['episodios'] if tipo=='train' else len(banco))
            assert np.all((datos[:,2]>=0)&(datos[:,2]<=S))
            np.testing.assert_allclose(datos[:,3],datos[:,1]-COSTE)
            np.testing.assert_allclose(datos[:,4],datos[:,3]-C['penalizacion']*datos[:,2])
        np.testing.assert_array_equal(ev,datos)
        assert np.isclose(datos[:,4].mean(),float(f['media']))
        n+=len(banco)
    print(f'OK. {len(filas)} ejecuciones y {n} evaluaciones reproducidas.')


if __name__ == '__main__':
    main()
