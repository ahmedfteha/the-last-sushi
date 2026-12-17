"""Entrenamiento tabular. Una llamada a paso() equivale a media hora."""
from random import Random
import numpy as np
from demanda import C

T, S = C['periodos'], C['stock']
P = C['precios']
A = len(P)
COSTE = S*C['coste']


def indice(t, stock, alta):
    return (alta*T+t)*(S+1)+stock


def inicial():
    # Estimación común a todos los precios. Se valora el stock que se
    # espera vender a precio completo. El coste fijo se paga al cierre.
    tabla = []
    for media in C['demanda_base']:
        for t in range(T):
            for stock in range(S+1):
                venta = min(stock, media*(T-t)/T)
                valor = P[0]*venta-COSTE-C['penalizacion']*(stock-venta)
                tabla.append([valor]*A)
    return tabla


def mejor(fila):
    return fila.index(max(fila))


class Agente:
    def __init__(self, metodo, seed, alpha, decaimiento):
        self.metodo = metodo
        self.rng = Random(seed)
        self.moneda = Random(seed+10000)
        self.alpha = alpha
        self.decaimiento = decaimiento
        self.q = inicial() if metodo in C['metodos'] else None
        self.b = inicial() if metodo == 'Double' else None

    def epsilon(self, episodio):
        peso = max(0, 1-episodio/(C['episodios']*self.decaimiento))
        return C['epsilon_final'] + peso*(C['epsilon_inicial']-C['epsilon_final'])

    def elegir(self, s, t, stock, eps):
        if self.metodo == 'Azar':
            return self.rng.randrange(A)
        if self.metodo == 'Fijo':
            return 0
        if self.metodo in ('Cierre','Stock'):
            rebaja = self.metodo == 'Cierre' or stock >= C['minimo_stock']
            return C['accion_cierre'] if t == T-1 and rebaja else 0
        if eps and self.rng.random() < eps:
            return self.rng.randrange(A)
        if self.b is None:
            return mejor(self.q[s])
        return mejor([x+y for x,y in zip(self.q[s],self.b[s])])

    def actualizar(self, s, a, r, siguiente):
        x, y = self.q, self.b
        if y is not None and self.moneda.random() < 0.5:
            x, y = y, x
        objetivo = r
        if siguiente is not None:
            # En Double una tabla selecciona y la otra evalúa.
            v = max(x[siguiente]) if y is None else y[siguiente][mejor(x[siguiente])]
            objetivo += C['gamma']*v
        x[s][a] += self.alpha*(objetivo-x[s][a])

    def guardar(self, ruta):
        if self.q is not None:
            np.savez_compressed(ruta, q=self.q, b=[] if self.b is None else self.b)


class Servicio:
    def __init__(self, agente, banco, seed, envs=None):
        self.envs = envs
        self.seed = seed
        self.agente = agente
        self.banco = banco
        self.sorteo = Random(seed+20000)
        self.episodio = 0
        self.t = 0

    def paso(self, aprender=True):
        if self.t == 0:
            self.stock = S
            self.ingreso = 0
            self.i = self.sorteo.randrange(len(self.banco)) if aprender and self.envs is None else self.episodio
            self.alta = int(self.i % 7 in C['dias_altos'])
            if self.envs is not None:
                self.env = self.envs[self.alta]
                np.random.seed(self.seed+self.i)
                self.env.reset()
            self.eps = self.agente.epsilon(self.episodio) if aprender else 0
            self.rebajas = 0
        s = indice(self.t,self.stock,self.alta)
        self.a = self.agente.elegir(s,self.t,self.stock,self.eps)
        self.rebajas += int(self.a > 0)
        if self.envs is None:
            demanda = self.banco[self.i][self.t][self.a]
        else:
            obs, _, _, _, _ = self.env.step(5-self.a)
            demanda = int(obs['L_1'])
        self.ventas = min(self.stock, demanda)
        self.stock -= self.ventas
        r = P[self.a]*self.ventas
        self.ingreso += r
        self.t += 1
        cierre = self.t == T
        if cierre:
            r -= COSTE + C['penalizacion']*self.stock
        if aprender and self.agente.q is not None:
            nuevo = None if cierre else indice(self.t,self.stock,self.alta)
            self.agente.actualizar(s,self.a,r,nuevo)
        if cierre:
            self.t = 0
            self.episodio += 1
            margen = self.ingreso-COSTE
            retorno = margen-C['penalizacion']*self.stock
            return (self.i,self.ingreso,self.stock,margen,retorno,self.rebajas)

    def ejecutar(self, n, aprender=True):
        filas = []
        for _ in range(n*T):
            fila = self.paso(aprender)
            if fila is not None:
                filas.append(fila)
        return filas
