"""Visor de una sesión local. El navegador pide pasos al mismo Servicio del estudio."""
from datetime import datetime
import csv
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import webbrowser
import numpy as np
from demanda import BASE, C, DAT, cargar
from agentes import Agente, Servicio, S, P, T
from experimentos import csv_salida, COLUMNAS


class Sesion:
    def __init__(self, metodo, banco):
        self.m = metodo
        self.seed = C['semillas_test'][0]
        self.param = json.loads((DAT/'elegidos.json').read_text())[metodo]
        self.agente = Agente(metodo,self.seed,*self.param)
        self.juego = Servicio(self.agente,banco,self.seed)
        self.noches = []
        self.curva = []
        self.caja = []
        self.final = None
        self.ultimos = []

    def avanzar(self, cantidad):
        j = self.juego
        for _ in range(cantidad):
            if self.final:
                break
            if j.t==0:
                self.caja = []
            fila = j.paso()
            self.caja.append([j.ventas,j.a,j.ingreso,j.stock])
            if fila:
                self.noches.append(fila)
                n = len(self.noches)
                if n%50 == 0:
                    self.curva.append(round(sum(x[4] for x in self.noches[-50:])/50,2))
                if n==C['episodios']:
                    self.guardar()
        return dict(n=len(self.noches),total=C['episodios'],dia=j.i%7,
                    stock=S,precios=P,caja=self.caja,eps=j.eps,curva=self.curva,
                    reciente=self.noches[-1] if self.noches else None,
                    alpha=self.param[0],final=self.final)

    def guardar(self):
        from matplotlib.figure import Figure
        ruta = BASE/'sesiones'/(self.m+datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
        ruta.mkdir(parents=True)
        test = cargar('test')
        ev = Servicio(self.agente,test,self.seed).ejecutar(len(test),False)
        for nombre,filas in [('entrenamiento',self.noches),('prueba',ev)]:
            csv_salida(ruta/(nombre+'.csv'),COLUMNAS,filas)
        self.agente.guardar(ruta/'modelo.npz')
        fig = Figure(figsize=(8,4),layout='constrained')
        ax = fig.subplots()
        ax.plot(50*np.arange(1,len(self.curva)+1),self.curva,color='#b34128')
        ax.set(title=f'{self.m} · semilla {self.seed} · media de 50 noches',
               xlabel='Noches completadas',ylabel='Retorno medio (€/noche)')
        fig.savefig(ruta/'curva.png',dpi=150)
        self.final = dict(media=np.mean(ev,0).tolist(),ruta='sesiones/'+ruta.name,
                          metodo=self.m,semilla=self.seed,n=len(ev))
        (ruta/'resumen.json').write_text(json.dumps(self.final,indent=2))
        print('Sesión guardada en',ruta,flush=True)


class Visor(BaseHTTPRequestHandler):
    def enviar(self, tipo, datos):
        self.send_response(200)
        self.send_header('Content-Type',tipo)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(datos)))
        self.end_headers()
        self.wfile.write(datos)

    def do_GET(self):
        if self.path=='/':
            self.enviar('text/html; charset=utf-8',(BASE/'visor.html').read_bytes())
        elif self.path=='/resultados':
            with (DAT/'metricas.csv').open() as f:
                self.enviar('application/json',json.dumps(list(csv.DictReader(f))).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.headers.get('X-Sushi')!='local':
            return self.send_error(403)
        modo = self.path[1:]
        if modo in C['metodos']:
            self.server.juego = Sesion(modo,self.server.banco)
            n = 1
        elif modo in ['1','8','80','800','4000'] and self.server.juego:
            n = int(modo)
        else:
            return self.send_error(400)
        estado = self.server.juego.avanzar(n)
        self.enviar('application/json',json.dumps(estado).encode())

    def log_message(self,*args):
        pass


def main():
    with HTTPServer(('127.0.0.1',0),Visor) as server:
        server.banco = cargar('train')
        server.juego = None
        url = f'http://127.0.0.1:{server.server_port}/'
        print('The Last Sushi ·',url,'· Ctrl+C para cerrar',flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
