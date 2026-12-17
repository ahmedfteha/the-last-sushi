"""Informe reproducible y referencia de programación dinámica."""
import csv
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from demanda import BASE, C, DAT, cargar
from agentes import Agente, Servicio, A, T, S, COSTE, P
from experimentos import MODELOS, csv_salida, COLUMNAS

FIG = BASE/'figuras'
NOMBRES = dict(Q='Q-learning',Double='Double Q',Azar='Azar',Fijo='Fijo',
               Cierre='Cierre',Stock='Stock',PD='PD empírica')
COLOR = dict(zip(NOMBRES,['#d1472e','#0f7973','#888492','#27486a','#ab6917','#79549a','#137c49']))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#253748','font.size':10})


def planificar():
    # Aproximar cada distribución de demanda solo con datos de entrenamiento.
    train = np.load(DAT/'train.npy')
    alta = np.isin(np.arange(len(train))%7,C['dias_altos'])
    q = np.zeros((2,T,S+1,A))
    stock = np.arange(S+1)
    for h in (0,1):
        muestras = train[alta==h].reshape(-1,A)
        futuro = -COSTE-C['penalizacion']*stock
        for t in reversed(range(T)):
            for a,p in enumerate(P):
                prob = np.bincount(muestras[:,a])/len(muestras)
                ventas = np.minimum(stock[:,None],np.arange(len(prob)))
                q[h,t,:,a] = (p*ventas+futuro[stock[:,None]-ventas])@prob
            futuro = q[h,t].max(axis=1)
    return q.reshape(-1,A)


def leer(f, tipo='eval'):
    return np.loadtxt(DAT/(f['id']+'_'+tipo+'.csv'),skiprows=1,delimiter=',')


def exportar(fig,nombre):
    fig.tight_layout()
    fig.savefig(FIG/(nombre+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    with (DAT/'resumen.csv').open() as f:
        filas = list(csv.DictReader(f))
    prueba = {m:[f for f in filas if f['fase']=='test' and f['metodo']==m]
              for m in C['metodos']+C['referencias']}
    inicio = perf_counter()
    pd = Agente('Q',0,0,1)
    pd.q = planificar().tolist()
    tiempo = perf_counter()-inicio
    pd.guardar(MODELOS/'PD.npz')
    test = cargar('test')
    eval_pd = Servicio(pd,test,0).ejecutar(len(test),False)
    csv_salida(DAT/'PD_eval.csv',COLUMNAS,eval_pd)
    grupos = {m:np.stack([leer(f) for f in fs]) for m,fs in prueba.items()}
    grupos['PD'] = np.array([eval_pd])
    metricas, por_dia = [], []
    for m,datos in grupos.items():
        ret = datos[:,:,4]
        umbrales = [int(f['umbral']) for f in prueba.get(m,[]) if int(f['umbral'])]
        coste = tiempo if m=='PD' else np.mean([float(f['segundos']) for f in prueba[m]])
        fila = [m,ret.mean(),ret.std(ddof=1),ret.mean(1).std(ddof=1) if m in ('Q','Double','Azar') else 0,
                datos[:,:,3].mean(),datos[:,:,2].mean(),100*(datos[:,:,2]==0).mean(),
                coste,len(umbrales) if m in C['metodos'] else '',np.median(umbrales) if umbrales and m in C['metodos'] else '']
        print(m,*[round(float(x),3) for x in fila[1:] if x!=''])
        metricas.append(fila)
        alta = np.isin(np.arange(len(test))%7,C['dias_altos'])
        for h in (0,1):
            d = datos[:,alta==h,:]
            por_dia.append([m,h,*d[:,:,2:6].mean((0,1))])
    csv_salida(DAT/'metricas.csv','metodo retorno de_episodios de_medias margen sobras sin_sobras_pct segundos alcanzan mediana_si_alcanzan',metricas)
    csv_salida(DAT/'por_dia.csv','metodo alta sobras margen retorno rebajas',por_dia)
    b = C['bloque']
    fig,ax = plt.subplots(figsize=(9,3.8))
    for m, fs in prueba.items():
        curves = np.array([leer(f,'train')[:,4].reshape(-1,b).mean(1) for f in fs])
        x = np.arange(1,curves.shape[1]+1)*b
        y,sd = curves.mean(0),curves.std(0,ddof=1)
        ax.plot(x,y,label=NOMBRES[m]+' (5)',color=COLOR[m],lw=2 if m in C['metodos'] else 1)
        if m in C['metodos']:
            ax.fill_between(x,y-sd,y+sd,color=COLOR[m],alpha=.15)
    ax.legend(ncol=3,fontsize=9,frameon=False,loc='center right',bbox_to_anchor=(1,.34))
    ax.set(xlabel='Noches de entrenamiento',ylabel='Retorno medio (€/noche)')
    ax.grid(alpha=.15)
    exportar(fig,'curvas')
    fig,axes = plt.subplots(1,2,figsize=(9,3.45),sharey=True)
    for ax,k,otro,etiqueta in zip(axes,['alpha','descenso'],['descenso','alpha'],['Tasa de aprendizaje α','Fracción de descenso de ε']):
        valores = C['barrido']['alpha' if k=='alpha' else 'decaimiento']
        for m in C['metodos']:
            fijo = C['alpha' if otro=='alpha' else 'decaimiento']
            y = [[float(f['media']) for f in filas if f['fase']=='val' and f['metodo']==m
                  and float(f[k])==v and float(f[otro])==fijo] for v in valores]
            ax.errorbar(range(5),np.mean(y,1),yerr=np.std(y,1,ddof=1),marker='o',capsize=3,
                        color=COLOR[m],label=NOMBRES[m]+' (3)')
            print(m,k,np.mean(y,1).round(2))
        ax.set_xticks(range(5),valores)
        ax.set_xlabel(etiqueta)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Retorno de validación (€/noche)')
    axes[1].legend(frameon=False,fontsize=8)
    exportar(fig,'barrido')
    fig,axes = plt.subplots(1,3,figsize=(9,3.4),sharey=True,layout='constrained')
    cmap = ListedColormap(['#e4ede8','#79c7bd','#217c80','#f3c35f','#e97342','#912f36'])
    for ax,m in zip(axes,['Q','Double','PD']):
        nombre = 'PD' if m=='PD' else prueba[m][0]['id']
        with np.load(MODELOS/(nombre+'.npz')) as z:
            q = z['q']+z['b'] if z['b'].size else z['q']
        pol = q.argmax(1).reshape(2,T,S+1)
        im = ax.imshow(pol[0].T,origin='lower',aspect='auto',interpolation='nearest',
                       cmap=cmap,norm=BoundaryNorm(np.arange(-.5,6),6))
        ax.set_xticks([0,2,4,6],['20 h','21 h','22 h','23 h'])
        ax.set_title(NOMBRES[m],fontsize=11)
    axes[0].set_ylabel('Bandejas disponibles')
    cb = fig.colorbar(im,ax=axes,ticks=range(6),pad=.02)
    cb.ax.set_yticklabels([str(i*10)+' %' for i in range(6)])
    fig.savefig(FIG/'politicas.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
