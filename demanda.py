"""Escenarios comunes. El simulador genera demanda sin observar la política."""
from pathlib import Path
import numpy as np
import yaml

BASE = Path(__file__).resolve().parent
C = yaml.safe_load((BASE/'config.yaml').read_text(encoding='utf-8'))
DAT = BASE/'datos'


def generar(fase):
    from pricing_gym.envs import Pricing
    # Pricing 0.2.0 usa el generador global de SciPy/NumPy.
    np.random.seed(C['semillas_demanda'][fase])
    envs = [Pricing(str(BASE/f'{nombre}.yaml')) for nombre in ('normal','alta')]
    n = 7*C['semanas'][fase]
    banco = np.empty((n,C['periodos'],len(C['precios'])),dtype=np.int16)
    for i in range(n):
        env = envs[int(i % 7 in C['dias_altos'])]
        # En estos YAML L_1 solo depende de A_1 en el paso inmediatamente anterior.
        # Simular cada precio por separado permite consultar después la demanda
        # de la acción elegida, sin revelar al agente el resto de columnas.
        for a in range(len(C['precios'])):
            env.reset()
            for t in range(C['periodos']):
                obs, _, _, _, _ = env.step(5-a)
                banco[i,t,a] = obs['L_1']
    for env in envs:
        env.close()
    DAT.mkdir(exist_ok=True)
    np.save(DAT/f'{fase}.npy', banco)
    print(fase,banco.shape,banco.mean(axis=(0,1)),flush=True)


def cargar(fase):
    return np.load(DAT/f'{fase}.npy').tolist()


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(generar, ['train','val','test']))


def directos(beta):
    """Ejecución paso a paso con el simulador original, sin escenarios guardados."""
    from pricing_gym.envs import Pricing
    envs = []
    for h, nombre in enumerate(('normal','alta')):
        e = Pricing(str(BASE/f'{nombre}.yaml'))
        kernel = e.kernels['L_1']
        # Al variar la sensibilidad mantenemos constante la demanda a 35 €.
        kernel.dependencies[1]['A_1']['d'] = -beta
        kernel.d0 = C['demanda_base'][h]*np.exp(5*beta)/C['periodos']
        envs.append(e)
    return envs
