"""Punto de entrada para el visor y la reproducción del estudio."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description='The Last Sushi')
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument('--experimentos',action='store_true',help='Regenerar escenarios, estudio y figuras')
    modos.add_argument('--comprobar',action='store_true',help='Reproducir evaluaciones guardadas')
    modos.add_argument('--figuras',action='store_true',help='Actualizar gráficos y tablas')
    args = parser.parse_args()
    if args.experimentos:
        for nombre in ['demanda','experimentos','analizar','sensibilidad','contrastes','comprobar']:
            print('Ejecutando',nombre,flush=True)
            subprocess.run([sys.executable,nombre+'.py'],check=True)
    elif args.comprobar:
        import comprobar
        comprobar.main()
    elif args.figuras:
        import analizar
        analizar.main()
    else:
        import directo
        directo.main()


if __name__ == '__main__':
    main()
