"""Añade la URL real y la revisión del autor. No publica ni envía documentos."""
from pathlib import Path
from html import escape
import re
import webbrowser

BASE = Path(__file__).resolve().parent


def preparar(url, revision):
    if not re.fullmatch(r'https://github\.com/[\w.-]+/[\w.-]+/?',url):
        raise ValueError('Usa la URL completa del repositorio de GitHub.')
    if not revision:
        raise ValueError('Indica las comprobaciones que hayas realizado.')
    html = (BASE/'Memoria.html').read_text(encoding='utf-8')
    html = html.replace('GitHub · Enlace público pendiente de publicación',
                        f'<a style="font-size:11pt;overflow-wrap:anywhere" href="{url}">{url}</a>')
    html = html.replace('Versión para revisión personal','Introducción a la Inteligencia Artificial')
    html = html.replace('Falta incorporar la revisión personal del autor.',escape(revision))
    return html


if __name__ == '__main__':
    url = input('URL pública de GitHub: ').strip()
    revision = input('Describe en una frase qué has comprobado personalmente: ').strip()
    ruta = BASE/'Memoria_final.html'
    ruta.write_text(preparar(url,revision),encoding='utf-8')
    print('Revisa la portada y la página 9. Imprime en A4 como PDF, sin encabezados ni pies del navegador.')
    webbrowser.open(ruta.as_uri())
