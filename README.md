# NeuralQuark

Web divulgativa sobre machine learning aplicado a la física de partículas. Incluye un laboratorio en el que una red neuronal se entrena en el navegador para separar bosones W del fondo de QCD.

Es HTML, CSS y JavaScript sin dependencias ni compilación.

## Verla en local

Abre `index.html` en el navegador, o sirve la carpeta:

```sh
python3 -m http.server 8000
```

## Publicarla en GitHub Pages

1. En el repositorio, abre **Settings > Pages**.
2. En **Source**, elige **Deploy from a branch**.
3. Elige la rama `main` y la carpeta `/ (root)`, y guarda.

Con el plan gratuito de GitHub, el repositorio debe ser público. Se cambia en **Settings > General > Danger Zone**.

## Estructura

| Ruta | Contenido |
| --- | --- |
| `index.html` | La página |
| `css/styles.css` | Estilos |
| `js/nn.js` | Red neuronal, generador de jets y curva ROC |
| `js/lab.js` | Laboratorio interactivo |
| `js/event.js` | Colisión simulada de la portada |
| `ejemplos/clasificador_jets.py` | El mismo experimento con scikit-learn |
| `tests/nn.test.js` | Pruebas: `node --test` (Node 20 o posterior) |

## Sobre los datos

Los jets del laboratorio salen de un modelo de juguete con distribuciones sencillas. Sirven para entender el método, no para obtener resultados de física.

La tipografía Archivo se distribuye con la licencia SIL Open Font License (`assets/fonts/OFL.txt`).
