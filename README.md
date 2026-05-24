# NarradorIA

Aplicacion de IA para analizar clips o capturas de pantalla de videojuegos y generar comentarios automaticos en texto y voz.

## Arquitectura elegida

Se implemento la ruta de **Vision Opcion B** con modelos preentrenados de Hugging Face para cumplir el proyecto de forma funcional y demostrable:

- **Captura**: recibe un archivo `.mp4` o graba la pantalla local por algunos segundos.
- **Vision**: `Salesforce/blip-image-captioning-base` describe cada frame y permite inferir el contexto de juego.
- **Narracion NLP**: `gpt2` transforma la descripcion visual en un comentario corto de estilo narrador.
- **Narracion Voz**: `facebook/mms-tts-spa` convierte los comentarios a audio en espanol.
- **Control heuristico**: una regla compara evento, cambio visual entre frames y tiempo desde el ultimo comentario para evitar narrar cada frame.

## Flujo del sistema

1. El usuario carga un clip o captura la pantalla desde la interfaz.
2. El sistema extrae frames cada cierto numero de segundos.
3. BLIP genera una descripcion textual por frame.
4. Una heuristica clasifica la escena en eventos como `combate`, `exploracion`, `poca_vida`, `menu` o `conduccion`.
5. Si el evento o el cambio visual es suficientemente importante, se genera un comentario con `gpt2`.
6. Los comentarios activados se unen en una pista de audio final con `facebook/mms-tts-spa`.
7. La interfaz muestra el reporte y reproduce la narracion.

## Estructura

- `app.py`: aplicacion principal con interfaz Gradio y pipeline completo.
- `outputs/`: audios y videos capturados generados por la app.
- `temp_frames/`: frames temporales extraidos del video para el analisis.
- `requirements.txt`: dependencias del proyecto.

## Requisitos del proyecto cubiertos

- **Modulo de Captura**: soporta video `.mp4` y captura de pantalla local.
- **Modulo de Vision**: usa un modelo preentrenado de Hugging Face.
- **Modulo de Narracion**: usa un modelo de lenguaje de Hugging Face.
- **Modulo de Voz**: usa TTS de Hugging Face en espanol.
- **Logica de Control**: comenta solo cuando hay cambio de evento o cambio visual relevante.
- **Interfaz funcional**: implementada con Gradio.

## Instalacion

```bash
pip install -r requirements.txt
```

## Ejecucion

```bash
python app.py
```

Luego abre la URL local que imprime Gradio en la terminal.

## Notas tecnicas

- La primera ejecucion descargara los modelos de Hugging Face.
- Si existe GPU con CUDA, `transformers` y `torch` la usaran automaticamente.
- `gpt2` no es un modelo optimizado para espanol, pero se usa porque esta permitido en la consigna. Si deseas mejor calidad, una extension natural seria cambiarlo por un modelo generativo en espanol de Hugging Face.

## Mejoras futuras

- Sustituir la heuristica por clasificacion zero-shot con CLIP.
- Agregar almacenamiento de resultados en JSON o CSV.
- Añadir un dataset propio y una CNN con transfer learning para cumplir la Opcion A en otra variante del proyecto.
