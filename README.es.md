# SeeMyWords

**I always had the words. Now you can see them.**
(Siempre tuve las palabras. Ahora puedes verlas.)

[English](README.md)

![Ventana principal de SeeMyWords, en inglés: botón coral grande "Live subtitles" y debajo "Teach a sign", "My signs" y "Camera only"](docs/main.png)

![Ventana para enseñar una seña, en inglés: pregunta qué palabra es y tiene una caja para escribirla](docs/teach.png)

SeeMyWords es un programa para Windows. Mira tu cámara web. Haces una seña de la lengua de señas americana (ASL) y la palabra aparece como subtítulo en vivo.

Funciona en tu propia computadora. Tu video se queda en tu computadora.

El proyecto está empezando. **Todavía no lo han probado personas Sordas que señen.** Quien lo mantiene es oyente y no sabe lengua de señas. Queremos construirlo **junto con** personas Sordas. El nombre, el rumbo y las funciones están abiertos a sus comentarios.

## Qué hace

- Muestra subtítulos en vivo de señas sueltas, una a la vez.
- Conoce una lista de 295 palabras. También puedes enseñarle tus propias señas.
- Subtítulos y programa en inglés o español.
- Puedes enseñarle tu propia seña: escribes la palabra y la señas 5 veces. Funciona al momento en tu computadora.
- Puede tapar tu cara con una máscara simple o con píxeles.
- Puede guardar un video y un archivo de subtítulos (.srt), solo si pulsas grabar.
- Puede escribir el subtítulo en un archivo de texto para OBS.
- Tiene tres estilos: Océano, Rosa papel y Oscuro (control «Estilo» en el panel lateral).

## Qué NO hace

- **No** entiende la gramática de ASL. ASL es una lengua completa. Este programa solo conoce señas sueltas de una lista.
- **No** traduce conversaciones ni frases.
- **No** es un intérprete y no lo reemplaza.
- **No lo uses en situaciones médicas, legales ni de emergencia.**

El modelo aprendió con clips de PopSign, grabados para un juego educativo. Lee [MODEL_CARD.md](MODEL_CARD.md) (en inglés).

## Resultados

Medidos con clips de video de PopSign de 10 personas que no están en nuestro entrenamiento, no en uso real: 4399 clips con una seña y 5695 momentos sin seña. Con tan pocas personas, las cifras reales podrían ser unos 10 puntos más altas o más bajas.

| Prueba | Resultado |
|---|---|
| Muestra la palabra correcta, 249 palabras con menos clips de entrenamiento | 75,0 % |
| Muestra la palabra correcta, las otras 46 palabras | 78,7 % |
| Aparece una palabra cuando nadie está señando | 2,5 % |

Ten en cuenta:

- Cuando no está segura, la app no muestra nada.
- Con tu cámara los resultados pueden ser **peores**.
- **No** lo han probado personas Sordas.
- Se probó **solo en Windows 11**.

## Instalar

Para la mayoría de la gente. No necesitas Python.

**Lo que necesita tu PC**

| | Mínimo (usa calidad **Rápida**) | Recomendado (calidad **Normal**) |
|---|---|---|
| Windows | 10, versión 1903 o más nueva, 64 bits | 11, 64 bits |
| Procesador | Intel Core i5 de 8.ª generación o parecido | Intel Core i5 de 12.ª generación, AMD Ryzen 5 5600 o más nuevo |
| Memoria | 8 GB | 8 GB o más |
| Espacio libre | 1 GB | 1 GB |
| Cámara web | 640 x 480, 30 imágenes por segundo | La misma, con buena luz |

No hace falta tarjeta gráfica. Después de instalarlo, no necesita internet. No funciona en Mac, Linux, teléfonos ni tabletas.

Esta tabla es una **estimación**. Solo lo probamos en una PC con Windows 11 (Intel Core i9-13900HX) y limitamos el programa a sus núcleos más lentos para imitar una PC más antigua. Ahí, la calidad Rápida dio unas 15 imágenes por segundo, lo mínimo que recomendamos. Si tu PC va muy lenta, el programa te avisa. Cuéntanos cómo funciona en la tuya: marca **Datos técnicos (FPS)** en la tarjeta **Mostrar** para ver la velocidad.

1. Descarga [**SeeMyWords-Setup.exe**](https://github.com/jesuslayer/SeeMyWords/releases/download/v0.3.1/SeeMyWords-Setup.exe) (132 MB). Todas las versiones están en la [página de Releases](https://github.com/jesuslayer/SeeMyWords/releases).
2. Ábrelo. No pide contraseña de administrador.
3. Abre **SeeMyWords** desde el menú Inicio. El modelo de señas ya viene dentro.

### La pantalla azul «Windows protegió su PC»

El instalador **todavía no está firmado**, así que Windows SmartScreen no sabe quién lo hizo y muestra esta pantalla. Algún antivirus también puede avisar.

Primero comprueba el archivo. En PowerShell, en tu carpeta de Descargas, ejecuta:

```powershell
Get-FileHash .\SeeMyWords-Setup.exe -Algorithm SHA256
```

El código largo debe ser igual al de `SHA256SUMS.txt` en la página de Releases (da igual mayúsculas o minúsculas). Eso muestra que el archivo llegó completo y sin cambios. No demuestra quién lo hizo.

Solo si lo descargaste de la página de Releases de este proyecto **y** el código coincide: pulsa **Más información** y luego **Ejecutar de todas formas**. Si no, borra el archivo.

Para quitar la aplicación: **Configuración** de Windows > **Aplicaciones**. Tus señas y ajustes **no** se borran.

## Archivos del modelo (solo para instalar desde el código)

Los modelos **no** están en el repositorio de Git porque son grandes.

| Archivo | Dónde ponerlo | Dónde conseguirlo |
|---|---|---|
| `unificado.onnx` (295 palabras) | `config/asl/` | [Descargar unificado.onnx](https://github.com/jesuslayer/SeeMyWords/releases/download/v0.1.0/unificado.onnx) |

Sin este archivo no se reconocen señas.

## Instalar desde el código (para programadores)

Necesitas Windows 11, una cámara web, [Python 3.11](https://www.python.org/downloads/) y [Git](https://git-scm.com/). La descarga es grande (puede pasar de 1 GB).

1. Consigue el código: botón verde **Code**, o ejecuta `git clone https://github.com/jesuslayer/SeeMyWords.git`. O descarga el ZIP y descomprímelo.
2. Abre PowerShell dentro de la carpeta del proyecto.
3. Ejecuta:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. Pon `unificado.onnx` en `config\asl` (ver arriba).
5. Abre `SeeMyWords.bat`.

`requirements.txt` incluye `requirements-app.txt` (lo que la app necesita para funcionar) y añade las herramientas de entrenamiento. Para solo usar la app basta `requirements-app.txt`.

Para crear el instalador (necesita [uv](https://docs.astral.sh/uv/) e [Inno Setup 6](https://jrsoftware.org/isinfo.php)):

```powershell
uv run --no-project --managed-python --python 3.11 tools\construir.py
```

## Usar

1. Pon buena luz en la cara y las manos.
2. Que la cámara te vea del pecho hacia arriba, con las dos manos dentro de la imagen.
3. Pulsa **Subtítulos en vivo**.
4. Haz una seña, haz una pausa o baja las manos, y sigue con la próxima.

**Cámara:** elígela por su nombre en la lista **Cámara**. Los programas que se hacen pasar por cámara (OBS, por ejemplo) también salen en la lista.

**Calidad:** usa **Normal**. **Alta** es más lenta y puede perder señas.

## Enseñar tu propia seña

1. Escribe la palabra.
2. Pulsa **Grabar** una vez. Haz la seña y baja las manos. Las siguientes tomas empiezan solas, 5 en total. Para detenerte, pulsa **Pausa** o la barra espaciadora.
3. Pulsa **Terminar**. Funciona al momento en tu computadora.

**No es perfecto.** Lo simulamos con clips de PopSign y palabras que el modelo nunca había visto. Con 5 palabras enseñadas y 5 ejemplos de cada una, encontró la palabra en el 81 % de los intentos (588). Con 20 palabras, el 64 % (2265). Tomó otras señas por error entre el 1 y el 2 % de las veces. Nadie lo ha probado en vivo todavía.

Compartir es opcional. El programa no envía nada. Ver [PRIVACY.md](PRIVACY.md).

## Tus señas son tuyas

- Tus señas y ajustes se guardan en `%USERPROFILE%\SeeMyWords`, no en la carpeta del programa. **Actualizar o borrar el programa no las quita.**
- Copia de seguridad: **Mis señas** > **Guardar una copia**. Para recuperarlas, también en un PC nuevo: **Restaurar desde una copia**. Restaurar solo añade. La copia es privada: no la compartas.
- ¿Vienes de una versión anterior que las guardaba dentro de la carpeta del programa? Descomprime la versión nueva encima de la carpeta antigua, o copia `mis_senas` y `ajustes.json` a la carpeta nueva **antes** de abrirla. El programa las copia a tu carpeta de usuario y deja los originales.
- Para borrar todo: cierra el programa y borra `%USERPROFILE%\SeeMyWords`; borra también `mis_senas`, `ajustes.json`, `salidas` y `data` dentro de la carpeta del programa (y de copias antiguas), y las copias o archivos que hayas guardado en otros sitios.

## Tapar la cara

En ASL la expresión facial es parte de la gramática. Si tapas la cara, **quienes señan pierden significado** al ver tu video. Tú decides. La máscara tapa a una sola persona: revisa la imagen antes de compartirla.

## Se busca ayuda

- **Personas Sordas que usan ASL:** cuéntennos qué está mal, qué falta y si esto sirve de algo.
- **Señantes fluidos:** revisar que las señas compartidas tengan la etiqueta correcta.
- **Cualquier persona:** enseña una seña y compártela. No hace falta programar.
- **Programadores:** otros idiomas, instalador, pruebas y accesibilidad.

Empieza en [CONTRIBUTING.md](CONTRIBUTING.md). Para probar con una persona: [GUIA_PRUEBA_USUARIO.md](GUIA_PRUEBA_USUARIO.md).

## Licencia y créditos

Código: [Apache License 2.0](LICENSE). Los datos y modelos de terceros tienen sus propias licencias: [CREDITS.md](CREDITS.md) y [NOTICE](NOTICE).
