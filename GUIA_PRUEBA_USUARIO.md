# User test guide / Guía de prueba con usuario

*(Short and plain. English first, español abajo.)*

## English

**Purpose.** Find out, with a real Deaf ASL signer, whether the live subtitles are readable, fast enough
and cover the signs they want. This is a prototype: it recognizes single signs from a list of 295 words, one at a time,
not conversation or ASL grammar. It is not an interpreter. We are testing the software, not the person.

**Consent.**
- Nothing is recorded unless the person themselves presses **● Record session**.
- The test CSV (`salidas\prueba_usuario_….csv`) contains **only words, times and numbers**. No video, no images.
- Everything stays on this PC. Nothing is sent to the internet. They can stop at any time and ask for the files to be deleted.
- Face privacy: they can turn on **Hide face** at any time. Note: facial expression is part of ASL grammar,
  so people who sign lose meaning when the face is hidden.

**Setup (5 min).**
0. Model files must be installed (see README.md).
1. Good light on the face and hands (a window in front or a lamp behind the screen; avoid a bright window behind).
2. Sit about 1 m (3 ft) from the camera. Frame **chest up**: both hands must stay inside the picture while signing.
3. Plain background if possible. Close OBS, Zoom or Camo (they block the camera).
4. Open `SeeMyWords.bat` → **Interface language** → pick English → **▶ Live subtitles**.
5. Tick **Test mode**. Leave subtitle size on Large.

**Script (15 min).**
1. (2 min) Warm-up: let them look at the screen and wave. Explain: "sign one word, put your hands down or pause, then the next".
2. (6 min) 10 demo signs × 3 times each: **hello, thankyou, yes, no, please, bye, happy, sad, hungry, water**.
   Answer every word shown (see below).
3. (6 min) Free signing: they choose signs from the appendix (word list). Press **A sign was missed** whenever they signed
   something from the list and no subtitle appeared.
4. (1 min) Untick **Test mode** → a summary appears (accuracy, missed signs, most confused words). Note the CSV path.

**How to answer** (the helper, or the person, after each word shown):
- **Enter** = ✓ correct · **Backspace** = ✗ wrong · **Space** = ↷ skip / not sure. The same three buttons are in the side panel.
- **A sign was missed** = they signed a sign and nothing came out.

**Ask afterwards** (write the answers down, in their words):
1. Was the text easy to read? (size, position, colors; try *High contrast*)
2. Was the speed OK? Did words come out too late or too early? (try the *Pause between signs* slider)
3. Which signs or words were missing from the vocabulary?
4. Were there wrong words that would confuse a viewer?
5. Would you use this on a stream or video call? What would stop you?
6. Anything uncomfortable about the camera, the mask or the setup?

---

## Español

**Objetivo.** Saber, con una persona sorda que use ASL, si los subtítulos en vivo se leen bien, van con buena
velocidad y cubren las señas que ella usa. Es un prototipo: reconoce señas sueltas de una lista de 295 palabras, una a la vez,
no conversaciones ni la gramática de ASL. No es un intérprete. Se prueba el programa, no a la persona.

**Consentimiento.**
- No se graba nada a menos que la propia persona pulse **● Grabar sesión**.
- El CSV de la prueba (`salidas\prueba_usuario_….csv`) tiene **solo palabras, tiempos y números**. Nada de video ni imágenes.
- Todo queda en esta PC. No se envía nada a internet. Puede parar cuando quiera y pedir que se borren los archivos.
- Privacidad del rostro: puede activar **Ocultar rostro** cuando quiera. Ojo: la expresión facial es parte
  de la gramática de ASL; quienes señan pierden significado si la cara está tapada.

**Preparación (5 min).**
0. Los archivos del modelo deben estar instalados (ver README.es.md).
1. Buena luz en cara y manos (ventana de frente o una lámpara detrás de la pantalla; evita ventana brillante al fondo).
2. Sentarse a ~1 m de la cámara. Encuadre **de pecho hacia arriba**: las dos manos deben quedar dentro de la imagen.
3. Fondo liso si se puede. Cerrar OBS, Zoom o Camo (bloquean la cámara).
4. Abrir `SeeMyWords.bat` → **Idioma de la interfaz** → elegir el que prefiera → **▶ Subtítulos en vivo**.
5. Marcar **Modo prueba**. Dejar el tamaño del subtítulo en Grande.

**Guion (15 min).**
1. (2 min) Calentamiento: que mire la pantalla y salude. Explicar: «haz una seña, baja las manos o haz una pausa, y la siguiente».
2. (6 min) 10 señas de demo × 3 veces cada una: **hello (hola), thankyou (gracias), yes (sí), no, please (por favor), bye (adiós), happy (feliz), sad (triste), hungry (hambre), water (agua)**.
   Responder cada palabra que salga (ver abajo).
3. (6 min) Señas libres: ella elige del apéndice (lista de palabras). Pulsar **Faltó una seña** cuando señó algo de la lista y no salió subtítulo.
4. (1 min) Desmarcar **Modo prueba** → sale un resumen (precisión, señas que faltaron, palabras más confundidas). Anotar la ruta del CSV.

**Cómo responder** (quien ayuda, o la persona, tras cada palabra mostrada):
- **Enter** = ✓ correcta · **Retroceso** = ✗ mal · **Espacio** = ↷ omitir / no sé. Los mismos tres botones están en el panel lateral.
- **Faltó una seña** = señó algo y no salió nada.

**Preguntar al final** (anotar sus palabras):
1. ¿El texto se leyó fácil? (tamaño, posición, colores; probar *Alto contraste*)
2. ¿La velocidad fue buena? ¿Las palabras salieron muy tarde o muy pronto? (probar el control *Pausa entre señas*)
3. ¿Qué señas o palabras faltan en el vocabulario?
4. ¿Hubo palabras equivocadas que confundirían a quien lee?
5. ¿Lo usarías en un stream o videollamada? ¿Qué te lo impediría?
6. ¿Algo incómodo con la cámara, la máscara o la preparación?

<!-- APENDICE-INICIO -->

## Appendix / Apéndice — the 295 signs / las 295 señas (EN → ES)

**A** — after → Después · airplane → Avión · all → Todo · alligator → Caimán · animal → Animal · another → Otro · any → Cualquier · apple → Manzana · arm → Brazo · aunt → Tía · awake → Despierto

**B** — backyard → Patio trasero · bad → Malo · balloon → Globo · bath → Baño · because → Porque · bed → Cama · bedroom → Dormitorio · bee → Abeja · before → Antes · beside → Al lado · better → Mejor · big → Grande · bird → Pájaro · black → Negro · blow → Soplar · blue → Azul · boat → Barco · book → Libro · boy → Niño · bring → Traer · brother → Hermano · brown → Marrón · bug → Insecto · but → Pero · buy → Comprar · bye → Adiós

**C** — call on phone → Llamar por teléfono · can → Poder · car → Carro · careful → Cuidado · carrot → Zanahoria · cat → Gato · cereal → Cereal · chair → Silla · cheek → Mejilla · child → Niño/a · chin → Barbilla · chocolate → Chocolate · clean → Limpio · close → Cerrar · closet → Clóset · cloud → Nube · clown → Payaso · cold → Frío · cow → Vaca · cowboy → Vaquero · cry → Llorar · cut → Cortar · cute → Lindo

**D** — dad → Papá · dance → Bailar · day → Día · dirty → Sucio · doctor → Doctor · dog → Perro · doll → Muñeca · don't → No (hacer) · donkey → Burro · down → Abajo · drawer → Cajón · drink → Beber · drop → Soltar · dry → Seco · dryer → Secadora · duck → Pato

**E** — ear → Oreja · eat → Comer · elephant → Elefante · empty → Vacío · every → Cada · eye → Ojo

**F** — face → Cara · fall → Caer · farm → Granja · fast → Rápido · feet → Pies · find → Encontrar · fine → Bien · finger → Dedo · finish → Terminar · fireman → Bombero · first → Primero · fish → Pez · flag → Bandera · flower → Flor · food → Comida · for → Para · french fries → Papas fritas · friend → Amigo · frog → Rana

**G** — garbage → Basura · get → Obtener · gift → Regalo · giraffe → Jirafa · girl → Niña · give → Dar · go → Ir · good → Bueno · goose → Ganso · grandma → Abuela · grandpa → Abuelo · grass → Pasto · green → Verde · gum → Chicle

**H** — hair → Cabello · happy → Feliz · hat → Sombrero · hate → Odiar · have → Tener · have to → Tener que · he/she/it → Él/ella · head → Cabeza · hear → Oír · helicopter → Helicóptero · hello → Hola · help → Ayuda · hen → Gallina · hide → Esconder · high → Alto · home → Casa · horse → Caballo · hot → Caliente · how → Cómo · hungry → Hambre · hurt → Dolor

**I** — ice cream → Helado · if → Si · into → Dentro de

**J** — jacket → Chaqueta · jeans → Jeans · jump → Saltar

**K** — kiss → Beso · kitty → Gatito

**L** — lamp → Lámpara · last → Último · later → Más tarde · like → Gustar · lion → León · lips → Labios · listen → Escuchar · little → Pequeño · look → Mirar · loud → Fuerte · love → Amor

**M** — mad → Enojado · make → Hacer · man → Hombre · many → Muchos · milk → Leche · mine/my → Mío/mi · mitten → Mitón · mom → Mamá · moon → Luna · more → Más · morning → Mañana · mouse → Ratón · mouth → Boca

**N** — nap → Siesta · napkin → Servilleta · need → Necesitar · new → Nuevo · nice → Agradable · night → Noche · no → No · noisy → Ruidoso · nose → Nariz · not → No (negación) · now → Ahora · nuts → Nueces

**O** — old → Viejo · on → Encima · open → Abrir · orange → Naranja · other → Otro · outside → Afuera · owie → Pupa · owl → Búho

**P** — pajamas → Pijama · pen → Bolígrafo · pencil → Lápiz · penny → Moneda · people → Gente · person → Persona · pig → Cerdo · pizza → Pizza · play → Jugar · please → Por favor · police → Policía · pool → Piscina · potty → Baño (bebé) · pretend → Fingir · pretty → Bonito · puppy → Cachorro · put → Poner · puzzle → Rompecabezas

**Q** — quiet → Silencio

**R** — radio → Radio · rain → Lluvia · read → Leer · red → Rojo · refrigerator → Refrigerador · ride → Montar · room → Cuarto · run → Correr

**S** — sad → Triste · same → Igual · say → Decir · scared → Asustado · scissors → Tijeras · see → Ver · shhh → Shhh · shirt → Camisa · shoe → Zapato · show → Mostrar · shower → Ducha · sick → Enfermo · sit → Sentarse · sleep → Dormir · sleepy → Con sueño · smile → Sonrisa · snack → Merienda · snow → Nieve · so → Entonces · some → Algunos · stairs → Escaleras · stay → Quedarse · sticky → Pegajoso · stop → Parar · store → Tienda · story → Historia · stuck → Atascado · sun → Sol

**T** — table → Mesa · talk → Hablar · taste → Probar · teacher → Maestro · thank you → Gracias · that → Eso · there → Allí · think → Pensar · thirsty → Sed · tiger → Tigre · time → Tiempo · tired → Cansado · today → Hoy · tomorrow → Mañana (día siguiente) · tongue → Lengua · tonight → Esta noche · too → También · tooth → Diente · toothbrush → Cepillo de dientes · touch → Tocar · toy → Juguete · tree → Árbol · TV → TV

**U** — uncle → Tío · underwear → Ropa interior · up → Arriba

**V** — vacuum → Aspiradora

**W** — wait → Esperar · wake → Despertar · walk → Caminar · want → Querer · water → Agua · we/us → Nosotros · wet → Mojado · what → Qué · when → Cuándo · where → Dónde · which → Cuál · white → Blanco · who → Quién · why → Por qué · will → Futuro (will) · window → Ventana · wolf → Lobo · work → Trabajar · write → Escribir

**Y** — yellow → Amarillo · yes → Sí · yesterday → Ayer · yourself → Tú mismo · yucky → Asqueroso

**Z** — zebra → Cebra · zipper → Cierre

<!-- APENDICE-FIN -->
